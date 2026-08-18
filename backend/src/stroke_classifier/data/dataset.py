"""PyTorch Dataset for the ischemic stroke lesion classification task.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from stroke_classifier.config import CONFIG, PROCESSED_DATA_DIR, RAW_DATA_DIR
from stroke_classifier.data.augmentation import augment_slice
from stroke_classifier.data.paths import get_case
from stroke_classifier.data.preprocessing import preprocess_case


def _preprocess_one(
    subject_id: str, root: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Top-level (picklable) worker: preprocess one subject, return arrays."""

    case = get_case(subject_id, root=root)
    samples = preprocess_case(case)
    if not samples:
        h, w = CONFIG.preprocessing.image_size
        return (
            np.empty((0, h, w), dtype=np.float32),
            np.empty((0, h, w), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
            np.empty((0,), dtype=np.int64),
        )
    images = np.stack([s.image for s in samples])
    masks = np.stack([s.mask for s in samples])
    labels = np.array([s.label for s in samples], dtype=np.int64)
    subject_ids = np.array([s.subject_id for s in samples], dtype=object)
    slice_indices = np.array([s.slice_index for s in samples], dtype=np.int64)
    return images, masks, labels, subject_ids, slice_indices


def build_slice_arrays(
    subject_ids: list[str],
    root: Path = RAW_DATA_DIR,
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess many subjects in parallel and concatenate into flat arrays.

    Returns (images, masks, labels, subject_ids, slice_indices), stacked
    across every slice from every subject: images (N, H, W) float32, masks
    (N, H, W) uint8, labels (N,) int64, subject_ids (N,) object/str,
    slice_indices (N,) int64 (the original, pre-filtering axial index within
    that subject's volume -- lets a prediction be traced back to a specific
    on-disk slice).
    """

    max_workers = max_workers or max(1, min(os.cpu_count() or 1, len(subject_ids)))

    all_images, all_masks, all_labels, all_subject_ids, all_slice_indices = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for images, masks, labels, s_ids, s_indices in executor.map(
            _preprocess_one, subject_ids, [root] * len(subject_ids)
        ):
            if len(labels) == 0:
                continue
            all_images.append(images)
            all_masks.append(masks)
            all_labels.append(labels)
            all_subject_ids.append(s_ids)
            all_slice_indices.append(s_indices)

    if not all_images:
        raise RuntimeError(f"No slices produced for {len(subject_ids)} subjects -- check the dataset path.")

    return (
        np.concatenate(all_images, axis=0),
        np.concatenate(all_masks, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_subject_ids, axis=0),
        np.concatenate(all_slice_indices, axis=0),
    )


def _cache_path(split_name: str) -> Path:
    return PROCESSED_DATA_DIR / f"{split_name}.npz"


def load_or_build_split(
    split_name: str,
    subject_ids: list[str],
    root: Path = RAW_DATA_DIR,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a cached (images, masks, labels, subject_ids, slice_indices)
    tuple for this split, building and caching it first if the cache doesn't
    exist yet (or force_rebuild).
    """

    cache_path = _cache_path(split_name)

    if cache_path.exists() and not force_rebuild:
        cached = np.load(cache_path, allow_pickle=True)
        return cached["images"], cached["masks"], cached["labels"], cached["subject_ids"], cached["slice_indices"]

    images, masks, labels, subject_ids_arr, slice_indices = build_slice_arrays(subject_ids, root=root)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        images=images,
        masks=masks,
        labels=labels,
        subject_ids=subject_ids_arr,
        slice_indices=slice_indices,
    )

    return images, masks, labels, subject_ids_arr, slice_indices


class StrokeSliceDataset(Dataset):
    """PyTorch Dataset of labeled 2D DWI slices for one split (train/val/test).

    Augmentation (manuscript p.54-55) is applied only when ``train=True`` --
    validation and test slices are always returned unaugmented.
    """

    def __init__(
        self,
        split_name: str,
        subject_ids: list[str],
        train: bool,
        root: Path = RAW_DATA_DIR,
        force_rebuild: bool = False,
    ) -> None:
        self.split_name = split_name
        self.train = train
        self.images, self.masks, self.labels, self.subject_ids, self.slice_indices = load_or_build_split(
            split_name, subject_ids, root=root, force_rebuild=force_rebuild
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        mask = self.masks[index]
        label = self.labels[index]

        if self.train:
            image, mask = augment_slice(image, mask)

        # (H, W) -> (1, H, W): single-channel DWI slice (manuscript p.55: in_channels=1)
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return image_tensor, label_tensor


if __name__ == "__main__":
    import time

    from stroke_classifier.data.splits import make_patient_level_split

    split = make_patient_level_split()

    print(f"Building/loading train split ({len(split.train_subjects)} subjects)...")
    t0 = time.time()
    train_ds = StrokeSliceDataset("train", split.train_subjects, train=True)
    print(f"  {len(train_ds)} slices in {time.time() - t0:.1f}s")

    image, label = train_ds[0]
    print(f"  sample image shape: {tuple(image.shape)}, dtype: {image.dtype}")
    print(f"  sample label: {label.item()}")

    print(f"Building/loading val split ({len(split.val_subjects)} subjects)...")
    t0 = time.time()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)
    print(f"  {len(val_ds)} slices in {time.time() - t0:.1f}s")