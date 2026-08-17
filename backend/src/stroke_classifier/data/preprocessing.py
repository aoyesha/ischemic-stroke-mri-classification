"""3D-to-2D DWI slice extraction and preprocessing.

Implements the "Process" stage of the conceptual framework (manuscript
Figure 1.2, p.19) and the corresponding detail in the system workflow diagram
(Figure 3.2, p.69):

"""

from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np

from stroke_classifier.config import CONFIG
from stroke_classifier.data.nifti_io import get_axial_slice, load_volume, num_axial_slices
from stroke_classifier.data.paths import SubjectCase

LESION_PRESENT = 1
LESION_ABSENT = 0

@dataclass
class SliceSample:
    """One preprocessed, labled 2D DWI slice ready for model layer"""

    subject_id: str
    slice_index: int
    image: np.ndarray # float32, shape (H,W), normalized to [0,1]
    mask: np.ndarray #uint8, shape (H,W), values in {0,1}
    label: int # lesion present or absent

def min_max_normalize(slice_2d: np.ndarray, out_range: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """Min-max normalize a single slice to Out Range"""

    lo, hi = out_range
    s_min, s_max = float(slice_2d.min()), float(slice_2d.max())
    if s_max - s_min <1e-8:
        return np.full_like(slice_2d, lo, dtype=np.float32)
    normalized = (slice_2d - s_min) / (s_max - s_min)
    return (normalized * (hi-lo) + lo).astype(np.float32)

def is_brain_tissue_slice(slice_2d: np.ndarray, min_nonzero_fraction: float) -> bool:
    """Brain tissue filtering: drop slices that are almost entirely background"""

    nonzero_fraction = float(np.count_nonzero(slice_2d)) / slice_2d.size
    return nonzero_fraction >= min_nonzero_fraction

def resize_slice(slice_2d: np.ndarray, size: tuple[int, int], interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """Resize a 2D slice to ``size`` = (width, height) using OpenCV."""

    width, height = size
    return cv2.resize(slice_2d, (width, height), interpolation=interpolation)

def label_slice(mask_slice_2d: np.ndarray, positive_voxel_threshold: int) -> int:
    """Binary label generation (manuscript p.54, p.66-67).

    lesion-present if the mask slice contains at least
    ``positive_voxel_threshold`` positive voxels, else lesion-absent.
    """

    positive_voxels = int(np.count_nonzero(mask_slice_2d > 0))
    return LESION_PRESENT if positive_voxels >= positive_voxel_threshold else LESION_ABSENT

def preprocess_case(case: SubjectCase) -> list[SliceSample]:
    """Run the full 3D-to-2D pipeline for one subject and return label
    STEPS:
    1. Load the DWI volume, if present, the export lesion mask
    2. Extract axial slice
    3. Brain tissue filter our near empty slices
    4. Min-max normalize intensities to [0,1]
    5. Resize to the configured input size (224x224)
    6. Derive binary lession-present or lesion-absent
    
    
    """

    if not case.has_dwi:
        raise FileNotFoundError(f"DWI volume missing for {case.subject_id}: {case.dwi_path}")

    prep_cfg = CONFIG.preprocessing
    dwi_volume = load_volume(case.dwi_path)

    if case.has_mask:
        mask_volume = load_volume(case.mask_path)
        if mask_volume.shape != dwi_volume.shape:
            raise ValueError(
                f"{case.subject_id}: DWI shape {dwi_volume.shape} != mask shape {mask_volume.shape}"
            )
    else:
        mask_volume = np.zeros_like(dwi_volume)

    n_slices = num_axial_slices(dwi_volume, prep_cfg.slice_axis)
    samples: list[SliceSample] = []

    for slice_index in range(n_slices):
        dwi_slice = get_axial_slice(dwi_volume, slice_index, prep_cfg.slice_axis)

        if not is_brain_tissue_slice(dwi_slice, prep_cfg.min_nonzero_fraction):
            continue

        mask_slice = get_axial_slice(mask_volume, slice_index, prep_cfg.slice_axis)

        normalized = min_max_normalize(dwi_slice, prep_cfg.intensity_range)
        resized_image = resize_slice(normalized, prep_cfg.image_size, interpolation=cv2.INTER_AREA)
        resized_mask = resize_slice(
            mask_slice.astype(np.float32), prep_cfg.image_size, interpolation=cv2.INTER_NEAREST
        )
        resized_mask = (resized_mask > 0).astype(np.uint8)

        label = label_slice(mask_slice, prep_cfg.lesion_positive_voxel_threshold)

        samples.append(
            SliceSample(
                subject_id=case.subject_id,
                slice_index=slice_index,
                image=resized_image,
                mask=resized_mask,
                label=label,
            )
        )

    return samples