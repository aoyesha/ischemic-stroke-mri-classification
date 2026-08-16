"""Patient-level stratified train/validation/test split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from stroke_classifier.config import CONFIG, RAW_DATA_DIR
from stroke_classifier.data.nifti_io import load_volume
from stroke_classifier.data.paths import discover_subjects, get_case


@dataclass(frozen=True)
class DatasetSplit:
    train_subjects: list[str]
    val_subjects: list[str]
    test_subjects: list[str]


def subject_has_lesion(subject_id: str, root=RAW_DATA_DIR) -> bool:
    """True if this subject's expert mask contains any positive voxel anywhere
    in the volume. Used only as the stratification signal for the patient-level
    split -- NOT the same as the per-slice label computed in preprocessing.py.
    """

    case = get_case(subject_id, root=root)
    if not case.has_mask:
        return False
    mask_volume = load_volume(case.mask_path)
    return bool(np.any(mask_volume > 0))


def make_patient_level_split(root=RAW_DATA_DIR, seed: int | None = None) -> DatasetSplit:
    """Stratified 80/10/10 patient-level split (manuscript p.53, p.60-61)."""

    seed = seed if seed is not None else CONFIG.random_seed
    split_cfg = CONFIG.split

    subjects = discover_subjects(root)
    if not subjects:
        raise FileNotFoundError(f"No subjects discovered under {root}")

    strata = [subject_has_lesion(s, root) for s in subjects]

    # Step 1: carve off the test set.
    train_val_subjects, test_subjects, train_val_strata, _ = train_test_split(
        subjects,
        strata,
        test_size=split_cfg.test_fraction,
        stratify=strata,
        random_state=seed,
    )

    # Step 2: split the remainder into train/val, preserving the 80/10 ratio
    # relative to the *original* 250 subjects (not the 90% remaining).
    val_fraction_of_remainder = split_cfg.val_fraction / (split_cfg.train_fraction + split_cfg.val_fraction)
    train_subjects, val_subjects = train_test_split(
        train_val_subjects,
        test_size=val_fraction_of_remainder,
        stratify=train_val_strata,
        random_state=seed,
    )

    return DatasetSplit(
        train_subjects=sorted(train_subjects),
        val_subjects=sorted(val_subjects),
        test_subjects=sorted(test_subjects),
    )


if __name__ == "__main__":
    split = make_patient_level_split()
    print(f"train: {len(split.train_subjects)} subjects")
    print(f"val:   {len(split.val_subjects)} subjects")
    print(f"test:  {len(split.test_subjects)} subjects")

    overlap_tv = set(split.train_subjects) & set(split.val_subjects)
    overlap_tt = set(split.train_subjects) & set(split.test_subjects)
    overlap_vt = set(split.val_subjects) & set(split.test_subjects)
    assert not (overlap_tv or overlap_tt or overlap_vt), "leakage detected between splits!"
    print("No overlap between splits confirmed.")