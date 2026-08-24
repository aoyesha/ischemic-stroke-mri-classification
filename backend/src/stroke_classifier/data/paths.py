from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from stroke_classifier.config import CONFIG, RAW_DATA_DIR

_SUBJECT_DIR_RE = re.compile(r"^sub-strokecase(\d{4})$")


@dataclass(frozen=True)
class SubjectCase:
    """Resolved on-disk paths for one subject's single session."""

    subject_id: str          # e.g. "sub-strokecase0022"
    session: str              # e.g. "ses-0001"
    dwi_path: Path
    adc_path: Path
    flair_path: Path
    mask_path: Path

    @property
    def has_dwi(self) -> bool:
        return self.dwi_path.exists()

    @property
    def has_mask(self) -> bool:
        return self.mask_path.exists()


def _case_paths(root: Path, subject_id: str, session: str) -> SubjectCase:
    cfg = CONFIG.dataset
    subj_dir = root / subject_id / session
    deriv_dir = root / "derivatives" / subject_id / session
    stem = f"{subject_id}_{session}"
    return SubjectCase(
        subject_id=subject_id,
        session=session,
        dwi_path=_resolve_nifti_path(subj_dir / "dwi" / f"{stem}_{cfg.dwi_suffix}.nii"),
        adc_path=_resolve_nifti_path(subj_dir / "dwi" / f"{stem}_{cfg.adc_suffix}.nii"),
        flair_path=_resolve_nifti_path(subj_dir / "anat" / f"{stem}_{cfg.flair_suffix}.nii"),
        mask_path=_resolve_nifti_path(deriv_dir / f"{stem}_{cfg.mask_suffix}.nii"),
    )


def _resolve_nifti_path(path: Path) -> Path:
    """Resolve datasets that unpack a NIfTI payload inside a ``.nii`` directory,
    or that ship the file gzip-compressed as ``.nii.gz`` (the ISLES-2022
    download format) instead of the plain ``.nii`` this module builds by
    default."""

    if path.is_dir():
        candidates = sorted(path.glob("*.nii")) + sorted(path.glob("*.nii.gz"))
        return candidates[0] if candidates else path

    if not path.exists():
        gz_path = path.with_name(path.name + ".gz")
        if gz_path.exists():
            return gz_path

    return path


def discover_subjects(root: Path = RAW_DATA_DIR) -> list[str]:
    """Return all sub-strokecaseXXXX ids found directly under ``root``, sorted."""

    if not root.exists():
        return []
    ids = [p.name for p in root.iterdir() if p.is_dir() and _SUBJECT_DIR_RE.match(p.name)]
    return sorted(ids)


def iter_cases(root: Path = RAW_DATA_DIR, session: str | None = None) -> Iterator[SubjectCase]:
    """Yield a :class:`SubjectCase` for every discovered subject."""

    session = session or CONFIG.dataset.session
    for subject_id in discover_subjects(root):
        yield _case_paths(root, subject_id, session)


def get_case(subject_id: str, root: Path = RAW_DATA_DIR, session: str | None = None) -> SubjectCase:
    """Resolve paths for a single subject, e.g. get_case('sub-strokecase0022')."""

    session = session or CONFIG.dataset.session
    return _case_paths(root, subject_id, session)


if __name__ == "__main__":
    subjects = discover_subjects()
    print(f"Discovered {len(subjects)} subjects under {RAW_DATA_DIR}")
    if subjects:
        sample = get_case(subjects[0])
        print(f"Sample case: {sample}")
        print(f"  DWI exists:  {sample.has_dwi}")
        print(f"  Mask exists: {sample.has_mask}")
