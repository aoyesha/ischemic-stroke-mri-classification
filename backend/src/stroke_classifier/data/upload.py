"""In-memory loading and preprocessing of user-uploaded ISLES 2022 NIfTI files.

Supports the presentation layer's "upload a case" feature. A user uploads the
DWI volume of an ISLES 2022 case (``.nii`` or ``.nii.gz``) and, optionally,
the matching expert lesion mask. The bytes are decoded entirely in memory
(nothing is written to disk) and then pushed through the SAME per-slice steps
as ``preprocessing.preprocess_case`` -- brain-tissue filter, min-max
normalization, resize to 224 x 224 -- so an uploaded ISLES case is processed
exactly like a dataset case. ``preprocess_case`` itself is untouched.

Only the voxel array is used. The NIfTI header (which can carry free text) is
ignored and never stored, and the uploaded file name is not kept.
"""

from __future__ import annotations

import gzip
import io
import zlib

import cv2
import nibabel as nib
import numpy as np

from stroke_classifier.config import CONFIG
from stroke_classifier.data.preprocessing import (
    SliceSample,
    is_brain_tissue_slice,
    label_slice,
    min_max_normalize,
    resize_slice,
)
from stroke_classifier.data.nifti_io import get_axial_slice, num_axial_slices

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # compressed file as received (ISLES DWI is ~1 MB)
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024  # guards against decompression bombs
MAX_AXIS_LENGTH = 1024

SKULL_STRIPPED_MAX_NONZERO_FRACTION = 0.6
MAX_IN_PLANE_ASPECT_RATIO = 1.25
MIN_USABLE_SLICES_WARNING = 10

_GZIP_MAGIC = b"\x1f\x8b"
UPLOADED_SUBJECT_ID = "uploaded-case"


class UploadError(ValueError):
    """A rejected upload. ``status_code`` is the HTTP status the API should return."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def load_nifti_bytes(data: bytes) -> np.ndarray:
    """Decode an uploaded ``.nii`` / ``.nii.gz`` payload into a float32 3D array.

    Raises UploadError for anything that is not a plain 3D NIfTI-1 volume.
    """

    if not data:
        raise UploadError("The uploaded file is empty.", 400)
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.", 413)

    raw = data
    if data[:2] == _GZIP_MAGIC:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
                raw = handle.read(MAX_DECOMPRESSED_BYTES + 1)
        except (OSError, EOFError, zlib.error):
            raise UploadError("The file could not be decompressed; it is not a valid .nii.gz.", 400)
        if len(raw) > MAX_DECOMPRESSED_BYTES:
            raise UploadError("The decompressed volume exceeds the allowed size.", 413)

    try:
        image = nib.Nifti1Image.from_bytes(raw)
        volume = np.asarray(image.get_fdata(dtype=np.float32))
    except Exception:
        raise UploadError("The file is not a valid NIfTI-1 (.nii / .nii.gz) volume.", 400)

    volume = np.squeeze(volume)
    if volume.ndim != 3:
        raise UploadError(f"Expected a 3D volume but received {volume.ndim}D data.", 422)
    if max(volume.shape) > MAX_AXIS_LENGTH or min(volume.shape) < 1:
        raise UploadError(f"Volume shape {volume.shape} is outside the supported range.", 422)
    if not np.isfinite(volume).all():
        raise UploadError("The volume contains non-finite values (NaN or infinity).", 422)
    return volume


def validate_dwi_volume(dwi_volume: np.ndarray) -> None:
    """Reject volumes that cannot be a DWI scan (a swapped-in mask, or a blank volume)."""

    if float(dwi_volume.max()) == float(dwi_volume.min()):
        raise UploadError("The DWI volume has no intensity variation (every voxel has the same value).", 422)
    sample = dwi_volume.ravel()[:: max(1, dwi_volume.size // 200_000)]
    if np.unique(sample).size <= 2:
        raise UploadError(
            "The file in the DWI field looks like a binary lesion mask, not a DWI scan. "
            "Check that the DWI volume (..._dwi.nii.gz) and the mask (..._msk.nii.gz) are not swapped.",
            422,
        )


def validate_mask_volume(mask_volume: np.ndarray) -> None:
    """The expert mask must be binary (0 = background, 1 = lesion), as in ISLES 2022."""

    is_binary = (mask_volume == 0) | (mask_volume == 1)
    if not bool(is_binary.all()):
        examples = np.unique(mask_volume[~is_binary])[:3]
        raise UploadError(
            "The mask must be a binary lesion mask containing only 0 and 1, but it contains other values "
            f"(for example {', '.join(f'{v:.3g}' for v in examples)}). Upload the expert mask "
            "(..._msk.nii.gz), not a DWI, ADC, or FLAIR volume.",
            422,
        )


def collect_warnings(dwi_volume: np.ndarray, mask_volume: np.ndarray | None, n_usable_slices: int) -> list[str]:
    """Soft checks: the upload is accepted, but the result may not be reliable.

    Thresholds were calibrated on real ISLES 2022 DWI volumes, which are
    skull-stripped (median non-zero fraction of a brain slice ~0.21 to 0.25,
    never above 0.36) and square in-plane.
    """

    warnings: list[str] = []
    axis = CONFIG.preprocessing.slice_axis
    flat = np.moveaxis(dwi_volume != 0, axis, 0).reshape(dwi_volume.shape[axis], -1).mean(axis=1)
    occupied = flat[flat >= CONFIG.preprocessing.min_nonzero_fraction]
    if occupied.size and float(np.median(occupied)) > SKULL_STRIPPED_MAX_NONZERO_FRACTION:
        warnings.append(
            "The volume does not look skull-stripped (most voxels are non-zero). The models were trained only on "
            "skull-stripped ISLES 2022 DWI, so the prediction is unlikely to be reliable."
        )
    in_plane = [n for i, n in enumerate(dwi_volume.shape) if i != axis]
    if max(in_plane) / min(in_plane) > MAX_IN_PLANE_ASPECT_RATIO:
        warnings.append(
            f"The in-plane shape {in_plane[0]} x {in_plane[1]} is far from square and will be stretched to 224 x 224."
        )
    if n_usable_slices < MIN_USABLE_SLICES_WARNING:
        warnings.append(f"Only {n_usable_slices} usable brain-tissue slices were found; the volume may be incomplete.")
    if mask_volume is not None and not mask_volume.any():
        warnings.append("The uploaded mask contains no lesion voxels, so every slice is labelled lesion-absent.")
    return warnings


def preprocess_volume(dwi_volume: np.ndarray, mask_volume: np.ndarray | None = None) -> list[SliceSample]:
    """Same per-slice pipeline as ``preprocess_case``, for in-memory volumes.

    With no mask, every slice gets an all-zero mask and label 0; callers must
    treat the label as unknown in that case (see ``has_mask``).
    """

    if mask_volume is not None and mask_volume.shape != dwi_volume.shape:
        raise UploadError(
            f"The DWI shape {tuple(dwi_volume.shape)} does not match the mask shape {tuple(mask_volume.shape)}. "
            "Upload the DWI and the expert mask of the same case.",
            422,
        )

    prep_cfg = CONFIG.preprocessing
    if mask_volume is None:
        mask_volume = np.zeros_like(dwi_volume)

    samples: list[SliceSample] = []
    for slice_index in range(num_axial_slices(dwi_volume, prep_cfg.slice_axis)):
        dwi_slice = get_axial_slice(dwi_volume, slice_index, prep_cfg.slice_axis)
        if not is_brain_tissue_slice(dwi_slice, prep_cfg.min_nonzero_fraction):
            continue

        mask_slice = get_axial_slice(mask_volume, slice_index, prep_cfg.slice_axis)
        normalized = min_max_normalize(dwi_slice, prep_cfg.intensity_range)
        resized_image = resize_slice(normalized, prep_cfg.image_size, interpolation=cv2.INTER_AREA)
        resized_mask = resize_slice(mask_slice.astype(np.float32), prep_cfg.image_size, interpolation=cv2.INTER_NEAREST)
        resized_mask = (resized_mask > 0).astype(np.uint8)

        samples.append(
            SliceSample(
                subject_id=UPLOADED_SUBJECT_ID,
                slice_index=slice_index,
                image=resized_image,
                mask=resized_mask,
                label=label_slice(mask_slice, prep_cfg.lesion_positive_voxel_threshold),
            )
        )

    if not samples:
        raise UploadError(
            "No usable brain-tissue slices were found. Upload the skull-stripped DWI volume from ISLES 2022.", 422
        )
    return samples
