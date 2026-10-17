import gzip
import time

import nibabel as nib
import numpy as np
import pytest

from stroke_classifier.api.upload_store import UploadStore
from stroke_classifier.config import RAW_DATA_DIR
from stroke_classifier.data.paths import get_case
from stroke_classifier.data.preprocessing import preprocess_case
from stroke_classifier.data.upload import (
    UploadError,
    collect_warnings,
    load_nifti_bytes,
    preprocess_volume,
    validate_dwi_volume,
    validate_mask_volume,
)


def _nii_gz(array: np.ndarray) -> bytes:
    return gzip.compress(nib.Nifti1Image(array.astype(np.float32), np.eye(4)).to_bytes())


def _brain_volume(shape=(32, 32, 6)) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random(shape).astype(np.float32) + 0.1


def test_loads_nii_gz_and_plain_nii() -> None:
    volume = _brain_volume()
    assert load_nifti_bytes(_nii_gz(volume)).shape == volume.shape
    plain = nib.Nifti1Image(volume, np.eye(4)).to_bytes()
    assert load_nifti_bytes(plain).shape == volume.shape


@pytest.mark.parametrize(
    "payload",
    [b"", b"definitely not a nifti file" * 40, gzip.compress(b"valid gzip but not nifti" * 40)],
)
def test_rejects_non_nifti_payloads(payload: bytes) -> None:
    with pytest.raises(UploadError):
        load_nifti_bytes(payload)


def test_rejects_non_3d_and_non_finite_volumes() -> None:
    with pytest.raises(UploadError):
        load_nifti_bytes(_nii_gz(np.random.rand(10, 10, 10, 3)))
    bad = _brain_volume()
    bad[0, 0, 0] = np.nan
    with pytest.raises(UploadError):
        load_nifti_bytes(_nii_gz(bad))


def test_preprocess_volume_without_mask_gives_empty_masks() -> None:
    samples = preprocess_volume(_brain_volume())
    assert len(samples) == 6
    assert all(s.image.shape == (224, 224) and s.mask.sum() == 0 for s in samples)


def test_preprocess_volume_labels_lesion_slices_from_mask() -> None:
    volume = _brain_volume()
    mask = np.zeros_like(volume)
    mask[10:14, 10:14, 2] = 1
    labels = {s.slice_index: s.label for s in preprocess_volume(volume, mask)}
    assert labels[2] == 1 and sum(labels.values()) == 1


def test_preprocess_volume_rejects_shape_mismatch_and_empty_volume() -> None:
    with pytest.raises(UploadError):
        preprocess_volume(_brain_volume(), np.zeros((5, 5, 5)))
    with pytest.raises(UploadError):
        preprocess_volume(np.zeros((32, 32, 6), dtype=np.float32))


def test_rejects_swapped_or_wrong_files() -> None:
    volume = _brain_volume()
    mask = np.zeros_like(volume)
    mask[10:14, 10:14, 2] = 1
    validate_dwi_volume(volume)
    validate_mask_volume(mask)
    with pytest.raises(UploadError):
        validate_dwi_volume(mask)  # a mask uploaded in the DWI field
    with pytest.raises(UploadError):
        validate_mask_volume(volume)  # a DWI/ADC/FLAIR uploaded in the mask field
    with pytest.raises(UploadError):
        validate_dwi_volume(np.full_like(volume, 3.0))  # constant volume


def test_warnings_for_suspicious_but_accepted_volumes() -> None:
    rng = np.random.default_rng(1)
    brain = np.zeros((64, 64, 20), dtype=np.float32)
    brain[16:48, 16:48, :] = rng.random((32, 32, 20)) + 0.2
    assert collect_warnings(brain, None, n_usable_slices=20) == []

    not_stripped = rng.random((64, 64, 20)).astype(np.float32) + 0.2
    assert any("skull" in w for w in collect_warnings(not_stripped, None, 20))
    assert any("usable" in w for w in collect_warnings(brain, None, 3))
    assert any("no lesion" in w for w in collect_warnings(brain, np.zeros_like(brain), 20))
    wide = np.zeros((100, 50, 20), dtype=np.float32)
    wide[20:80, 10:40, :] = 1.0
    assert any("square" in w for w in collect_warnings(wide, None, 20))


def test_upload_store_expiry_eviction_and_delete() -> None:
    expiring = UploadStore(ttl_seconds=0.05)
    case_id = expiring.put([], has_mask=False).upload_id
    time.sleep(0.1)
    assert expiring.get(case_id) is None

    capped = UploadStore(max_cases=2)
    ids = [capped.put([], has_mask=False).upload_id for _ in range(3)]
    assert capped.get(ids[0]) is None and capped.get(ids[2]) is not None
    assert capped.delete(ids[2]) is True and capped.delete(ids[2]) is False


def test_uploaded_volume_matches_dataset_preprocessing() -> None:
    """An uploaded ISLES case must be processed exactly like the same case read from disk."""

    case = get_case("sub-strokecase0214") if RAW_DATA_DIR.exists() else None
    if case is None or not case.has_dwi or not case.has_mask:
        pytest.skip("ISLES-2022 case sub-strokecase0214 not available locally")

    expected = preprocess_case(case)
    actual = preprocess_volume(
        load_nifti_bytes(case.dwi_path.read_bytes()), load_nifti_bytes(case.mask_path.read_bytes())
    )
    assert [s.slice_index for s in expected] == [s.slice_index for s in actual]
    for e, a in zip(expected, actual):
        assert np.array_equal(e.image, a.image) and np.array_equal(e.mask, a.mask) and e.label == a.label
