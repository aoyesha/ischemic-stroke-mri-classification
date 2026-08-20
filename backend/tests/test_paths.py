from pathlib import Path

from stroke_classifier.data.paths import _case_paths


def test_case_paths_resolves_nifti_file_nested_in_nifti_directory(tmp_path: Path) -> None:
    nested = (
        tmp_path
        / "sub-strokecase0001"
        / "ses-0001"
        / "dwi"
        / "sub-strokecase0001_ses-0001_dwi.nii"
    )
    nested.mkdir(parents=True)
    actual_dwi = nested / "source_dwi.nii"
    actual_dwi.touch()

    case = _case_paths(tmp_path, "sub-strokecase0001", "ses-0001")

    assert case.dwi_path == actual_dwi
