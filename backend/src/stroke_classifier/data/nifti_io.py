from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def load_volume(path: Path) -> np.ndarray:
    """Load a .nii.gz volume and return it as a float32 NumPy array (H, W, D)."""

    if not path.exists():
        raise FileNotFoundError(f"NIfTI volume not found: {path}")
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    return data


def num_axial_slices(volume: np.ndarray, slice_axis: int = 2) -> int:
    return volume.shape[slice_axis]


def get_axial_slice(volume: np.ndarray, index: int, slice_axis: int = 2) -> np.ndarray:
    """Extract a single 2D axial slice from a 3D volume."""

    return np.take(volume, index, axis=slice_axis)