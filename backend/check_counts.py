"""One-off utility: report slice counts for each cached split, without
assuming which columns happen to be saved in the .npz files -- older
caches may be missing the subject_ids/slice_indices columns that were
added to dataset.py later.

Run from the backend/ directory (with the venv activated):
    python check_counts.py
"""

from pathlib import Path

import numpy as np

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"

for split_name in ["train", "val", "test"]:
    path = PROCESSED_DIR / f"{split_name}.npz"
    if not path.exists():
        print(f"{split_name}: no cache found at {path}")
        continue

    with np.load(path, allow_pickle=True) as data:
        keys = list(data.files)
        first_key = keys[0]
        n_slices = len(data[first_key])
        label_counts = None
        if "labels" in keys:
            labels = data["labels"]
            label_counts = {0: int((labels == 0).sum()), 1: int((labels == 1).sum())}

    print(f"{split_name}: {n_slices} slices | keys={keys} | class_counts={label_counts}")
