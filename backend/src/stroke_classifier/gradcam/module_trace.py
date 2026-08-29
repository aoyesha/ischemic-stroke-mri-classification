"""Prints real, unmodified Module 1-4 evidence for one (subject,
positional-slice) test case -- for the manuscript's "Sample System
Simulation of Test Data" section. Everything printed here is read straight
from the real pipeline: the actual preprocessing functions (not a
re-implementation), the actual saved checkpoints, the actual saved
predictions.json entries, and the actual ConvBlock.forward source. Nothing
in this script's output is synthesized.

Usage:
    python -m stroke_classifier.gradcam.module_trace --subject sub-strokecase0214 --slice 36

--slice is the POSITIONAL index within this subject's brain-tissue-filtered
slice list -- the same convention simulate_case.py's --slice uses, and the
one printed in its own "Using slice N: ..." line.
"""
from __future__ import annotations

import argparse
import inspect
import json

import cv2
import torch

from stroke_classifier.config import CHECKPOINT_DIR, CONFIG, DEVICE, METRICS_DIR, RAW_DATA_DIR
from stroke_classifier.data.nifti_io import get_axial_slice, load_volume, num_axial_slices
from stroke_classifier.data.paths import get_case
from stroke_classifier.data.preprocessing import (
    is_brain_tissue_slice,
    label_slice,
    min_max_normalize,
    resize_slice,
)
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.models.cnn import ConvBlock, build_attention_gated_cnn, build_baseline_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Print real Module 1-4 evidence for one test case.")
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. sub-strokecase0214")
    parser.add_argument("--slice", type=int, required=True, help="Positional index (brain-tissue-filtered).")
    args = parser.parse_args()

    prep_cfg = CONFIG.preprocessing

    # ---- Split membership sanity check (same logic simulate_case.py uses) ----
    split = make_patient_level_split()
    if args.subject in split.test_subjects:
        split_name = "test"
    elif args.subject in split.train_subjects:
        split_name = "train"
    elif args.subject in split.val_subjects:
        split_name = "val"
    else:
        split_name = "UNKNOWN"
    print(f"Split membership check: {args.subject} -> {split_name}\n")

    # ======================================================================
    print("=== Module 1: Data/Input ===")
    case = get_case(args.subject, root=RAW_DATA_DIR)
    for label, path in [
        ("dwi  ", case.dwi_path),
        ("adc  ", case.adc_path),
        ("FLAIR", case.flair_path),
        ("mask ", case.mask_path),
    ]:
        if path.exists():
            size = path.stat().st_size
            print(f"{label} {path.name:45s} {size:>12,} bytes")
        else:
            print(f"{label} {path.name:45s} NOT FOUND")

    dwi_volume = load_volume(case.dwi_path)
    mask_volume = load_volume(case.mask_path) if case.has_mask else None
    print(f"\nDWI  volume shape: {dwi_volume.shape}")
    if mask_volume is not None:
        print(f"Mask volume shape: {mask_volume.shape}")
    print(f"case.has_dwi = {case.has_dwi}   case.has_mask = {case.has_mask}\n")

    # ======================================================================
    print("=== Module 2: Preprocessing ===")
    n_slices = num_axial_slices(dwi_volume, prep_cfg.slice_axis)
    print(f"Axial slices in volume (raw, pre-filter): {n_slices}\n")

    positional = -1
    target = None
    for z in range(n_slices):
        dwi_slice = get_axial_slice(dwi_volume, z, prep_cfg.slice_axis)
        if not is_brain_tissue_slice(dwi_slice, prep_cfg.min_nonzero_fraction):
            continue
        positional += 1
        if positional == args.slice:
            target = z
            break

    if target is None:
        raise SystemExit(
            f"--slice {args.slice} is out of range for {args.subject} "
            f"(only {positional + 1} slices survive brain-tissue filtering)."
        )

    dwi_slice = get_axial_slice(dwi_volume, target, prep_cfg.slice_axis)
    mask_slice = get_axial_slice(mask_volume, target, prep_cfg.slice_axis) if mask_volume is not None else None

    nz_fraction = float((dwi_slice != 0).sum()) / dwi_slice.size
    print(f"=== Target slice: positional index {args.slice} (raw z-index {target}) ===")
    print(f"[brain-tissue filter] non-zero pixel fraction = {nz_fraction:.4f} (>= {prep_cfg.min_nonzero_fraction} threshold -> kept)")
    print(f"[raw DWI slice]        shape={dwi_slice.shape}  intensity range=[{dwi_slice.min():.2f}, {dwi_slice.max():.2f}]")

    normalized = min_max_normalize(dwi_slice, prep_cfg.intensity_range)
    print(f"[min-max normalize]    shape={normalized.shape}  range=[{normalized.min():.4f}, {normalized.max():.4f}]")

    resized_image = resize_slice(normalized, prep_cfg.image_size)
    print(f"[resize image]         {normalized.shape} -> {resized_image.shape}  (cv2.INTER_AREA)")

    if mask_slice is not None:
        resized_mask = resize_slice(mask_slice.astype("float32"), prep_cfg.image_size, interpolation=cv2.INTER_NEAREST)
        resized_mask = (resized_mask > 0).astype("uint8")
        print(f"[resize mask]          {mask_slice.shape} -> {resized_mask.shape}  (cv2.INTER_NEAREST, then re-binarized)")

        label = label_slice(mask_slice, prep_cfg.lesion_positive_voxel_threshold)
        raw_positive = int((mask_slice > 0).sum())
        label_str = "lesion-present" if label == 1 else "lesion-absent"
        print(
            f"[label]                raw pre-resize mask: {raw_positive} positive voxels "
            f"(threshold={prep_cfg.lesion_positive_voxel_threshold}) -> {label_str}"
        )
        print(f"                       resized mask positive pixels: {int(resized_mask.sum())}")

    print(f"\nTotal slices surviving brain-tissue filtering: {positional + 1}\n")

    # ======================================================================
    print("=== Module 3: Model Development ===")
    for name in ("baseline", "attention"):
        path = CHECKPOINT_DIR / f"{name}_best.pt"
        size = path.stat().st_size if path.exists() else None
        print(f"{name:9s} checkpoint file: {path.name}   {size:,} bytes" if size else f"{name}: NOT FOUND")

    print()
    for name, builder in (("baseline", build_baseline_cnn), ("attention", build_attention_gated_cnn)):
        model = builder().to(DEVICE)
        checkpoint = torch.load(CHECKPOINT_DIR / f"{name}_best.pt", map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Loaded {name:9s} checkpoint: epoch={checkpoint['epoch']}  val_loss={checkpoint['val_loss']:.4f}  params={n_params:,}")

    print("\n# models/cnn.py -- the one branch that differs between the two architectures:")
    print(inspect.getsource(ConvBlock.forward))

    # ======================================================================
    print("=== Module 4: Model Evaluation ===")
    for name in ("baseline", "attention"):
        preds_path = METRICS_DIR / f"{name}_test_predictions.json"
        with open(preds_path) as f:
            saved = json.load(f)
        match = next(
            (p for p in saved["predictions"] if p["case_id"] == args.subject and p["slice_index"] == target),
            None,
        )
        print(f"\n{preds_path.name}  (f1_optimized_threshold={saved['f1_optimized_threshold']})")
        print(f"  entry for {args.subject}, slice_index={target}:")
        if match is None:
            print("  NOT FOUND -- check --subject/--slice.")
        else:
            print(json.dumps(match, indent=2))


if __name__ == "__main__":
    main()
