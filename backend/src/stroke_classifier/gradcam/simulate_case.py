"""End-to-end "system simulation" for one test subject: runs a single case
through the full pipeline -- preprocessing, both trained models, threshold
decisions, and Grad-CAM -- and prints a stage-by-stage narration plus a
saved comparison figure.

Written for the manuscript's "Sample System Simulation of Test Data"
section: unlike inspect_case.py (attention model + Grad-CAM only), this
also loads the baseline checkpoint so the two architectures' predictions
on the exact same slice can be reported side by side.

Usage:
    python -m stroke_classifier.gradcam.simulate_case --subject sub-strokecase0022
    python -m stroke_classifier.gradcam.simulate_case --subject sub-strokecase0022 --slice 5

If --slice is omitted, the first lesion-present slice for that subject is
used (or slice 0 if the subject has none). --slice refers to the Nth
surviving slice after brain-tissue filtering (same order preprocess_case()
returns), not the raw NIfTI volume's z-index -- see find_sample_candidates.py
if you want candidate (subject, slice) pairs already in this convention.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from stroke_classifier.config import (
    CHECKPOINT_DIR,
    CONFIG,
    DEVICE,
    GRADCAM_DIR,
    METRICS_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.paths import get_case
from stroke_classifier.data.preprocessing import preprocess_case
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.evaluation.evaluate import get_predictions
from stroke_classifier.evaluation.metrics import find_best_threshold
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn, build_baseline_cnn

def load_model(model_name: str):
    """Same loading convention as evaluate.py's load_checkpoint(), kept
    local here so this script has no hidden dependency on evaluation
    internals beyond the two functions imported above.
    """

    model = (build_attention_gated_cnn() if model_name == "attention" else build_baseline_cnn()).to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / f"{model_name}_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def get_f1_threshold(model_name: str, model) -> float:
    """Reuse the F1-optimal threshold evaluate.py already found and saved,
    if available -- otherwise search the validation split fresh, using the
    exact same procedure (find_best_threshold on validation predictions
    only, per manuscript p.60-61 / RQ4).
    """

    predictions_path = METRICS_DIR / f"{model_name}_test_predictions.json"
    if predictions_path.exists():
        with open(predictions_path) as f:
            saved = json.load(f)
        return float(saved["f1_optimized_threshold"])

    print(f"      (no saved {predictions_path.name} -- searching validation split fresh)")
    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)
    val_loader = DataLoader(val_ds, batch_size=CONFIG.training.batch_size, shuffle=False, num_workers=0)
    val_labels, val_probs = get_predictions(model, val_loader)
    return find_best_threshold(val_labels, val_probs)


def label_of(prob: float, threshold: float) -> str:
    return "lesion-present" if prob >= threshold else "lesion-absent"


def render_simulation_figure(
    *,
    subject_id: str,
    slice_index: int,
    image: np.ndarray,
    mask: np.ndarray,
    heatmap: np.ndarray,
    ground_truth_present: bool,
    lesion_pixels: int,
    baseline_probability: float,
    baseline_label: str,
    attention_probability: float,
    attention_label: str,
) -> "plt.Figure":
    """Build the "system simulation" comparison figure: Input DWI Slice /
    Grad-CAM heatmap overlay (attention-gated model) / Expert Mask outline,
    with a header reporting both models' predictions against the ground
    truth.

    Pulled out of main() so this exact figure can also be produced by the
    backend API (see AppState.find_best_slice() and the
    /api/subjects/{subject_id}/best-slice route) without shelling out to
    this script or duplicating the plotting code -- the CLI below and that
    endpoint now both call this function, so they can never drift apart.
    """

    ground_truth = "lesion-present" if ground_truth_present else "lesion-absent"

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    fig.subplots_adjust(top=0.80, bottom=0.06, wspace=0.08)

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input DWI Slice", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM — Attention-Gated Model", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(image, cmap="gray")
    axes[2].contour(mask, colors="lime", linewidths=1.5, levels=[0.5])
    axes[2].set_title(f"Expert Mask ({lesion_pixels}px)", fontsize=11)
    axes[2].axis("off")

    line1 = f"{subject_id}  ·  slice {slice_index}  ·  ground truth: {ground_truth} ({lesion_pixels}px)"
    line2 = (
        f"Baseline: P={baseline_probability:.3f} → {baseline_label}"
        "        "
        f"Attention-Gated: P={attention_probability:.3f} → {attention_label}"
    )

    fig.text(0.5, 0.94, line1, ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.885, line2, ha="center", va="top", fontsize=11.5)

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate the full system (both models + Grad-CAM) on one test subject/slice."
    )
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. sub-strokecase0022")
    parser.add_argument(
        "--slice",
        type=int,
        default=None,
        help="Index into the subject's brain-tissue-filtered slices (0-based). "
        "Defaults to the first lesion-present slice, or slice 0 if none.",
    )
    parser.add_argument(
        "--allow-non-test",
        action="store_true",
        help="Allow running on a train/val-split subject (default: refuse). "
        "Only use this for exploratory/debugging runs, never for the manuscript's "
        "'Sample System Simulation of Test Data' walkthrough.",
    )
    args = parser.parse_args()

    ensure_directories()

    print(f"=== Sample System Simulation: {args.subject} ===\n")

    split = make_patient_level_split()
    if args.subject in split.test_subjects:
        split_name = "test"
    elif args.subject in split.train_subjects:
        split_name = "train"
    elif args.subject in split.val_subjects:
        split_name = "val"
    else:
        split_name = "UNKNOWN (not in any split -- check the subject ID)"
    print(f"[0/5] Split membership check: {args.subject} -> {split_name}")
    if split_name != "test":
        if not args.allow_non_test:
            raise SystemExit(
                f"Refusing: {args.subject} is in the '{split_name}' split, not 'test'. "
                f"A 'Sample System Simulation of Test Data' walkthrough must use a held-out "
                f"test-split subject. Pass --allow-non-test to override deliberately."
            )
        print(f"      WARNING: proceeding anyway on a '{split_name}'-split subject (--allow-non-test set).")
    print()

    print("[1/5] Loading DWI volume and expert mask, extracting slices...")
    case = get_case(args.subject, root=RAW_DATA_DIR)
    print(f"      DWI present: {case.has_dwi} | mask present: {case.has_mask}")
    samples = preprocess_case(case)
    if not samples:
        raise SystemExit(f"No usable slices for {args.subject} (check the subject ID / dataset path).")
    print(f"      {len(samples)} slices survived brain-tissue filtering.")

    if args.slice is not None:
        if not (0 <= args.slice < len(samples)):
            raise SystemExit(f"--slice {args.slice} is out of range (0..{len(samples) - 1}).")
        slice_index = args.slice
    else:
        lesion_present = [i for i, s in enumerate(samples) if s.label == 1]
        slice_index = lesion_present[0] if lesion_present else 0

    sample = samples[slice_index]
    lesion_pixels = int(sample.mask.astype(bool).sum())
    ground_truth_present = sample.label == 1
    ground_truth = "lesion-present" if ground_truth_present else "lesion-absent"
    print(f"      Using slice {slice_index}: ground truth = {ground_truth} ({lesion_pixels}px)\n")

    image_tensor = torch.from_numpy(sample.image).unsqueeze(0).float()

    print("[2/5] Loading trained checkpoints and running both models...")
    results: dict = {}
    for model_name in ("baseline", "attention"):
        model, checkpoint = load_model(model_name)
        with torch.no_grad():
            prob = model(image_tensor.unsqueeze(0).to(DEVICE)).item()
        results[model_name] = {"model": model, "checkpoint": checkpoint, "probability": prob}
        print(
            f"      {model_name:9s} checkpoint (epoch {checkpoint['epoch']}, "
            f"val_loss={checkpoint['val_loss']:.4f}) -> P(lesion) = {prob:.3f}"
        )
    print()

    print("[3/5] Applying decision thresholds (default 0.5, and F1-optimal from validation)...")
    for model_name in ("baseline", "attention"):
        prob = results[model_name]["probability"]
        f1_threshold = get_f1_threshold(model_name, results[model_name]["model"])
        default_label = label_of(prob, CONFIG.threshold.default_threshold)
        f1_label = label_of(prob, f1_threshold)
        results[model_name]["f1_threshold"] = f1_threshold
        results[model_name]["default_label"] = default_label
        results[model_name]["f1_label"] = f1_label
        print(f"      {model_name:9s} @ 0.5 threshold:            {default_label}")
        print(f"      {model_name:9s} @ {f1_threshold:.2f} threshold (F1-optimal): {f1_label}")
    print()

    print("[4/5] Generating Grad-CAM heatmap (attention-gated model only --")
    print("      the baseline model has no Attention Gate for Grad-CAM to hook)...")
    gradcam = GradCAM(results["attention"]["model"], results["attention"]["model"].conv_blocks[-1].attention_gate)
    heatmap = gradcam.generate(image_tensor)
    print("      Heatmap generated and upsampled to 224x224.\n")

    print("[5/5] Rendering the walkthrough figure...")

    fig = render_simulation_figure(
        subject_id=args.subject,
        slice_index=slice_index,
        image=sample.image,
        mask=sample.mask,
        heatmap=heatmap,
        ground_truth_present=ground_truth_present,
        lesion_pixels=lesion_pixels,
        baseline_probability=results["baseline"]["probability"],
        baseline_label=results["baseline"]["default_label"],
        attention_probability=results["attention"]["probability"],
        attention_label=results["attention"]["default_label"],
    )

    out_path = GRADCAM_DIR / f"simulation_{args.subject}_slice{slice_index}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved to: {out_path}")


if __name__ == "__main__":
    main()
