"""Scan the test split for good candidate cases to feature in the
manuscript's "Sample System Simulation of Test Data" walkthrough.

A "good" candidate here means a lesion-present slice where both the
baseline and attention-gated models agree with the expert label at the
default 0.5 threshold, the lesion is above the 50px small-lesion cutoff
used elsewhere in this codebase (evaluate_interpretability.py,
visualize_grid.py) -- so Grad-CAM has something reasonably sized to
localize -- and the attention model's heatmap actually overlaps the
expert mask well (ranked by Grad-CAM Dice, using the same size-balanced
percentile threshold evaluate_interpretability.py already selected, if
that's been run; otherwise a fixed default).

A short list of clean lesion-absent true negatives is printed too, for a
"lesion-absent" companion example -- Grad-CAM isn't meaningful there
(nothing to localize), so those aren't Dice-ranked.

IMPORTANT slice-index note: StrokeSliceDataset.slice_indices stores each
slice's *raw, pre-filtering* index within the full NIfTI volume (per
dataset.py's own docstring). simulate_case.py's and inspect_case.py's
--slice argument means something different: the 0-based *position within
that subject's brain-tissue-filtered list* (samples[--slice]), same as
preprocess_case() returns. Those two numbers usually differ once any
slice for that subject has been filtered out. This script reports the
--slice-compatible positional index (reconstructed from array order,
since build_slice_arrays() keeps each subject's slices contiguous and in
preprocess_case() order) -- not the raw volume index -- so the numbers
printed here can be pasted straight into simulate_case.py.

Usage:
    python -m stroke_classifier.gradcam.find_sample_candidates
    python -m stroke_classifier.gradcam.find_sample_candidates --top 8
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from stroke_classifier.config import CHECKPOINT_DIR, CONFIG, DEVICE, METRICS_DIR, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.evaluation.evaluate import get_predictions
from stroke_classifier.gradcam.dice import gradcam_dice_percentile
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn, build_baseline_cnn

SMALL_LESION_MAX_PIXELS = 50  # matches evaluate_interpretability.py / visualize_grid.py
DEFAULT_PERCENT = 10.0  # fallback if evaluate_interpretability.py hasn't been run yet


def load_model(model_name: str):
    model = (build_attention_gated_cnn() if model_name == "attention" else build_baseline_cnn()).to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / f"{model_name}_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def resolve_percent() -> float:
    results_path = METRICS_DIR / "attention_gradcam_dice_test_final.json"
    if results_path.exists():
        with open(results_path) as f:
            saved = json.load(f)
        percent = float(saved["selected_top_percent"])
        print(f"Using validation-selected Grad-CAM percentile threshold: top {percent}% (from {results_path.name})")
        return percent
    print(f"No {results_path.name} found yet -- using a fixed default of top {DEFAULT_PERCENT}% for ranking only.")
    return DEFAULT_PERCENT


def positional_slice_indices(subject_ids) -> list[int]:
    """Rebuild the --slice-compatible positional index (0-based position
    within that subject's own filtered slice list) for every entry in a
    StrokeSliceDataset, from array order alone -- see module docstring.
    """

    seen: dict[str, int] = defaultdict(int)
    positions = []
    for sid in subject_ids:
        positions.append(seen[sid])
        seen[sid] += 1
    return positions


def main() -> None:
    parser = argparse.ArgumentParser(description="Find clean example cases for the manuscript's sample simulation.")
    parser.add_argument("--top", type=int, default=5, help="How many ranked lesion-present candidates to print.")
    args = parser.parse_args()

    ensure_directories()

    baseline = load_model("baseline")
    attention = load_model("attention")

    split = make_patient_level_split()
    test_ds = StrokeSliceDataset("test", split.test_subjects, train=False)
    test_loader = DataLoader(test_ds, batch_size=CONFIG.training.batch_size, shuffle=False, num_workers=0)

    print(f"Scoring {len(test_ds)} test slices with both models...")
    labels, baseline_probs = get_predictions(baseline, test_loader)
    _, attention_probs = get_predictions(attention, test_loader)

    slice_positions = positional_slice_indices(test_ds.subject_ids)

    threshold = CONFIG.threshold.default_threshold
    baseline_correct = (baseline_probs >= threshold).astype(int) == labels
    attention_correct = (attention_probs >= threshold).astype(int) == labels

    # ---- Lesion-present candidates, ranked by Grad-CAM overlap ------------
    percent = resolve_percent()
    gradcam = GradCAM(attention, attention.conv_blocks[-1].attention_gate)

    present_candidates = []
    for i in range(len(test_ds)):
        if labels[i] != 1 or not (baseline_correct[i] and attention_correct[i]):
            continue
        mask = test_ds.masks[i]
        lesion_pixels = int(mask.astype(bool).sum())
        if lesion_pixels <= SMALL_LESION_MAX_PIXELS:
            continue

        image_tensor, _ = test_ds[i]
        heatmap = gradcam.generate(image_tensor)
        dice = gradcam_dice_percentile(heatmap, mask, percent)

        present_candidates.append(
            {
                "subject_id": str(test_ds.subject_ids[i]),
                "slice_index": slice_positions[i],
                "lesion_pixels": lesion_pixels,
                "baseline_prob": float(baseline_probs[i]),
                "attention_prob": float(attention_probs[i]),
                "gradcam_dice": float(dice),
            }
        )

    present_candidates.sort(
        key=lambda c: (c["gradcam_dice"], c["baseline_prob"] + c["attention_prob"]), reverse=True
    )

    print(
        f"\n=== Top {min(args.top, len(present_candidates))} lesion-present candidates "
        f"(both models correct, >{SMALL_LESION_MAX_PIXELS}px, ranked by Grad-CAM/mask overlap) ===\n"
    )
    header = f"{'subject_id':<22} {'slice':>5} {'px':>5} {'baseline P':>11} {'attention P':>12} {'dice':>6}"
    print(header)
    print("-" * len(header))
    for c in present_candidates[: args.top]:
        print(
            f"{c['subject_id']:<22} {c['slice_index']:>5} {c['lesion_pixels']:>5} "
            f"{c['baseline_prob']:>11.3f} {c['attention_prob']:>12.3f} {c['gradcam_dice']:>6.3f}"
        )
    if not present_candidates:
        print("(none found -- try lowering the lesion-size cutoff, or check that both checkpoints are trained.)")

    # ---- Lesion-absent true negatives, unranked (Grad-CAM not meaningful) --
    absent_candidates = [
        {"subject_id": str(test_ds.subject_ids[i]), "slice_index": slice_positions[i]}
        for i in range(len(test_ds))
        if labels[i] == 0 and baseline_correct[i] and attention_correct[i]
    ]

    print(f"\n=== Lesion-absent true negatives (both models correct) -- {len(absent_candidates)} available, showing 5 ===\n")
    for c in absent_candidates[:5]:
        print(f"{c['subject_id']:<22} slice {c['slice_index']}")

    print("\nRun any of the above through:")
    print("  python -m stroke_classifier.gradcam.simulate_case --subject <subject_id> --slice <slice>")
    print("(the slice numbers above already match simulate_case.py's --slice convention -- see module docstring)")


if __name__ == "__main__":
    main()
