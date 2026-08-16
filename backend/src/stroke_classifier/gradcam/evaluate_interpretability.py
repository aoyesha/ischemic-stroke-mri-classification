"""Full test-set Grad-CAM / Dice interpretability evaluation, using a
size-balanced, validation-selected PERCENTILE binarization threshold.

Earlier versions of this script searched for a single absolute heatmap
cutoff (e.g. "0.5 out of 1.0") shared across every image. That search kept
converging to the very edge of the allowed range regardless of whether the
objective was a plain average or a size-balanced average, because large-
and small-lesion slices want opposite things from an absolute cutoff:
large lesions favor a very permissive (low) threshold, small lesions do not,
and neither compromise is genuinely good for both.

This version instead binarizes each heatmap at its own top `top_percent`%
of pixel values -- a per-image RELATIVE threshold that adapts to each
image's own activation distribution, rather than one universal absolute
number.

Threshold (percentile) selection still follows the manuscript's RQ4
pattern: searched on the validation split only, then applied fixed to
report the final test-set numbers. The search objective remains SIZE-
BALANCED (equal-weight average of small-lesion and large-lesion mean Dice),
same rationale as the class-weighted BCE loss used during training.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from stroke_classifier.config import CHECKPOINT_DIR, DEVICE, METRICS_DIR, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.gradcam.dice import gradcam_dice_percentile
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn

# Diagnostic bucket boundary for this analysis only -- NOT a manuscript
# value. Used to test whether low Dice scores cluster on small/edge-of-
# lesion slices (expected Grad-CAM behavior) rather than being a sign of
# genuinely poor localization.
SMALL_LESION_MAX_PIXELS = 50

# Search range for the per-image "top N% of pixels" percentile threshold.
# NOT a manuscript value -- this is a new parameter specific to the
# percentile binarization approach, chosen to cover a reasonably wide,
# fine-grained range of how much of each heatmap counts as "attended."
PERCENT_SEARCH_RANGE = (0.1, 50.0)
PERCENT_SEARCH_STEP = 0.1


def summarize(values: list[float]) -> dict:
    arr = np.array(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()) if len(arr) else float("nan"),
        "std": float(arr.std()) if len(arr) else float("nan"),
        "min": float(arr.min()) if len(arr) else float("nan"),
        "max": float(arr.max()) if len(arr) else float("nan"),
    }


def compute_heatmaps_and_masks(gradcam: GradCAM, dataset, positive_indices: list[int]):
    """Run Grad-CAM once per lesion-present slice; return (heatmaps, masks)."""

    heatmaps = []
    masks = []
    for i in positive_indices:
        image, _ = dataset[i]
        mask = dataset.masks[i]
        heatmaps.append(gradcam.generate(image))
        masks.append(mask)
    return heatmaps, masks


def find_best_gradcam_percent_balanced(
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
    lesion_pixel_counts: list[int],
    small_max_pixels: int,
):
    """Search PERCENT_SEARCH_RANGE for the top-N%-of-pixels value that
    maximizes a SIZE-BALANCED mean Dice on validation data: the average of
    the small-lesion-slice mean and the large-lesion-slice mean, weighted
    equally regardless of group size. Must be called on VALIDATION data only.

    Returns (best_top_percent, best_balanced_dice, best_small_dice, best_large_dice).
    """

    pixel_counts = np.array(lesion_pixel_counts)
    small_mask = pixel_counts <= small_max_pixels
    large_mask = ~small_mask

    low, high = PERCENT_SEARCH_RANGE
    best_top_percent = low
    best_balanced_dice = -1.0
    best_small_dice = float("nan")
    best_large_dice = float("nan")

    top_percent = low
    while top_percent <= high + 1e-9:
        scores = np.array([gradcam_dice_percentile(h, m, top_percent) for h, m in zip(heatmaps, masks)])
        small_dice = float(scores[small_mask].mean()) if small_mask.any() else float("nan")
        large_dice = float(scores[large_mask].mean()) if large_mask.any() else float("nan")
        balanced_dice = float(np.nanmean([small_dice, large_dice]))

        if balanced_dice > best_balanced_dice:
            best_balanced_dice = balanced_dice
            best_top_percent = top_percent
            best_small_dice = small_dice
            best_large_dice = large_dice

        top_percent += PERCENT_SEARCH_STEP

    return round(best_top_percent, 1), best_balanced_dice, best_small_dice, best_large_dice


def main() -> None:
    ensure_directories()

    model = build_attention_gated_cnn().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded attention checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)
    test_ds = StrokeSliceDataset("test", split.test_subjects, train=False)

    gradcam = GradCAM(model, model.conv_blocks[-1].attention_gate)

    # ---- Percentile search on VALIDATION only, size-balanced objective ----
    val_positive_indices = [i for i in range(len(val_ds)) if val_ds.labels[i] == 1]
    print(
        f"Computing Grad-CAM heatmaps for {len(val_positive_indices)} lesion-present validation "
        f"slices to search for the best top-N% percentile threshold..."
    )
    val_heatmaps, val_masks = compute_heatmaps_and_masks(gradcam, val_ds, val_positive_indices)
    val_lesion_pixel_counts = [int(m.astype(bool).sum()) for m in val_masks]

    best_top_percent, best_balanced_dice, best_val_small_dice, best_val_large_dice = (
        find_best_gradcam_percent_balanced(
            val_heatmaps, val_masks, val_lesion_pixel_counts, SMALL_LESION_MAX_PIXELS
        )
    )
    print(
        f"Selected Grad-CAM percentile threshold (size-balanced search on validation): "
        f"top {best_top_percent}% of pixels\n"
        f"  validation small-lesion mean Dice at this threshold: {best_val_small_dice:.3f}\n"
        f"  validation large-lesion mean Dice at this threshold: {best_val_large_dice:.3f}\n"
        f"  balanced mean Dice (equal-weight average of the two groups): {best_balanced_dice:.3f}"
    )

    # ---- Final report on TEST at the fixed, validation-selected percentile ----
    test_positive_indices = [i for i in range(len(test_ds)) if test_ds.labels[i] == 1]
    print(f"Computing Grad-CAM heatmaps for {len(test_positive_indices)} lesion-present test slices...")
    test_heatmaps, test_masks = compute_heatmaps_and_masks(gradcam, test_ds, test_positive_indices)

    test_scores = np.array(
        [gradcam_dice_percentile(h, m, best_top_percent) for h, m in zip(test_heatmaps, test_masks)]
    )
    lesion_pixel_counts = np.array([int(m.astype(bool).sum()) for m in test_masks])
    small_mask = lesion_pixel_counts <= SMALL_LESION_MAX_PIXELS
    large_mask = ~small_mask

    overall = summarize(test_scores.tolist())
    small = summarize(test_scores[small_mask].tolist())
    large = summarize(test_scores[large_mask].tolist())

    results = {
        "gradcam_target_layer": "conv_blocks[-1].attention_gate (post-attention-gate features)",
        "binarization_method": "per-image top-N% percentile",
        "threshold_selected_on": "validation",
        "threshold_selection_objective": "size-balanced (equal-weight average of small-lesion and large-lesion mean Dice)",
        "selected_top_percent": best_top_percent,
        "validation_small_lesion_mean_dice_at_selected_threshold": best_val_small_dice,
        "validation_large_lesion_mean_dice_at_selected_threshold": best_val_large_dice,
        "validation_balanced_mean_dice_at_selected_threshold": best_balanced_dice,
        "n_lesion_present_test_slices": len(test_positive_indices),
        "n_test_subjects": len(split.test_subjects),
        "small_lesion_max_pixels": SMALL_LESION_MAX_PIXELS,
        "test_results": {
            "overall": overall,
            "small_lesion_slices": small,
            "large_lesion_slices": large,
        },
    }

    print(f"\n=== Test-set Grad-CAM Dice @ top {best_top_percent}% percentile threshold ===")
    print(f"  overall:                              mean={overall['mean']:.3f} std={overall['std']:.3f} (n={overall['n']})")
    print(f"  small-lesion slices (<= {SMALL_LESION_MAX_PIXELS}px): mean={small['mean']:.3f} std={small['std']:.3f} (n={small['n']})")
    print(f"  large-lesion slices (> {SMALL_LESION_MAX_PIXELS}px):  mean={large['mean']:.3f} std={large['std']:.3f} (n={large['n']})")

    results_path = METRICS_DIR / "attention_gradcam_dice_test_final.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to: {results_path}")


if __name__ == "__main__":
    main()