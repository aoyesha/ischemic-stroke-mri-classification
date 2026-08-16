"""Dice coefficient between Grad-CAM heatmaps and expert lesion masks
(EvaluationConfig.interpretability_metric).

Quantifies how well the model's Grad-CAM attention overlaps with the ground-
truth lesion annotated by expert radiologists -- a heatmap that lights up in
plausible-looking but wrong regions would score well on accuracy/F1 but
poorly here.
"""

from __future__ import annotations

import numpy as np

# NOTE: the manuscript excerpts referenced so far (p.14-15, p.58-59) don't
# state an explicit numeric threshold for binarizing a Grad-CAM heatmap
# before computing Dice against the expert mask. 0.5 (half of the normalized
# [0, 1] heatmap range) is used as a documented, conservative default --
# check the manuscript's interpretability/evaluation section for an explicit
# value and update this constant if it specifies one.
HEATMAP_BINARIZATION_THRESHOLD = 0.5


def dice_coefficient(prediction_mask: np.ndarray, ground_truth_mask: np.ndarray) -> float:
    """Standard Dice overlap coefficient between two binary masks.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Returns 1.0 if both masks are empty (perfect agreement on "no lesion"),
    matching the convention used elsewhere in medical image segmentation
    literature to avoid an undefined 0/0.
    """

    pred = prediction_mask.astype(bool)
    gt = ground_truth_mask.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()

    if total == 0:
        return 1.0

    return float(2.0 * intersection / total)


def gradcam_dice(
    heatmap: np.ndarray,
    ground_truth_mask: np.ndarray,
    threshold: float = HEATMAP_BINARIZATION_THRESHOLD,
) -> float:
    """Binarize a normalized [0, 1] Grad-CAM heatmap at `threshold`, then
    compute its Dice overlap against the expert lesion mask.
    """

    binarized = heatmap >= threshold
    return dice_coefficient(binarized, ground_truth_mask)

def percentile_binarize(heatmap: np.ndarray, top_percent: float) -> np.ndarray:
    """Binarize a heatmap by keeping only its top `top_percent`% of pixel
    values, rather than a fixed absolute cutoff. Adapts per-image to that
    image's own activation distribution -- useful when a single global
    absolute threshold doesn't serve heterogeneous lesion sizes well.
    """

    if top_percent <= 0:
        return np.zeros_like(heatmap, dtype=bool)
    if top_percent >= 100:
        return np.ones_like(heatmap, dtype=bool)

    cutoff_value = np.percentile(heatmap, 100.0 - top_percent)
    return heatmap >= cutoff_value


def gradcam_dice_percentile(heatmap: np.ndarray, ground_truth_mask: np.ndarray, top_percent: float) -> float:
    """Binarize a Grad-CAM heatmap by keeping its top `top_percent`% of
    pixel values (a per-image relative threshold), then compute Dice
    overlap against the expert lesion mask.
    """

    binarized = percentile_binarize(heatmap, top_percent)
    return dice_coefficient(binarized, ground_truth_mask)

if __name__ == "__main__":
    import numpy as np
    import torch

    from stroke_classifier.config import CHECKPOINT_DIR, DEVICE
    from stroke_classifier.data.dataset import StrokeSliceDataset
    from stroke_classifier.data.splits import make_patient_level_split
    from stroke_classifier.gradcam.gradcam import GradCAM
    from stroke_classifier.models.cnn import build_attention_gated_cnn

    model = build_attention_gated_cnn().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)

    gradcam = GradCAM(model, model.final_conv_layer())

    positive_indices = [i for i in range(len(val_ds)) if val_ds.labels[i] == 1][:10]
    dice_scores = []
    for i in positive_indices:
        image, label = val_ds[i]
        mask = val_ds.masks[i]
        heatmap = gradcam.generate(image)
        score = gradcam_dice(heatmap, mask)
        dice_scores.append(score)
        print(f"  sample {i}: dice={score:.3f}")

    print(f"\nmean Dice over {len(dice_scores)} lesion-present val slices: {np.mean(dice_scores):.3f}")