"""Broader Grad-CAM visualization grid: shows several representative test
examples together (not just the size extremes), so the manuscript's
interpretability figure isn't limited to two cherry-picked cases.

Selects: largest lesion, smallest lesion, a median-sized (typical) lesion,
the highest-confidence correct prediction, the most borderline/uncertain
prediction, and a false negative on a non-trivial (not tiny) lesion --
a genuine miss, not one explainable purely by the resolution-floor limit.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from stroke_classifier.config import CHECKPOINT_DIR, DEVICE, GRADCAM_DIR, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn

SMALL_LESION_MAX_PIXELS = 50
DECISION_THRESHOLD = 0.5  # matches CONFIG.threshold.default_threshold


def render_panel(ax_row, image, heatmap, mask, title_prefix, probability, lesion_pixels):
    ax_row[0].imshow(image, cmap="gray")
    ax_row[0].set_title(f"{title_prefix}\nInput DWI slice", fontsize=9)
    ax_row[0].axis("off")

    ax_row[1].imshow(image, cmap="gray")
    ax_row[1].imshow(heatmap, cmap="jet", alpha=0.45)
    ax_row[1].set_title(f"Grad-CAM (prob={probability:.3f})", fontsize=9)
    ax_row[1].axis("off")

    ax_row[2].imshow(image, cmap="gray")
    ax_row[2].contour(mask, colors="lime", linewidths=1.5, levels=[0.5])
    ax_row[2].set_title(f"Expert mask ({lesion_pixels}px)", fontsize=9)
    ax_row[2].axis("off")


def main() -> None:
    ensure_directories()

    model = build_attention_gated_cnn().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded attention checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    split = make_patient_level_split()
    test_ds = StrokeSliceDataset("test", split.test_subjects, train=False)

    positive_indices = [i for i in range(len(test_ds)) if test_ds.labels[i] == 1]
    lesion_pixel_counts = np.array([int(test_ds.masks[i].astype(bool).sum()) for i in positive_indices])

    # Get model probabilities for every lesion-present test slice up front
    # (before any Grad-CAM hook is registered), so selection by
    # confidence/correctness doesn't need a hook at all.
    probs = []
    with torch.no_grad():
        for i in positive_indices:
            image_tensor, _ = test_ds[i]
            prob = model(image_tensor.unsqueeze(0).to(DEVICE)).item()
            probs.append(prob)
    probs = np.array(probs)

    median_size = np.median(lesion_pixel_counts)

    selections = {}
    selections["largest_lesion"] = positive_indices[int(np.argmax(lesion_pixel_counts))]

    small_candidates = [
        (i, px) for i, px in zip(positive_indices, lesion_pixel_counts) if 0 < px <= SMALL_LESION_MAX_PIXELS
    ]
    selections["smallest_lesion"] = min(small_candidates, key=lambda pair: pair[1])[0] if small_candidates else None

    selections["median_lesion"] = positive_indices[int(np.argmin(np.abs(lesion_pixel_counts - median_size)))]

    correct_mask = probs >= DECISION_THRESHOLD
    if correct_mask.any():
        correct_indices = np.array(positive_indices)[correct_mask]
        correct_probs = probs[correct_mask]
        selections["high_confidence_correct"] = int(correct_indices[int(np.argmax(correct_probs))])
    else:
        selections["high_confidence_correct"] = None

    selections["borderline_case"] = positive_indices[int(np.argmin(np.abs(probs - DECISION_THRESHOLD)))]

    incorrect_mask = (probs < DECISION_THRESHOLD) & (lesion_pixel_counts > SMALL_LESION_MAX_PIXELS)
    if incorrect_mask.any():
        incorrect_indices = np.array(positive_indices)[incorrect_mask]
        incorrect_probs = probs[incorrect_mask]
        selections["false_negative_nontrivial"] = int(incorrect_indices[int(np.argmin(incorrect_probs))])
    else:
        selections["false_negative_nontrivial"] = None

    gradcam = GradCAM(model, model.conv_blocks[-1].attention_gate)

    labels_in_order = [
        ("largest_lesion", "Largest lesion"),
        ("smallest_lesion", "Smallest lesion"),
        ("median_lesion", "Median-sized lesion"),
        ("high_confidence_correct", "High-confidence correct"),
        ("borderline_case", "Borderline prediction"),
        ("false_negative_nontrivial", "Missed (false negative)"),
    ]

    valid_rows = [(key, title) for key, title in labels_in_order if selections.get(key) is not None]

    fig, axes = plt.subplots(len(valid_rows), 3, figsize=(12, 4.2 * len(valid_rows)))
    if len(valid_rows) == 1:
        axes = axes.reshape(1, 3)

    for row_index, (key, title) in enumerate(valid_rows):
        index = selections[key]
        image_tensor, _ = test_ds[index]
        mask = test_ds.masks[index]
        lesion_pixels = int(mask.astype(bool).sum())

        heatmap = gradcam.generate(image_tensor)
        with torch.no_grad():
            prob = model(image_tensor.unsqueeze(0).to(DEVICE)).item()

        image_np = image_tensor.squeeze(0).cpu().numpy()
        render_panel(axes[row_index], image_np, heatmap, mask, title, prob, lesion_pixels)

        print(f"[{key}] index={index} lesion_pixels={lesion_pixels} prob={prob:.3f}")

    fig.tight_layout()
    out_path = GRADCAM_DIR / "gradcam_examples_grid.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved grid to: {out_path}")


if __name__ == "__main__":
    main()