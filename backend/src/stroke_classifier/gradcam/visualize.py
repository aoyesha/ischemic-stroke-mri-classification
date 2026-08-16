"""Grad-CAM visualization: renders heatmap overlays for example test slices so
they can be viewed directly, rather than only examined as raw Dice numbers.

Saves one figure for a large-lesion example and one for a small-lesion
example (per the small-vs-large lesion size finding from
evaluate_interpretability.py), each showing the original DWI slice, the
Grad-CAM heatmap overlay, and the expert lesion mask outline side by side.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- this script only saves
                        # figures to disk (fig.savefig), never displays them,
                        # so it doesn't need a working Tk/Tcl GUI install.
import matplotlib.pyplot as plt
import numpy as np
import torch

from stroke_classifier.config import CHECKPOINT_DIR, DEVICE, GRADCAM_DIR, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn

SMALL_LESION_MAX_PIXELS = 50  # matches evaluate_interpretability.py


def save_gradcam_figure(image, heatmap, mask, probability, lesion_pixels, out_path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input DWI slice")
    axes[0].axis("off")

    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM heatmap")
    axes[1].axis("off")

    axes[2].imshow(image, cmap="gray")
    axes[2].contour(mask, colors="lime", linewidths=1.5, levels=[0.5])
    axes[2].set_title(f"Expert mask ({lesion_pixels}px)")
    axes[2].axis("off")

    fig.suptitle(f"Predicted lesion probability: {probability:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
    lesion_pixel_counts = [int(test_ds.masks[i].astype(bool).sum()) for i in positive_indices]

    # One representative large-lesion example (biggest available) and one
    # small-lesion example (smallest non-empty), so the two figures visibly
    # illustrate the resolution-limit finding from evaluate_interpretability.py.
    large_idx = positive_indices[int(np.argmax(lesion_pixel_counts))]
    small_candidates = [
        (i, px) for i, px in zip(positive_indices, lesion_pixel_counts)
        if 0 < px <= SMALL_LESION_MAX_PIXELS
    ]
    small_idx = min(small_candidates, key=lambda pair: pair[1])[0] if small_candidates else None

    gradcam = GradCAM(model, model.conv_blocks[-1].attention_gate)

    for label, index in (("large_lesion", large_idx), ("small_lesion", small_idx)):
        if index is None:
            print(f"No example found for {label}, skipping.")
            continue

        image_tensor, _ = test_ds[index]
        mask = test_ds.masks[index]
        lesion_pixels = int(mask.astype(bool).sum())

        heatmap = gradcam.generate(image_tensor)

        with torch.no_grad():
            prob = model(image_tensor.unsqueeze(0).to(DEVICE)).item()

        image_np = image_tensor.squeeze(0).cpu().numpy()

        out_path = GRADCAM_DIR / f"gradcam_example_{label}.png"
        save_gradcam_figure(image_np, heatmap, mask, prob, lesion_pixels, out_path)
        print(f"[{label}] index={index} lesion_pixels={lesion_pixels} prob={prob:.3f} -> saved {out_path}")


if __name__ == "__main__":
    main()