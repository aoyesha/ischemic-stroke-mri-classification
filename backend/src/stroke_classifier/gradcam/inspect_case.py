"""Inspect Grad-CAM + prediction for one specific subject/slice from the
ISLES-2022 dataset, rather than an automatically-selected example.

Usage:
    python -m stroke_classifier.gradcam.inspect_case --subject sub-strokecase0022
    python -m stroke_classifier.gradcam.inspect_case --subject sub-strokecase0022 --slice 5

If --slice is omitted, the first lesion-present slice for that subject is
used (or slice 0 if the subject has none). --slice refers to the Nth
surviving slice after brain-tissue filtering (same order preprocess_case()
returns), not the raw NIfTI volume's z-index.
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from stroke_classifier.config import CHECKPOINT_DIR, DEVICE, GRADCAM_DIR, RAW_DATA_DIR, ensure_directories
from stroke_classifier.data.paths import get_case
from stroke_classifier.data.preprocessing import preprocess_case
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import build_attention_gated_cnn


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
    parser = argparse.ArgumentParser(description="Inspect Grad-CAM for one specific subject/slice.")
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. sub-strokecase0022")
    parser.add_argument(
        "--slice",
        type=int,
        default=None,
        help="Index into the subject's brain-tissue-filtered slices (0-based). "
        "Defaults to the first lesion-present slice, or slice 0 if none.",
    )
    args = parser.parse_args()

    ensure_directories()

    model = build_attention_gated_cnn().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded attention checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    case = get_case(args.subject, root=RAW_DATA_DIR)
    print(f"Subject: {args.subject} | DWI exists: {case.has_dwi} | mask exists: {case.has_mask}")

    samples = preprocess_case(case)
    if not samples:
        raise SystemExit(f"No usable slices found for {args.subject} (check the subject ID / dataset path).")

    print(f"{len(samples)} usable slices found for this subject (after brain-tissue filtering).")

    if args.slice is not None:
        if not (0 <= args.slice < len(samples)):
            raise SystemExit(f"--slice {args.slice} is out of range (0..{len(samples) - 1}).")
        slice_index = args.slice
    else:
        lesion_present = [i for i, s in enumerate(samples) if s.label == 1]
        slice_index = lesion_present[0] if lesion_present else 0

    sample = samples[slice_index]
    lesion_pixels = int(sample.mask.astype(bool).sum())
    print(f"Using slice index {slice_index} (label={sample.label}, lesion_pixels={lesion_pixels})")

    image_tensor = torch.from_numpy(sample.image).unsqueeze(0).float()  # (1, H, W)

    gradcam = GradCAM(model, model.conv_blocks[-1].attention_gate)
    heatmap = gradcam.generate(image_tensor)

    with torch.no_grad():
        prob = model(image_tensor.unsqueeze(0).to(DEVICE)).item()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    render_panel(axes, sample.image, heatmap, sample.mask, args.subject, prob, lesion_pixels)
    fig.tight_layout()

    out_path = GRADCAM_DIR / f"gradcam_{args.subject}_slice{slice_index}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Predicted lesion probability: {prob:.3f}")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()