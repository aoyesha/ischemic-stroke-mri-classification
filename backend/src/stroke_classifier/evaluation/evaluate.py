"""Evaluate trained checkpoints on the held-out test split.

Threshold selection happens on the validation split only (manuscript
p.60-61, RQ4); the reported metrics come from the test split, evaluated at
both the default 0.5 threshold and that validation-selected threshold.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from stroke_classifier.config import CONFIG, DEVICE, CHECKPOINT_DIR, METRICS_DIR, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.evaluation.metrics import compute_metrics, find_best_threshold
from stroke_classifier.models.cnn import build_attention_gated_cnn, build_baseline_cnn


def get_predictions(model, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a full DataLoader, return (labels, probs) as numpy arrays."""

    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            probs = model(images).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    labels_arr = np.concatenate(all_labels).astype(int)
    probs_arr = np.concatenate(all_probs)
    return labels_arr, probs_arr


def load_checkpoint(model_name: str):
    assert model_name in ("baseline", "attention"), model_name

    model = (build_attention_gated_cnn() if model_name == "attention" else build_baseline_cnn()).to(DEVICE)
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded {model_name} checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")
    return model


def get_checkpoint_metadata(model_name: str) -> dict:
    """Read a checkpoint's saved epoch/val_loss without building the model
    (used by the API to surface real checkpoint provenance instead of the
    frontend mockup's fabricated model-version fields).
    """

    assert model_name in ("baseline", "attention"), model_name

    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    return {"epoch": checkpoint["epoch"], "val_loss": checkpoint["val_loss"]}


def evaluate_model(model_name: str) -> dict:
    ensure_directories()

    split = make_patient_level_split()
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)
    test_ds = StrokeSliceDataset("test", split.test_subjects, train=False)

    val_loader = DataLoader(val_ds, batch_size=CONFIG.training.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=CONFIG.training.batch_size, shuffle=False, num_workers=0)

    model = load_checkpoint(model_name)

    # Threshold search happens on the VALIDATION split only (manuscript p.60-61).
    val_labels, val_probs = get_predictions(model, val_loader)
    best_threshold = find_best_threshold(val_labels, val_probs)
    print(f"[{model_name}] F1-optimal threshold (from validation): {best_threshold}")

    # Final reported metrics come from the held-out TEST split.
    test_labels, test_probs = get_predictions(model, test_loader)

    default_metrics = compute_metrics(test_labels, test_probs, CONFIG.threshold.default_threshold)
    optimized_metrics = compute_metrics(test_labels, test_probs, best_threshold)

    results = {
        "model": model_name,
        "n_test_slices": int(len(test_labels)),
        "default_threshold_metrics": default_metrics,
        "f1_optimized_threshold_metrics": optimized_metrics,
    }

    results_path = METRICS_DIR / f"{model_name}_test_metrics.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Per-slice predictions, for the frontend's Predictions Details page
    # (case ID, slice index, probability, predicted label at both
    # thresholds, ground truth) -- get_predictions() above only returns
    # flat label/prob arrays, so pair them back up with the dataset's
    # parallel subject_id/slice_index arrays (same order, since the test
    # DataLoader is built with shuffle=False).
    default_threshold = CONFIG.threshold.default_threshold
    predictions = [
        {
            "case_id": str(test_ds.subject_ids[i]),
            "slice_index": int(test_ds.slice_indices[i]),
            "probability": float(test_probs[i]),
            "ground_truth": int(test_labels[i]),
            "predicted_label_default": int(test_probs[i] >= default_threshold),
            "predicted_label_f1_optimized": int(test_probs[i] >= best_threshold),
        }
        for i in range(len(test_labels))
    ]
    predictions_path = METRICS_DIR / f"{model_name}_test_predictions.json"
    with open(predictions_path, "w") as f:
        json.dump({"model": model_name, "f1_optimized_threshold": best_threshold, "predictions": predictions}, f)

    print(f"\n[{model_name}] TEST SET RESULTS (n={len(test_labels)} slices)")
    print(f"  @ default threshold 0.5:")
    for k, v in default_metrics.items():
        print(f"    {k}: {v}")
    print(f"  @ F1-optimized threshold {best_threshold} (selected on validation):")
    for k, v in optimized_metrics.items():
        print(f"    {k}: {v}")
    print(f"  Saved to: {results_path}")
    print(f"  Per-slice predictions saved to: {predictions_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoints on the test set.")
    parser.add_argument(
        "--model",
        choices=("baseline", "attention", "both"),
        default="both",
        help="Which architecture to evaluate (default: both).",
    )
    args = parser.parse_args()

    if args.model in ("baseline", "both"):
        evaluate_model("baseline")
    if args.model in ("attention", "both"):
        evaluate_model("attention")


if __name__ == "__main__":
    main()