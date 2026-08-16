"""Training loop for the baseline and attention-gated 2D CNN stroke classifiers.

Optimization setup per manuscript p.58, p.61: Adam (lr=0.001), batch size 32,
up to 30 epochs, binary cross-entropy loss with class weighting for the
lesion-present/lesion-absent imbalance, early stopping on validation loss.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from stroke_classifier.config import CONFIG, DEVICE, CHECKPOINT_DIR, METRICS_DIR, RANDOM_SEED, ensure_directories
from stroke_classifier.data.dataset import StrokeSliceDataset
from stroke_classifier.data.splits import make_patient_level_split
from stroke_classifier.models.cnn import build_attention_gated_cnn, build_baseline_cnn


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: np.ndarray) -> tuple[float, float]:
    """Balanced class weights (manuscript p.55: class-weighted loss to
    counter lesion-present slices being the minority class).

    Standard "balanced" formula: weight_c = N_total / (2 * N_c).
    """

    n_total = len(labels)
    n_pos = int(labels.sum())
    n_neg = n_total - n_pos

    weight_neg = n_total / (2.0 * n_neg) if n_neg > 0 else 1.0
    weight_pos = n_total / (2.0 * n_pos) if n_pos > 0 else 1.0
    return weight_neg, weight_pos


def weighted_bce_loss(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    weight_neg: float,
    weight_pos: float,
) -> torch.Tensor:
    """Binary cross-entropy with per-sample weights based on class.

    The model already applies sigmoid internally (cnn.py), so this uses
    plain BCELoss (not BCEWithLogitsLoss) with a per-sample weight tensor
    built from each sample's label.
    """

    sample_weights = torch.where(
        labels == 1,
        torch.full_like(labels, weight_pos),
        torch.full_like(labels, weight_neg),
    )
    loss_fn = nn.BCELoss(weight=sample_weights)
    return loss_fn(outputs, labels)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    weight_neg: float,
    weight_pos: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one epoch. If optimizer is given, trains; otherwise evaluates only."""

    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = weighted_bce_loss(outputs, labels, weight_neg, weight_pos)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def train_model(model_name: str) -> Path:
    """Train one architecture end to end with early stopping. Returns the
    path to the best checkpoint saved.
    """

    assert model_name in ("baseline", "attention"), model_name

    set_seed()
    ensure_directories()

    split = make_patient_level_split()
    train_ds = StrokeSliceDataset("train", split.train_subjects, train=True)
    val_ds = StrokeSliceDataset("val", split.val_subjects, train=False)

    weight_neg, weight_pos = compute_class_weights(train_ds.labels)
    print(f"Class weights -- lesion-absent: {weight_neg:.3f}, lesion-present: {weight_pos:.3f}")

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG.training.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG.training.batch_size, shuffle=False, num_workers=0
    )

    model = (build_attention_gated_cnn() if model_name == "attention" else build_baseline_cnn()).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG.training.learning_rate)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    history: list[dict] = []

    for epoch in range(1, CONFIG.training.max_epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, weight_neg, weight_pos, optimizer=optimizer)
        val_loss = run_epoch(model, val_loader, weight_neg, weight_pos, optimizer=None)
        elapsed = time.time() - t0

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        improved = val_loss < best_val_loss
        marker = " (best so far, saved)" if improved else ""
        print(
            f"[{model_name}] epoch {epoch:02d}/{CONFIG.training.max_epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"({elapsed:.1f}s){marker}"
        )

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= CONFIG.training.early_stopping_patience:
                print(
                    f"[{model_name}] early stopping at epoch {epoch} "
                    f"(no val_loss improvement for {CONFIG.training.early_stopping_patience} epochs)"
                )
                break

    history_path = METRICS_DIR / f"{model_name}_training_history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    print(f"[{model_name}] best val_loss={best_val_loss:.4f}, checkpoint: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the stroke lesion classifier.")
    parser.add_argument(
        "--model",
        choices=("baseline", "attention", "both"),
        default="both",
        help="Which architecture to train (default: both).",
    )
    args = parser.parse_args()

    if args.model in ("baseline", "both"):
        train_model("baseline")
    if args.model in ("attention", "both"):
        train_model("attention")


if __name__ == "__main__":
    main()