"""Evaluation metrics for the stroke lesion classifier.

Implements the manuscript's evaluation metric suite (p.17-18, p.63-65) and
the F1-optimized threshold search (p.60-61, RQ4). The threshold search must
be run on the validation split only and then applied, unchanged, to the
held-out test split -- never fit on test data.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from stroke_classifier.config import CONFIG


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Compute the full metric suite at a given decision threshold.

    labels: (N,) int array of ground-truth 0/1 labels.
    probs:  (N,) float array of model sigmoid outputs in [0, 1].
    """

    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    sensitivity = recall_score(labels, preds, zero_division=0)  # a.k.a. recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(labels, preds, zero_division=0)

    # ROC-AUC and ROC curve need both classes present to be defined.
    if len(np.unique(labels)) > 1:
        roc_auc = roc_auc_score(labels, probs)
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_points = [
            {"fpr": float(x), "tpr": float(y)}
            for x, y in zip(fpr, tpr)
        ]
    else:
        roc_auc = float("nan")
        roc_points = []

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "roc_curve": roc_points,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def find_best_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Search for the F1-optimal decision threshold (manuscript p.60-61, RQ4).

    Must be called on the VALIDATION split only -- never on the test split --
    per the manuscript's explicit constraint that threshold selection cannot
    use held-out test data.
    """

    low, high = CONFIG.threshold.threshold_search_range
    step = CONFIG.threshold.threshold_search_step

    best_threshold = CONFIG.threshold.default_threshold
    best_f1 = -1.0

    threshold = low
    while threshold <= high + 1e-9:
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
        threshold += step

    return round(best_threshold, 2)


if __name__ == "__main__":
    # Self-test with synthetic data -- no model or checkpoint needed. Just
    # confirms the metric math and threshold search behave sensibly.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=200)
    probs = np.clip(labels * 0.6 + rng.normal(0, 0.25, size=200) + 0.2, 0, 1)

    default_metrics = compute_metrics(
        labels,
        probs,
        CONFIG.threshold.default_threshold,
    )

    print("Metrics @ default threshold 0.5:")
    for k, v in default_metrics.items():
        print(f"  {k}: {v}")

    best_t = find_best_threshold(labels, probs)
    best_metrics = compute_metrics(labels, probs, best_t)

    print(f"\nF1-optimal threshold: {best_t}")
    print("Metrics @ F1-optimal threshold:")
    for k, v in best_metrics.items():
        print(f"  {k}: {v}")