"""Threshold sweep: how the confusion matrix (TN/FP/FN/TP) and ALL classification
metrics (accuracy, precision, sensitivity, specificity, F1, AUC) change as the
decision threshold is raised (0.6, 0.7, 0.8, 0.9), for both models. A second
table per model shows the change (delta) versus the reference threshold.

Run from the backend folder (no GPU, no retraining, no checkpoints needed):

    python threshold_sweep.py
    python threshold_sweep.py --thresholds 0.5 0.6 0.7 0.8 0.9 0.95
    python threshold_sweep.py --csv          # also saves outputs/test_results/threshold_sweep.csv

It only reads the per-slice probabilities already saved by evaluate.py:
    outputs/metrics/baseline_test_predictions.json
    outputs/metrics/attention_test_predictions.json

NOTE: these are TEST-set predictions. This is for looking at the tradeoff
(exploratory sensitivity analysis). The manuscript's rule still applies: if a
new *official* threshold is ever adopted, it must be chosen on the validation
split, not by picking the best-looking row here.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent
DEFAULT_METRICS_DIR = BACKEND_ROOT / "outputs" / "metrics"
DEFAULT_CSV_PATH = BACKEND_ROOT / "outputs" / "test_results" / "threshold_sweep.csv"

MODELS = (("baseline", "Baseline 2D CNN"), ("attention", "Attention-Gated 2D CNN"))


def load_predictions(metrics_dir: Path, model: str):
    path = metrics_dir / f"{model}_test_predictions.json"
    if not path.exists():
        raise SystemExit(
            f"Missing {path}\nRun first:  python -m stroke_classifier.evaluation.evaluate --model both"
        )
    with open(path) as f:
        saved = json.load(f)
    preds = saved["predictions"]
    labels = np.array([p["ground_truth"] for p in preds], dtype=int)
    probs = np.array([p["probability"] for p in preds], dtype=float)
    return labels, probs, float(saved["f1_optimized_threshold"])


def auc_from_probs(labels: np.ndarray, probs: np.ndarray) -> float:
    """Threshold-independent AUC (rank / Mann-Whitney form, ties averaged)."""
    order = np.argsort(probs, kind="mergesort")
    sorted_probs = probs[order]
    ranks = np.empty(len(probs), dtype=float)
    i = 0
    while i < len(probs):
        j = i
        while j + 1 < len(probs) and sorted_probs[j + 1] == sorted_probs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metrics_at(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())

    def div(a, b):
        return a / b if b else 0.0

    precision = div(tp, tp + fp)
    sensitivity = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = div(2 * precision * sensitivity, precision + sensitivity)
    return {
        "threshold": threshold,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "errors": fp + fn,
        "accuracy": div(tp + tn, len(labels)),
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
    }


METRIC_KEYS = ["accuracy", "precision", "sensitivity", "specificity", "f1"]
COUNT_KEYS = ["tn", "fp", "fn", "tp"]


def print_table(title: str, rows: list[tuple[str, dict]], auc: float, n: int, n_pos: int) -> None:
    line = "-" * 124
    print()
    print("=" * 124)
    print(f"{title}   (test set: {n} slices, {n_pos} lesion-present / {n - n_pos} lesion-absent)")
    print("=" * 124)
    print(f"{'Threshold':<15}{'TN':>6}{'FP':>6}{'FN':>6}{'TP':>6}{'FP+FN':>8}"
          f"{'Accuracy':>10}{'Precision':>11}{'Sensitivity':>13}{'Specificity':>13}{'F1':>8}{'AUC':>8}")
    print(line)
    for label, m in rows:
        print(f"{label:<15}{m['tn']:>6}{m['fp']:>6}{m['fn']:>6}{m['tp']:>6}{m['errors']:>8}"
              f"{m['accuracy']:>10.3f}{m['precision']:>11.3f}{m['sensitivity']:>13.3f}"
              f"{m['specificity']:>13.3f}{m['f1']:>8.3f}{auc:>8.3f}")
    print(line)

    # Delta table: change vs. the first (reference) row.
    ref_label, ref = rows[0]
    print(f"\nCHANGE (delta) vs. reference threshold {ref_label}   (+ = went up, - = went down)")
    print(line)
    print(f"{'Threshold':<15}{'dTN':>6}{'dFP':>6}{'dFN':>6}{'dTP':>6}{'dFP+FN':>8}"
          f"{'dAccuracy':>10}{'dPrecision':>11}{'dSensitivity':>13}{'dSpecificity':>13}{'dF1':>8}{'dAUC':>8}")
    print(line)
    for label, m in rows[1:]:
        counts = "".join(f"{m[k] - ref[k]:>+6d}" for k in COUNT_KEYS)
        err = f"{m['errors'] - ref['errors']:>+8d}"
        mets = (f"{m['accuracy'] - ref['accuracy']:>+10.3f}{m['precision'] - ref['precision']:>+11.3f}"
                f"{m['sensitivity'] - ref['sensitivity']:>+13.3f}{m['specificity'] - ref['specificity']:>+13.3f}"
                f"{m['f1'] - ref['f1']:>+8.3f}{0.0:>+8.3f}")
        print(f"{label:<15}{counts}{err}{mets}")
    print(line)
    print(f"AUC = {auc:.3f} at every threshold (it scores the ranking of all probabilities, so dAUC is always 0).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold sweep on saved test-set predictions.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9],
                        help="Thresholds to try (default: 0.5 0.6 0.7 0.8 0.9). The FIRST one is the reference for the delta table.")
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR,
                        help="Folder holding *_test_predictions.json (default: outputs/metrics).")
    parser.add_argument("--csv", action="store_true", help="Also save the results to a CSV file.")
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH)
    args = parser.parse_args()

    csv_rows = []
    for model, display in MODELS:
        labels, probs, f1_thr = load_predictions(args.metrics_dir, model)
        auc = auc_from_probs(labels, probs)

        rows = [(f"{t:.2f}", metrics_at(labels, probs, t)) for t in args.thresholds]
        rows.append((f"{f1_thr:.2f} (F1-opt)", metrics_at(labels, probs, f1_thr)))

        print_table(display, rows, auc, len(labels), int(labels.sum()))

        ref = rows[0][1]
        for label, m in rows:
            deltas = {f"delta_{k}": m[k] - ref[k] for k in COUNT_KEYS + ["errors"] + METRIC_KEYS}
            csv_rows.append({"model": model, "threshold_label": label, **m, "auc": auc, **deltas})

    print("\nHow to read it: raising the threshold makes the model stricter, so FP should drop and FN should rise.")
    print("FP+FN shows whether the total number of mistakes actually goes down or just moves between the two types.")

    if args.csv:
        args.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nSaved: {args.csv_path}")


if __name__ == "__main__":
    main()
