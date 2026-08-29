"""Generate Chapter IV Section D (Test Results) tables and graphs from the
already-computed test-set evaluation outputs.

This script performs no inference and loads no checkpoints -- it only reads
the JSON files already written by evaluate.py (baseline/attention test
metrics) and evaluate_interpretability.py (Grad-CAM/Dice results). Run those
two scripts first if outputs/metrics/ does not yet contain:
    baseline_test_metrics.json
    attention_test_metrics.json
    attention_gradcam_dice_test_final.json
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stroke_classifier.config import METRICS_DIR, OUTPUTS_DIR, ensure_directories

FIGURES_DIR = OUTPUTS_DIR / "test_results"


def load(name: str) -> dict:
    with open(METRICS_DIR / name) as f:
        return json.load(f)


def row(label, cells, w0=34, w=14):
    print(f"{label:<{w0}}" + "".join(f"{c:>{w}}" for c in cells))


def print_table_4_2(baseline: dict, attention: dict) -> None:
    print("Table 4.2  Test Results per Category of Input (Classification Accuracy)")
    print("-" * 90)
    row("Condition", ["Lesion-Present", "Lesion-Absent", "Overall"])
    print("-" * 90)
    for label, d in [
        ("Baseline (default thr.)", baseline["default_threshold_metrics"]),
        ("Baseline (F1-optimal thr.)", baseline["f1_optimized_threshold_metrics"]),
        ("Attention-Gated (default thr.)", attention["default_threshold_metrics"]),
        ("Attention-Gated (F1-optimal thr.)", attention["f1_optimized_threshold_metrics"]),
    ]:
        row(label, [f"{d['sensitivity']:.3f}", f"{d['specificity']:.3f}", f"{d['accuracy']:.3f}"])
    print()


def print_table_4_3(baseline: dict, attention: dict) -> None:
    print("Table 4.3  Classification Performance Metrics")
    print("-" * 110)
    row("Condition", ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1-score", "AUC"], w=12)
    print("-" * 110)
    for label, d in [
        ("Baseline (default thr.)", baseline["default_threshold_metrics"]),
        ("Baseline (F1-optimal thr.)", baseline["f1_optimized_threshold_metrics"]),
        ("Attention-Gated (default thr.)", attention["default_threshold_metrics"]),
        ("Attention-Gated (F1-optimal thr.)", attention["f1_optimized_threshold_metrics"]),
    ]:
        row(label, [f"{d[k]:.3f}" for k in ("accuracy", "precision", "sensitivity", "specificity", "f1_score", "roc_auc")], w=12)
    print()


def print_confusion_matrices(baseline: dict, attention: dict) -> None:
    print("Confusion Matrices (test set, n=%d slices)" % baseline["n_test_slices"])
    print("-" * 90)
    for model_label, d in [
        ("Baseline", baseline),
        ("Attention-Gated", attention),
    ]:
        for thr_label, m in [
            ("default threshold %.2f" % d["default_threshold_metrics"]["threshold"], d["default_threshold_metrics"]),
            ("F1-optimal threshold %.2f" % d["f1_optimized_threshold_metrics"]["threshold"], d["f1_optimized_threshold_metrics"]),
        ]:
            print(f"  {model_label} @ {thr_label}:")
            print(f"      Predicted lesion-absent   Predicted lesion-present")
            print(f"    Actual lesion-absent   TN={m['tn']:<6}          FP={m['fp']:<6}")
            print(f"    Actual lesion-present  FN={m['fn']:<6}          TP={m['tp']:<6}")
    print()


def print_table_4_4(dice: dict) -> None:
    print("Table 4.4  Grad-CAM / Dice Coefficient Results per Lesion-Size Category")
    print("  (Grad-CAM percentile threshold: top %s%% of pixels, size-balanced" % dice["selected_top_percent"])
    print("   search on validation split; applied fixed to the test split below)")
    print("-" * 90)
    row("Condition", [f"Small (<={dice['small_lesion_max_pixels']}px)", "Large lesion", "Overall"], w=22)
    print("-" * 90)
    tr = dice["test_results"]
    row(
        "Attention-Gated (Grad-CAM)",
        [
            f"{tr['small_lesion_slices']['mean']:.3f} (n={tr['small_lesion_slices']['n']})",
            f"{tr['large_lesion_slices']['mean']:.3f} (n={tr['large_lesion_slices']['n']})",
            f"{tr['overall']['mean']:.3f} (n={tr['overall']['n']})",
        ],
        w=22,
    )
    print()


def plot_roc_curves(baseline: dict, attention: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, d, color in [
        ("Baseline 2D CNN", baseline, "tab:orange"),
        ("Attention-Gated 2D CNN", attention, "tab:blue"),
    ]:
        pts = d["default_threshold_metrics"]["roc_curve"]
        fpr = [p["fpr"] for p in pts]
        tpr = [p["tpr"] for p in pts]
        auc = d["default_threshold_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 4.9  ROC Curves on the Held-Out Test Set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_4_9_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_metric_comparison(baseline: dict, attention: dict) -> None:
    metrics = ["accuracy", "precision", "sensitivity", "specificity", "f1_score", "roc_auc"]
    labels = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1-score", "AUC"]
    b_vals = [baseline["f1_optimized_threshold_metrics"][m] for m in metrics]
    a_vals = [attention["f1_optimized_threshold_metrics"][m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, b_vals, width, label="Baseline 2D CNN", color="tab:orange")
    ax.bar(x + width / 2, a_vals, width, label="Attention-Gated 2D CNN", color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Figure 4.10  Classification Performance at the F1-Optimal Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_4_10_metric_comparison.png", dpi=150)
    plt.close(fig)


def plot_dice_by_lesion_size(dice: dict) -> None:
    tr = dice["test_results"]
    labels = [f"Small\n(<={dice['small_lesion_max_pixels']}px, n={tr['small_lesion_slices']['n']})",
              f"Large\n(n={tr['large_lesion_slices']['n']})",
              f"Overall\n(n={tr['overall']['n']})"]
    means = [tr["small_lesion_slices"]["mean"], tr["large_lesion_slices"]["mean"], tr["overall"]["mean"]]
    stds = [tr["small_lesion_slices"]["std"], tr["large_lesion_slices"]["std"], tr["overall"]["std"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(labels, means, yerr=stds, capsize=6, color=["tab:red", "tab:green", "tab:blue"])
    ax.set_ylabel("Mean Dice Coefficient")
    ax.set_title("Figure 4.11  Grad-CAM/Dice Overlap by Lesion-Size Category")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_4_11_dice_by_lesion_size.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(baseline: dict, attention: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, label, d in [
        (axes[0], "Baseline 2D CNN", baseline),
        (axes[1], "Attention-Gated 2D CNN", attention),
    ]:
        m = d["f1_optimized_threshold_metrics"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Lesion-Absent", "Lesion-Present"])
        ax.set_yticklabels(["Lesion-Absent", "Lesion-Present"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{label}\n(F1-optimal threshold = {m['threshold']})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.suptitle("Figure 4.12  Confusion Matrices at the F1-Optimal Threshold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_4_12_confusion_matrices.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_directories()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    baseline = load("baseline_test_metrics.json")
    attention = load("attention_test_metrics.json")
    dice = load("attention_gradcam_dice_test_final.json")

    print("=" * 90)
    print_table_4_2(baseline, attention)
    print("=" * 90)
    print_table_4_3(baseline, attention)
    print("=" * 90)
    print_confusion_matrices(baseline, attention)
    print("=" * 90)
    print_table_4_4(dice)
    print("=" * 90)

    plot_roc_curves(baseline, attention)
    plot_metric_comparison(baseline, attention)
    plot_dice_by_lesion_size(dice)
    plot_confusion_matrices(baseline, attention)

    print(f"Saved Figures 4.9-4.12 to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
