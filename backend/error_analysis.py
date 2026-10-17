"""Error analysis of the test-set false positives (FP) and false negatives (FN).

Run from the backend folder (no GPU, no retraining, no checkpoints needed):

    python error_analysis.py                      # at the default threshold 0.5
    python error_analysis.py --threshold 0.65
    python error_analysis.py --csv                # also saves every misclassified slice to a CSV

It reads two things that already exist:
    outputs/metrics/{baseline,attention}_test_predictions.json   (per-slice probabilities)
    data/processed/test.npz                                      (test masks, labels, subject ids)

It answers: WHICH slices are being missed (FN) or falsely flagged (FP), and what do they have in common?
    1. FN by lesion size           (are small lesions the ones being missed?)
    2. FN by position in lesion    (edge slices vs. interior slices)
    3. FP by distance to a lesion  (are false alarms right next to real lesions?)
    4. How confident the errors are
    5. Whether a few subjects account for most errors
    6. Whether both models make the same mistakes
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent
METRICS_DIR = BACKEND_ROOT / "outputs" / "metrics"
TEST_NPZ = BACKEND_ROOT / "data" / "processed" / "test.npz"
DEFAULT_CSV = BACKEND_ROOT / "outputs" / "test_results" / "error_analysis_slices.csv"

SMALL_LESION_MAX_PIXELS = 50  # same cutoff as the manuscript's Grad-CAM/Dice analysis
SIZE_BINS = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 10**9)]
MODELS = (("baseline", "Baseline 2D CNN"), ("attention", "Attention-Gated 2D CNN"))


def load_data():
    if not TEST_NPZ.exists():
        raise SystemExit(f"Missing {TEST_NPZ}\nRun training/evaluation first so the test cache exists.")
    z = np.load(TEST_NPZ, allow_pickle=True)
    labels = z["labels"].astype(int)
    subjects = np.array([str(s) for s in z["subject_ids"]])
    slice_idx = z["slice_indices"].astype(int)
    lesion_px = (z["masks"].reshape(len(labels), -1) > 0).sum(axis=1)

    probs = {}
    for model, _ in MODELS:
        path = METRICS_DIR / f"{model}_test_predictions.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}\nRun:  python -m stroke_classifier.evaluation.evaluate --model both")
        preds = json.load(open(path))["predictions"]
        same_order = (
            [p["case_id"] for p in preds] == subjects.tolist()
            and [p["slice_index"] for p in preds] == slice_idx.tolist()
        )
        if not same_order:
            raise SystemExit(f"{path.name} does not line up with test.npz -- re-run evaluate.py so both come from the same run.")
        probs[model] = np.array([p["probability"] for p in preds], dtype=float)
    return labels, subjects, slice_idx, lesion_px, probs


def geometry(labels, subjects, slice_idx):
    """For each slice: distance (in slices) to the nearest lesion slice of the same subject,
    and whether a lesion slice sits at the edge of its lesion (a neighbouring slice has no lesion)."""
    dist = np.full(len(labels), -1)
    edge = np.zeros(len(labels), dtype=bool)
    for s in sorted(set(subjects)):
        idx = np.where(subjects == s)[0]
        lesion_z = set(slice_idx[idx][labels[idx] == 1].tolist())
        lz = np.array(sorted(lesion_z))
        for i in idx:
            if labels[i] == 0:
                dist[i] = int(np.abs(lz - slice_idx[i]).min()) if len(lz) else 999
            else:
                z = slice_idx[i]
                edge[i] = ((z - 1) not in lesion_z) or ((z + 1) not in lesion_z)
    return dist, edge


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "   n/a"


def section(title):
    print("\n" + title)
    print("-" * len(title))


def analyse(name, display, labels, subjects, slice_idx, lesion_px, dist, edge, p, thr):
    pred = (p >= thr).astype(int)
    fp = (pred == 1) & (labels == 0)
    fn = (pred == 0) & (labels == 1)
    pos, neg = labels == 1, labels == 0

    print("\n" + "=" * 100)
    print(f"{display}   @ threshold {thr:.2f}   (FP = {fp.sum()}, FN = {fn.sum()}, total errors = {fp.sum() + fn.sum()})")
    print("=" * 100)

    section("1. FALSE NEGATIVES by lesion size (lesion pixels at 224x224)")
    for label, msk in (("small (<= %d px)" % SMALL_LESION_MAX_PIXELS, pos & (lesion_px <= SMALL_LESION_MAX_PIXELS)),
                       ("large (>  %d px)" % SMALL_LESION_MAX_PIXELS, pos & (lesion_px > SMALL_LESION_MAX_PIXELS))):
        print(f"  {label:<18} lesion slices={msk.sum():4d}   missed (FN)={fn[msk].sum():4d}   miss rate={pct(fn[msk].sum(), msk.sum())}")
    print("  finer bins:")
    for lo, hi in SIZE_BINS:
        msk = pos & (lesion_px > lo) & (lesion_px <= hi)
        hi_txt = "inf" if hi >= 10**9 else str(hi)
        print(f"    {lo:>4}-{hi_txt:<4} px   lesion slices={msk.sum():4d}   missed={fn[msk].sum():4d}   miss rate={pct(fn[msk].sum(), msk.sum())}")

    section("2. FALSE NEGATIVES by position inside the lesion")
    for label, msk in (("edge slice (first/last of lesion)", pos & edge), ("interior slice", pos & ~edge)):
        med = int(np.median(lesion_px[msk])) if msk.any() else 0
        print(f"  {label:<34} n={msk.sum():4d}   missed={fn[msk].sum():4d}   miss rate={pct(fn[msk].sum(), msk.sum())}   median lesion size={med}px")

    section("3. FALSE POSITIVES by distance to the nearest real lesion slice (same subject)")
    for label, lo, hi in (("adjacent (1-2 slices away)", 1, 2), ("near (3-5 slices away)", 3, 5), ("far (> 5 slices away)", 6, 998)):
        msk = neg & (dist >= lo) & (dist <= hi)
        print(f"  {label:<28} lesion-absent slices={msk.sum():4d}   false alarms (FP)={fp[msk].sum():4d}   FP rate={pct(fp[msk].sum(), msk.sum())}")
    near = fp & (dist >= 1) & (dist <= 5)
    print(f"  -> {near.sum()} of {fp.sum()} false positives ({pct(near.sum(), fp.sum()).strip()}) are within 5 slices of a real lesion.")

    section("4. HOW CONFIDENT ARE THE ERRORS? (model probability)")
    for label, msk, confident, cond in (("FP", fp, "prob >= 0.80", p >= 0.8), ("FN", fn, "prob <= 0.20", p <= 0.2)):
        if msk.any():
            q = np.percentile(p[msk], [25, 50, 75])
            print(f"  {label}: probability quartiles (25/50/75%) = {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}   "
                  f"confident errors ({confident}) = {(msk & cond).sum()} of {msk.sum()}")

    section("5. ARE THE ERRORS CONCENTRATED IN A FEW SUBJECTS?")
    for label, msk in (("FP", fp), ("FN", fn)):
        c = collections.Counter(subjects[msk].tolist())
        top = c.most_common(5)
        share = sum(v for _, v in top) / max(msk.sum(), 1)
        print(f"  {label}: {len(c)} of {len(set(subjects))} subjects have at least one; top 5 account for {100 * share:.0f}% -> "
              + ", ".join(f"{k[-4:]}({v})" for k, v in top))


def compare_models(labels, probs, thr):
    pb, pa = probs["baseline"] >= thr, probs["attention"] >= thr
    pos, neg = labels == 1, labels == 0
    print("\n" + "=" * 100)
    print(f"DO THE TWO MODELS MAKE THE SAME MISTAKES?   @ threshold {thr:.2f}")
    print("=" * 100)
    print(f"  False negatives: baseline only = {(~pb & pa & pos).sum()},  both = {(~pb & ~pa & pos).sum()},  attention only = {(pb & ~pa & pos).sum()}")
    print(f"  False positives: baseline only = {(pb & ~pa & neg).sum()},  both = {(pb & pa & neg).sum()},  attention only = {(~pb & pa & neg).sum()}")
    print("  (\"both\" = slices that are hard for either architecture; \"only\" = mistakes the other model avoids.)")


def main():
    ap = argparse.ArgumentParser(description="Error analysis on the saved test-set predictions.")
    ap.add_argument("--threshold", type=float, default=0.5, help="Decision threshold (default 0.5).")
    ap.add_argument("--csv", action="store_true", help="Also save every misclassified slice to a CSV.")
    ap.add_argument("--csv-path", type=Path, default=DEFAULT_CSV)
    args = ap.parse_args()

    labels, subjects, slice_idx, lesion_px, probs = load_data()
    dist, edge = geometry(labels, subjects, slice_idx)

    print(f"Test set: {len(labels)} slices from {len(set(subjects))} subjects "
          f"({int(labels.sum())} lesion-present, {int((labels == 0).sum())} lesion-absent).")
    print("Note: these are TEST-set results used only to describe the errors (not to tune anything).")

    rows = []
    for model, display in MODELS:
        p = probs[model]
        analyse(model, display, labels, subjects, slice_idx, lesion_px, dist, edge, p, args.threshold)
        pred = (p >= args.threshold).astype(int)
        for i in np.where(pred != labels)[0]:
            rows.append({
                "model": model, "error_type": "FP" if labels[i] == 0 else "FN",
                "subject": subjects[i], "slice_index": int(slice_idx[i]), "probability": round(float(p[i]), 4),
                "lesion_pixels": int(lesion_px[i]),
                "slices_from_nearest_lesion": int(dist[i]) if labels[i] == 0 else 0,
                "lesion_edge_slice": bool(edge[i]) if labels[i] == 1 else "",
            })

    compare_models(labels, probs, args.threshold)

    if args.csv:
        args.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} misclassified slices to: {args.csv_path}")


if __name__ == "__main__":
    main()
