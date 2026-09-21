# Frontend Implementation — GitHub Issues

Create these in order so the issue numbers land as intended (Ericka's foundation
issues first, since GitHub numbers issues by creation order, not by any field
you set). One issue = one deliverable = one PR.

---

## Issue 1 — Build the FastAPI backend service

**Assignee:** Ericka
**Labels:** `backend`, `foundation`, `blocking`
**Depends on:** none — start immediately

### Description
Build a FastAPI application that serves the already-trained models and
precomputed artifacts to the frontend. Import directly from the existing
`stroke_classifier` package (`backend/src/stroke_classifier/`) — don't
duplicate preprocessing, model, or metrics logic. Load both checkpoints
(`outputs/checkpoints/baseline_best.pt`, `outputs/checkpoints/attention_best.pt`)
once at app startup as module-level singletons, not per-request.

### Endpoints required
- `GET /api/subjects` — list all ISLES subjects (`sub-strokecaseXXXX`) with
  their split assignment (train/val/test, from `make_patient_level_split()`)
  and lesion-presence flag (`subject_has_lesion()`)
- `GET /api/subjects/{id}/slices` — usable slice indices for a subject (via
  `preprocess_case()`), with label and lesion pixel count per slice
- `POST /api/predict` — body `{subject_id, slice_index, model}` (`model` is
  `"baseline"` or `"attention"`) → probability, and predicted label at both
  the default (0.5) and F1-optimized threshold
- `GET /api/gradcam` — same params as predict → Grad-CAM heatmap image
  (base64 PNG is fine) + Dice score against the expert mask
- `GET /api/metrics/{model}` — serve `outputs/metrics/{model}_test_metrics.json`
  as-is
- `GET /api/metrics/{model}/history` — training loss curve, parsed from
  `outputs/metrics/{model}_training_history.csv`
- `GET /api/interpretability` — serve
  `outputs/metrics/attention_gradcam_dice_test_final.json` as-is
- `GET /api/predictions/{model}` — **new, not currently cached anywhere**:
  paginated per-slice test-set predictions (case ID, slice index, model
  probability, predicted label, ground truth). Extend `evaluate.py`'s
  `evaluate_model()` to also cache per-slice results (it currently only
  saves aggregate metrics) — add a small script or reuse `get_predictions()`
  output before it's reduced to summary stats.
- `GET /api/dataset/summary` — total case count (`CONFIG.dataset.n_cases`),
  80/10/10 split counts (from `SplitConfig` + `make_patient_level_split()`),
  available modalities

### Acceptance criteria
- `/docs` (Swagger UI) loads and every endpoint is documented
- Every endpoint returns real data when hit with `curl` — no mock/placeholder
  responses
- CORS configured to allow requests from the Vite dev server
  (`http://localhost:5173`)

---

## Issue 2 — Build the frontend API client and data-fetching hooks

**Assignee:** Ericka
**Labels:** `frontend`, `foundation`, `blocking`
**Depends on:** Issue 1 (needs the endpoint contract to be stable; can start
against a draft/documented contract before Issue 1's PR fully merges)

### Description
In `frontend/src/lib/api.ts`, write typed fetch functions matching every
endpoint from Issue 1. In `frontend/src/hooks/`, wrap each in a TanStack
Query hook (`useSubjects`, `useSubjectSlices`, `usePredict`, `useGradCam`,
`useMetrics`, `useTrainingHistory`, `useInterpretability`, `usePredictions`,
`useDatasetSummary`). This is the only place `fetch` should appear in the
codebase — every page consumes these hooks, never raw HTTP calls.

### Acceptance criteria
- One typed hook per Issue 1 endpoint, with request/response types matching
  the API's actual JSON shape
- Loading and error states are handled once, centrally (not re-implemented
  per page)
- API base URL is configurable via a Vite env var (`VITE_API_BASE_URL`), not
  hardcoded, so it works both in local dev and however you end up deploying
  for the defense

---

## Issue 3 — Build the shared UI component library

**Assignee:** Jaz
**Labels:** `frontend`, `foundation`
**Depends on:** none — start immediately in parallel with Issues 1 and 2,
using placeholder/mock data (this doesn't need a real API)

### Description
In `frontend/src/components/ui/`, build the reusable primitives every page
will be composed from, styled against the Tailwind tokens already set up in
`frontend/src/index.css` (ported from `DESIGN.md`). Every other page-building
issue depends on these existing.

Components needed, with the DESIGN.md rule each must follow:
- **`Card`** — white surface, 1px `--color-stroke` border, `rounded` (8px,
  DESIGN.md's "Standard Elements"), soft shadow per "Elevation & Depth"
- **`StatTile`** — big number (`display-lg` scale) + secondary label below,
  per "Data Cards & Metrics"
- **`Table`** — sticky header with `--color-table-header` tint, row hover
  state (`--color-row-hover`), tight cell padding (8px vertical / 12px
  horizontal), per "Analysis Tables"
- **`Badge`** — for present/absent and correct/incorrect states
- **`ThresholdSlider`** — a labeled slider with a Default/F1-Optimized toggle
  pair (used by Predictions Details)
- **`ImageViewer`** — dark-background container for MRI slices and heatmaps
  (must preserve image contrast per "Image Viewers (MRI/CT)"), with slots for
  a floating toolbar

### Acceptance criteria
- Every component is rendered at least once on a throwaway route (e.g.
  `/ui-preview`, deleted before merge or left as a dev-only route) so it can
  be visually checked against DESIGN.md
- Colors, radii, and spacing come from the Tailwind theme tokens, not
  hardcoded hex values or arbitrary pixel values

---

## Issue 4 — Build the Model Performance page

**Assignee:** Jaz
**Labels:** `frontend`, `page`
**Depends on:** Issues 1, 2, 3

### Description
Route: `/model-performance`. Baseline-vs-attention model comparison — this
is the page that answers the thesis's RQ1 (does the Attention Gate improve
performance). Reference layout: `stitch_stroke_lens_research_dashboard (4)/screen.png`.

Data comes entirely from `GET /api/metrics/baseline` and
`GET /api/metrics/attention` (backed by the real, already-computed
`outputs/metrics/{model}_test_metrics.json`) — no live inference needed on
this page.

### Requirements
- Metrics comparison table: accuracy, precision, sensitivity, specificity,
  F1-score, ROC-AUC, with a delta column (attention − baseline)
- ROC curve (Recharts) — plot both models if the API exposes ROC points, or
  at minimum the attention model's curve
- Confusion matrix for the attention model (tn/fp/fn/tp are already in the
  metrics JSON)
- AUC "Primary Endpoint" callout card
- **Fix the reference mockup's copy**: it says "discriminate between
  ischemic and hemorrhagic stroke patterns" — wrong, this is binary
  lesion-present vs. lesion-absent classification on ischemic-only DWI. Don't
  carry that sentence over.

### Acceptance criteria
- All numbers on the page are real (attention model: ~83.0% accuracy / 0.909
  AUC at default threshold — verify against the live API response, not these
  written-down numbers, in case metrics get regenerated)
- Page has a loading state while `/api/metrics/*` resolves and an error state
  if it fails

---

## Issue 5 — Build the Predictions Details page

**Assignee:** Jaz
**Labels:** `frontend`, `page`
**Depends on:** Issues 1, 2, 3

### Description
Route: `/predictions`. Answers RQ4 (effect of threshold selection). Reference
layout: `stitch_stroke_lens_research_dashboard (2)/screen.png`.

### Requirements
- Decision Threshold panel: slider + Default (0.50) / F1-Optimized toggle.
  The F1-optimized value comes from `CONFIG.threshold` logic already reflected
  in `/api/metrics/{model}` (`f1_optimized_threshold_metrics.threshold`)
- Probability-density chart split by ground truth (Absent vs. Present),
  computed client-side from `GET /api/predictions/{model}` — bucket
  probabilities into a histogram/KDE-like shape with Recharts
- Paginated, filterable slice table (case ID, slice, model probability with
  a bar, predicted label, ground truth, correct/incorrect status) backed by
  `GET /api/predictions/{model}`

### Acceptance criteria
- Switching the threshold toggle updates which rows show as
  correct/incorrect without an extra API call (recompute client-side from the
  already-fetched probabilities)
- Table pagination works against the real number of test slices (1,464 for
  the current test split — confirm against the live API, this number will
  drift if the dataset or split changes)

---

## Issue 6 — Build the Dataset page

**Assignee:** Jaz
**Labels:** `frontend`, `page`
**Depends on:** Issues 1, 2, 3

### Description
Route: `/dataset`. Reference layout:
`stitch_stroke_lens_research_dashboard (5)/screen.png`.

### Requirements
- Overview cards: total cases, primary modality (DWI), available
  modalities/annotations — from `GET /api/dataset/summary`
- Split distribution bar (80/10/10) with real subject counts (200/25/25 for
  250 total subjects)
- "Data Integrity Note" callout describing the patient-level split
  (accurate to `splits.py` — keep this copy, it's already correct)
- Sample modality preview thumbnails (DWI / ADC / ground truth mask) — can
  be static images generated once from a sample subject, doesn't need to be
  live
- Caption noting ADC and FLAIR are present in the dataset but **not** used
  as model input — DWI only (per `DatasetConfig` and the manuscript)

---

## Issue 7 — Build the MRI Analysis / Case Explorer page

**Assignee:** Sean
**Labels:** `frontend`, `page`, `live-inference`
**Depends on:** Issues 1, 2, 3

### Description
Route: `/mri-analysis`. This is the live-demo centerpiece — pick a subject
and slice, see the model's real-time prediction. Reference layout:
`stitch_stroke_lens_research_dashboard/screen.png`.

### Requirements
- Case selector: searchable dropdown of real subject IDs from
  `GET /api/subjects` (not a free-text "Patient ID" field, and not an
  arbitrary file-upload flow — we're demoing against the ISLES-2022 test set)
- **Remove the "Modality" dropdown from the mockup** — this project only
  ever uses DWI. Either drop the field entirely or show it as a disabled
  label reading "DWI (fixed)"
- Slice viewer: image display with zoom/pan controls and a slice
  slider/selector, driven by `GET /api/subjects/{id}/slices`
- Prediction result panel: probability bar with the active threshold marked,
  "Lesion Present"/"Lesion Absent" label, driven by `POST /api/predict`
- Model metadata card: use **real** checkpoint metadata (epoch, val_loss —
  both already saved in the checkpoint dict) instead of the mockup's
  fabricated "Model V: v2.4.1-clinical" / "Confidence Score: High"

### Acceptance criteria
- Changing the slice slider triggers a new prediction and updates the panel
- Loading state shown while inference is in flight (don't leave the UI
  looking frozen during the `/api/predict` round-trip)

---

## Issue 8 — Build the Grad-CAM Visualization page

**Assignee:** Sean
**Labels:** `frontend`, `page`, `live-inference`
**Depends on:** Issues 1, 2, 3

### Description
Route: `/gradcam`. Reference layout:
`stitch_stroke_lens_research_dashboard (3)/screen.png`.

### Requirements
- Three-panel image comparison: original DWI slice, Grad-CAM heatmap
  overlay, heatmap + expert mask outline — all from `GET /api/gradcam`
- Stat cards: prediction probability, ground truth, Dice coefficient
- Analysis Parameters footer — **use real values, not the mockup's
  placeholders**:
  - Model Architecture: "Attention-Gated 2D CNN" (not "ResNet-50 3D")
  - Target Layer: `conv_blocks[-1].attention_gate` — post-attention-gate
    features (not "layer4.conv3"; see `gradcam.py`'s module docstring for
    why this hook point was chosen over the raw final conv layer)
  - Colormap: Jet, which is accurate — keep it
  - **Don't show a binarization threshold slider.** Display the continuous
    (unbinarized) heatmap, matching how `inspect_case.py` already works.
    Binarization is only used internally to compute the aggregate Dice
    metric, not for the visual overlay.

### Heads up on the numbers
The real, already-computed test-set Grad-CAM Dice score is modest — roughly
0.16–0.19 overall (0.05 for small lesions, ~0.22 for large ones; see
`outputs/metrics/attention_gradcam_dice_test_final.json`). This is a normal,
expected result for Grad-CAM-vs-fine-lesion-mask overlap, not a bug — but
don't reuse the mockup's fabricated "0.82 / High Agreement" styling that
implies a much stronger result than what the model actually achieves. Pick a
neutral presentation that doesn't editorialize about whether the number is
"good" or "bad."

---

## Issue 9 — Build the Settings page

**Assignee:** Sean
**Labels:** `frontend`, `page`
**Depends on:** Issues 2, 3 (does not need Issue 1's inference endpoints)

### Description
Route: `/settings`. Deliberately trimmed down from the mockup — this is a
thesis defense tool, not a deployed clinical product, and most of the
mockup's Settings page describes infrastructure that doesn't exist in this
project. Reference layout:
`stitch_stroke_lens_research_dashboard (6)/screen.png`, **but cut**:
DICOM node configuration, REST API key management, GPU utilization
monitoring, and the "Attention-Gated U-Net" model name (wrong architecture —
this is a CNN classifier, not a U-Net; no decoder/skip connections).

### Requirements
- Model toggle: baseline vs. attention (the only two real models — use a
  switch, not a freeform dropdown, since a dropdown implies more options
  exist than actually do)
- Theme switch (light/dark), if you want it — optional, low priority
- A static "Device: cuda / cpu" readout — can be hardcoded client-side or
  sourced from a trivial addition to `GET /api/dataset/summary` if you want
  it to reflect the actual backend's `CONFIG.DEVICE`

### Acceptance criteria
- Page contains no references to DICOM, PACS, API keys, or GPU hardware that
  isn't the one actually being used to run inference

---

## Issue 10 — Build the Dashboard page

**Assignee:** Ericka
**Labels:** `frontend`, `page`, `rollup`
**Depends on:** Issues 1, 2, 4, 5, 6 (pulls real numbers already exposed by
the pages built in those issues — build this last so nothing here is
guessed)

### Description
Route: `/` (index). Reference layout:
`stitch_stroke_lens_research_dashboard (1)/screen.png`.

### Requirements
- Stat cards: total cases, total slices, lesion-positive/negative counts,
  accuracy, AUC — all from `GET /api/dataset/summary` and
  `GET /api/metrics/attention` (use real numbers, not the mockup's fabricated
  94.2%/0.978)
- "Inference Pipeline Architecture" strip: ISLES 2022 → 3D-to-2D →
  Preprocess → AG-2D CNN → Prediction → Grad-CAM — this one's a genuine
  asset from the mockup, keep it close to as-is (it's basically Figure 3.2
  from the manuscript)
- Replace the mockup's "Recent Analysis Batch" table (implies a persistent
  analysis log/database we don't have) with either a static sample of real
  test-set predictions from `GET /api/predictions/attention`, or a
  client-side (localStorage) "recently viewed cases" list built from what the
  user actually clicks through on the MRI Analysis page

### Acceptance criteria
- Every number on this page traces back to a real API response — nothing
  hardcoded or estimated
