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

---
---

# Upload Case Feature — Frontend Issues

The backend for this feature is already merged (`cf5f5b0`,
`backend/src/stroke_classifier/api/routers/upload.py`). These issues build the
frontend on top of it. They're numbered U1–U6 so they don't clash with
Issues 1–10 above.

**Assignees:** Ecka (U1–U3), Sean (U4–U6)

| Issue | Owner | Depends on | Can start |
|---|---|---|---|
| U1 — API client + hooks | Ecka | none | immediately (**blocks U3–U5**) |
| U2 — Upload page + file picker | Ecka | U1 (final wiring only) | immediately, against a stub |
| U3 — Case results: notice, warnings, slice list | Ecka | U1, U2 | after U1 + U2 |
| U4 — Slice viewer (Grad-CAM + prediction) | Sean | U1 (U3 to place it on the page) | after U1, as a standalone component |
| U5 — Upload lifecycle: delete, expiry, re-upload | Sean | U1, U3 | after U3 |
| U6 — End-to-end check + README | Sean | U1–U5 | last |

```
U1 ──┬──> U3 ──> U5 ──┐
     │     ^          │
U2 ──┴─────┘          ├──> U6
     │                │
U1 ──────> U4 ────────┘   (U4 is mounted inside U3's page)
```

The critical path is **U1 → U3 → U5**. U1 should be merged first so Sean can start U4 while Ecka builds U2 and U3; U5 starts once U3 merges.

### Backend contract (for reference)

| Endpoint | Request | Response |
|---|---|---|
| `POST /api/upload/case` | `multipart/form-data`, fields `dwi` (required) and `mask` (optional), `.nii`/`.nii.gz`, ≤ 50 MB each | `UploadCaseResponse`: `upload_id`, `has_mask`, `n_total_slices`, `n_usable_slices`, `expires_in_seconds`, `default_threshold`, `f1_optimized_thresholds`, `notice`, `warnings[]`, `slices[]` (each with `slice_index`, `baseline_probability`, `attention_probability`, and `label` / `lesion_pixel_count`, which are `null` without a mask) |
| `GET /api/upload/{upload_id}/predict` | query `slice_index`, `model` | `UploadPredictResponse` (same as `PredictResponse` but `upload_id` instead of `subject_id`, `ground_truth` can be `null`) |
| `GET /api/upload/{upload_id}/gradcam` | query `slice_index`, `model` | `UploadGradCamResponse` (same as `GradCamResponse` but `ground_truth`, `dice_score`, `heatmap_mask_outline_png` are `null` without a mask) |
| `DELETE /api/upload/{upload_id}` | — | `{ "deleted": true }` |

Error statuses: `400` (no/empty/corrupt file), `413` (too large), `415`
(wrong extension), `422` (not a usable DWI, non-binary mask, shape mismatch,
no brain slices), `404` (upload expired or slice not usable). All errors are
FastAPI's `{"detail": "..."}` JSON, and the `detail` text is already written
for end users.

---

## Issue U1 — Add the upload API client functions and hooks

**Assignee:** Ecka
**Labels:** `frontend`, `foundation`, `blocking`, `upload`
**Depends on:** none — start immediately

### Description
In `frontend/src/lib/api.ts`, add types and fetch functions for the four
upload endpoints, and wrap them in TanStack Query hooks in
`frontend/src/hooks/` (exported from `hooks/index.ts`). Same rule as Issue 2:
no `fetch` outside `api.ts`.

### Requirements
- Types: `UploadSliceSummary`, `UploadCaseResponse`, `UploadPredictResponse`,
  `UploadGradCamResponse`, matching `backend/src/stroke_classifier/api/schemas.py`
  exactly, including the `| null` fields
- `uploadCase(dwi: File, mask?: File)` — sends a `FormData` with fields
  `dwi` and `mask`. **Don't set a `Content-Type` header** — the browser has to
  set it so the multipart boundary is included
- `fetchUploadPredict({ upload_id, slice_index, model })`,
  `fetchUploadGradCam({ upload_id, slice_index, model })`,
  `deleteUpload(uploadId)`
- Hooks:
  - `useUploadCase()` — a `useMutation` (it's a POST with side effects, not a query)
  - `useUploadGradCam(uploadId, sliceIndex, model)` — `useQuery`, same
    `enabled` pattern as `useGradCam`
  - `useUploadPredict(uploadId, sliceIndex, model)` — `useQuery`, provided for
    completeness. The page may not need it, because the case response already
    has both models' probabilities for every slice (see U3)
  - `useDeleteUpload()` — `useMutation` that also removes the upload's
    cached queries (`queryClient.removeQueries`)
- **Error messages:** `request()` currently puts the raw response body into
  `ApiError.message`, so a failed upload would show
  `{"detail":"The mask must be..."}`. Parse the JSON and use `detail` when
  it's a string. Fall back to the raw text otherwise. This also improves
  errors on the existing pages.
- Don't retry upload queries on `404`/`413`/`415`/`422`, since retrying won't help
  (`retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 3`)

### Acceptance criteria
- Tests in `lib/api.test.ts` cover: `uploadCase` sends `FormData` with the
  right field names and no `Content-Type` header; the mask field is left out
  when no mask is given; an error response's `detail` ends up in
  `ApiError.message`
- Types compile against the real response from `POST /api/upload/case`
  (try one ISLES case through `/docs` and compare)

---

## Issue U2 — Build the Upload Case page and file picker

**Assignee:** Ecka
**Labels:** `frontend`, `page`, `upload`
**Depends on:** U1 for the final wiring only. Build the form first against a
stubbed submit handler, then switch it to `useUploadCase()` once U1 merges.

### Description
New route `/upload` (add it in `App.tsx`, plus a nav entry "Upload Case" in
`components/layout/AppLayout.tsx`, between "Grad-CAM" and
"Model Performance"). Create `pages/UploadCase.tsx` with the upload form.

### Requirements
- Two file inputs: **DWI volume (required)** and **Expert lesion mask
  (optional)**, both with `accept=".nii,.nii.gz"`. Drag-and-drop is a nice
  extra but not required.
- Short helper text under each field showing the expected ISLES file
  (`sub-strokecaseXXXX_ses-0001_dwi.nii.gz` and `..._msk.nii.gz`)
- Client-side checks before sending (the backend checks these too; doing it here
  just fails faster): file extension is `.nii`/`.nii.gz`, each file is
  ≤ 50 MB, DWI and mask aren't the same file
- Show only the chosen file's size. **Don't keep the file name in app state
  after upload or put it in any download** (the backend deliberately doesn't keep it).
- Submit button with a clear in-progress state ("Analyzing case…"). The
  backend runs both models on every usable slice before responding, so this
  can take several seconds on CPU. Disable the inputs while it runs.
- Show the backend's error `detail` text in a `role="alert"` block when the
  upload is rejected (e.g. swapped DWI/mask, non-binary mask, shape mismatch)
- On success, hand the `UploadCaseResponse` to the results view (U3). Until
  U3 lands, a placeholder showing `n_usable_slices` is fine.

### Acceptance criteria
- Submitting without a DWI is impossible (button disabled)
- A wrong extension or > 50 MB file shows an inline error without a request
  being sent
- Component test (`pages/UploadCase.test.tsx`): renders the form, rejects a
  `.png`, shows a backend error message from a mocked failed mutation

---

## Issue U3 — Show the uploaded case's results: notice, warnings, slice list

**Assignee:** Ecka
**Labels:** `frontend`, `page`, `upload`
**Depends on:** U1, U2

### Description
After a successful upload, show the case summary on the `/upload` page and
let the user pick a slice. This view owns the selected `slice_index` and
model, and passes them to the slice viewer (U4).

### Requirements
- **Notice:** always show the response's `notice` text prominently (research
  prototype, ISLES-only, not validated outside ISLES 2022). Use the string
  from the API, don't hardcode it.
- **Warnings:** if `warnings` is non-empty, show each one in a warning-styled
  callout (not skull-stripped, non-square, few usable slices, empty mask).
  The upload is accepted, but the user needs to see these.
- Summary tiles (`StatTile`): usable slices / total slices, mask provided
  (yes/no), and when a mask was uploaded, the count of lesion-positive slices
- Model switch using `usePreferredModel()` (same as the Grad-CAM page)
- Threshold: Default / F1-Optimized toggle (reuse `ThresholdSlider` or the
  same toggle pattern), using `default_threshold` and
  `f1_optimized_thresholds[model]` from the response. Predicted labels are
  computed client-side from the per-slice probabilities, with no extra requests.
- Slice list (`Table`): slice index, probability for the selected model (with
  a bar), predicted label at the active threshold, and **only when
  `has_mask`**: ground truth, lesion pixel count, correct/incorrect `Badge`.
  When there's no mask, hide those columns, and don't show `0`/"Absent".
- Clicking a row selects that slice. Also add a "Highest probability" button that
  jumps to the slice with the highest probability for the current model.
  Default selection: that slice.

### Acceptance criteria
- With no mask uploaded, nothing on the page shows ground truth, Dice, or
  correct/incorrect
- Switching model or threshold updates the table instantly without a network
  request
- Component test covers both the mask and no-mask responses

---

## Issue U4 — Build the uploaded-slice viewer (Grad-CAM + prediction)

**Assignee:** Sean
**Labels:** `frontend`, `component`, `upload`, `live-inference`
**Depends on:** U1. Build it as a standalone component with the props below,
then mount it inside U3's view once U3 merges.

### Description
`components/UploadSliceViewer.tsx` with props
`{ uploadId: string; sliceIndex: number; model: ModelName; hasMask: boolean; threshold: number }`.
It calls `useUploadGradCam` and shows the result the same way the existing
Grad-CAM page does.

### Requirements
- Reuse, don't copy: move `ImagePanel`, `StatCard` and
  `downloadRenderedResult` out of `pages/GradCam.tsx` into shared components
  / a `lib/` helper, and use them from both places. The existing Grad-CAM page
  must look and behave the same afterwards (`GradCam.test.tsx` must still pass).
- Panels: original DWI slice, Grad-CAM overlay, and **only when `hasMask`**:
  the overlay with the expert mask outline. Without a mask, show two panels.
  Don't show an empty third slot.
- Stat cards: probability and predicted label at `threshold`; **only when
  `hasMask`**: ground truth and Dice (`dice_score`, with
  `binarization_top_percent` as detail). Same neutral Dice presentation as
  Issue 8, with no "good/bad" labels.
- Analysis parameters footer: target layer (`target_layer` from the
  response), colormap Jet, model name
- Loading skeleton while the heatmap loads. If the request fails with a 404,
  call an `onExpired()` prop (U5 handles it) instead of showing a generic
  error.
- Download button: filename like `uploaded-case_slice-42_attention.png`.
  Never include the original file name.

### Acceptance criteria
- Changing `sliceIndex` or `model` fetches a new heatmap. Going back to a
  previously viewed slice is served from the cache.
- Component test: renders 3 panels + Dice with a mask response, 2 panels and
  no Dice with a no-mask response

---

## Issue U5 — Handle the upload lifecycle: delete, expiry, upload another

**Assignee:** Sean
**Labels:** `frontend`, `upload`, `privacy`
**Depends on:** U1, U3 (and U4's `onExpired` prop for the viewer side)

### Description
Uploads live in backend memory for `expires_in_seconds` (15 min) after
the last request, and at most 8 are kept. The UI must handle that cleanly
and let the user remove their data.

### Requirements
- **"Delete upload"** button: calls `useDeleteUpload()`, then returns the page to
  the empty upload form with a short "Upload deleted." confirmation
- **"Upload another case"**: deletes the current upload first (don't leave
  it in server memory), then shows the form again
- **Expiry:** any `404` from the upload endpoints (viewer or otherwise)
  resets the page to the form with the message "This upload expired. Please
  upload the case again." Use the backend's `detail` text where it fits.
- Show "Kept in memory for up to 15 minutes of inactivity" next to the
  delete button, computed from `expires_in_seconds` (not hardcoded)
- Best-effort cleanup when leaving: on route unmount and on `pagehide`, send
  `fetch(url, { method: 'DELETE', keepalive: true })` (via an `api.ts`
  helper). Don't fail or warn if it doesn't go through; the TTL covers it.
- The upload state (response + selection) lives in React state only, never
  in `localStorage`/`sessionStorage` or the URL

### Acceptance criteria
- After "Delete upload", calling `GET /api/upload/{id}/gradcam` with the old
  id returns 404 (check in DevTools / curl)
- Tests: delete resets to the form; a mocked 404 from the viewer resets to
  the form with the expiry message

---

## Issue U6 — End-to-end check and README section

**Assignee:** Sean
**Labels:** `frontend`, `docs`, `upload`
**Depends on:** U1–U5

### Description
Run the full flow against the real backend before the defense, and document it.

### Checklist
- [ ] Test-split ISLES case, DWI + mask: results, Grad-CAM, Dice all show
- [ ] Same case, DWI only: no ground truth / Dice / mask outline anywhere
- [ ] DWI and mask swapped: clear error from the backend shown
- [ ] Mask from a different case (shape mismatch): clear error shown
- [ ] Non-NIfTI file and a > 50 MB file: rejected client-side
- [ ] Non-skull-stripped or ADC volume: accepted, with warnings shown
- [ ] Delete, upload another, and leaving the page all clean up; an expired id resets the page
- [ ] `npm run lint`, `npm run test`, and `npm run build` pass
- [ ] Add a short "Uploading a case" section to `frontend/README.md`:
      which ISLES files to pick, that only test-split cases are held-out
      evaluations, and the privacy behaviour (memory only, 15-minute expiry,
      delete button)
