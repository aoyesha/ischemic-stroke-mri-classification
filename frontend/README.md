# IschemicAI frontend

React and Vite interface for the ischemic stroke MRI classifier. Run the
[FastAPI backend](../backend/README.md) on port 8000 before starting the frontend:

```bash
npm install
npm run dev
```

Open `http://localhost:5173`. Vite forwards `/api` requests to the backend.
Run `npm run lint`, `npm test`, and `npm run build` before submitting changes.

## Uploading a case

On **Upload Case**, select the skull-stripped DWI NIfTI volume from an ISLES
2022 case (`..._dwi.nii` or `.nii.gz`). Optionally select the matching expert
lesion mask (`..._msk.nii` or `.nii.gz`) from the same case. Each file must be
50 MB or smaller. If the dataset unpacked a `.nii` directory, choose the NIfTI
file _inside_ that directory. The **Grad-CAM** case picker lists each subject's
train, validation, or test split. Only test-split cases are held-out evaluations;
results for train or validation cases are not independent test results.

The results page shows predictions for usable slices and Grad-CAM for the
selected slice. With a mask, it also shows ground truth, Dice, and a mask
outline. Without one, those measures are unavailable. The backend warns when
an uploaded volume looks unlike the skull-stripped DWI data used to train the
models. This is a research prototype, not a clinical diagnostic tool.

Uploads remain in backend memory only. They expire after 15 minutes of
inactivity and may be evicted earlier when the server reaches its upload
limit. **Delete upload** removes the current case immediately; **Upload another
case** deletes it before showing the form. The page also attempts cleanup on
navigation or tab close. If an upload expires, upload the case again.
