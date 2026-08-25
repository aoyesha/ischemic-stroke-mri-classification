# Ischemic Stroke MRI Classification

Full-stack app for **"Binary Classification of Ischemic Stroke Lesions from
Diffusion-Weighted MRI Using Attention-Gated 2D CNN with Grad-CAM
Visualization"** (Amado, Cordova, Espiña, Maglalang — UST, 2026).

A FastAPI backend serves a trained attention-gated 2D CNN (and baseline CNN)
over DWI MRI slices from the ISLES-2022 dataset, exposing predictions,
Grad-CAM heatmaps, and evaluation metrics. A React + TypeScript frontend
consumes that API to visualize dataset subjects, model predictions, and
interpretability results.

## Repository layout

```
.
├── backend/    FastAPI service, model, training/eval code (see backend/README.md)
└── frontend/   React + Vite + TypeScript UI (see frontend/README.md)
```

## Prerequisites

| Tool       | Version    | Notes                                        |
|------------|------------|-----------------------------------------------|
| Python     | 3.13.x     | Backend is pinned to `==3.13.*`               |
| Node.js    | 20+        | For the Vite/React frontend                   |
| npm        | bundled with Node                             |

Install these from [python.org](https://www.python.org/downloads/) and
[nodejs.org](https://nodejs.org/) if you don't already have them.

You'll be running two processes at once — the backend API and the frontend
dev server — so open two terminal windows/tabs.

## 1. Backend setup

### macOS

```bash
cd backend
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

### Windows (PowerShell)

```powershell
cd backend
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

If PowerShell blocks the activation script with an execution-policy error:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Dataset

Not included in git (too large). Download the ISLES-2022 Multi-Modal MRI
Stroke Dataset and place it at `backend/data/raw/ISLES-2022/`. See
[`backend/README.md`](backend/README.md) for the expected folder layout —
only the DWI modality is used as model input.

### Run the API

Same command on both platforms, from `backend/` with the virtual environment
active:

```bash
python -m uvicorn stroke_classifier.api.main:app --reload --port 8000
```

Verify it's up:

```bash
# macOS
curl http://localhost:8000/api/health

# Windows (PowerShell)
Invoke-RestMethod http://localhost:8000/api/health
```

Full backend details (pinned dependency versions, GPU/CPU PyTorch install,
setup verification script) are in [`backend/README.md`](backend/README.md).

## 2. Frontend setup

Same commands on macOS and Windows — from the `frontend/` directory, in a
second terminal:

```bash
cd frontend
npm install
npm run dev
```

This starts the Vite dev server at `http://localhost:5173`. It proxies
`/api` requests to the backend on `http://localhost:8000`, so the backend
must already be running (step 1).

Open `http://localhost:5173` in your browser once both servers are up.

## Running tests

```bash
# Backend (from backend/, venv active)
pytest

# Frontend (from frontend/)
npm test
```

## Tech stack

- **Backend:** Python 3.13, FastAPI, PyTorch 2.11, torchvision, OpenCV,
  scikit-learn, nibabel
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, TanStack Query,
  Recharts
