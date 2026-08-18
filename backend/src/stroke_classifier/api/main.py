"""FastAPI service exposing the trained stroke classifier and precomputed
thesis artifacts to the frontend.

Run with: uvicorn stroke_classifier.api.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from stroke_classifier.api import state as state_module
from stroke_classifier.api.routers import dataset, inference, metrics, subjects

# The Vite dev server's default origin (see frontend/vite.config.ts). Add the
# deployed frontend's origin here too once the defense-day host is known.
ALLOWED_ORIGINS = ["http://localhost:5173"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    state_module.app_state = state_module.AppState()
    yield
    state_module.app_state = None


app = FastAPI(
    title="Stroke Classifier API",
    description=(
        "Serves the trained baseline and attention-gated 2D CNN checkpoints, "
        "live Grad-CAM heatmaps, and precomputed thesis evaluation artifacts."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(subjects.router)
app.include_router(inference.router)
app.include_router(metrics.router)
app.include_router(dataset.router)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
