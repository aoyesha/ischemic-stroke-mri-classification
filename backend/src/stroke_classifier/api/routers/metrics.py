from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from stroke_classifier.api.schemas import ModelName, PaginatedPredictions, TrainingHistoryPoint
from stroke_classifier.api.state import AppState, get_state

router = APIRouter(prefix="/api", tags=["metrics"])


@router.get("/metrics/{model}")
def get_metrics(model: ModelName, state: AppState = Depends(get_state)) -> dict:
    return state.test_metrics[model]


@router.get("/metrics/{model}/history", response_model=list[TrainingHistoryPoint])
def get_training_history(model: ModelName, state: AppState = Depends(get_state)) -> list[TrainingHistoryPoint]:
    return [TrainingHistoryPoint(**row) for row in state.training_history[model]]


@router.get("/interpretability")
def get_interpretability(state: AppState = Depends(get_state)) -> dict:
    return state.interpretability


@router.get("/predictions/{model}", response_model=PaginatedPredictions)
def get_predictions(
    model: ModelName,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
    state: AppState = Depends(get_state),
) -> PaginatedPredictions:
    cached = state.predictions[model]
    items = cached["predictions"]
    start = (page - 1) * page_size
    end = start + page_size

    return PaginatedPredictions(
        model=model,
        f1_optimized_threshold=cached["f1_optimized_threshold"],
        total=len(items),
        page=page,
        page_size=page_size,
        items=items[start:end],
    )
