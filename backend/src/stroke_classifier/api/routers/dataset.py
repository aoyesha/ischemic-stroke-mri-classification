from __future__ import annotations

from fastapi import APIRouter, Depends

from stroke_classifier.api.schemas import CheckpointMeta, DatasetSummary
from stroke_classifier.api.state import AppState, get_state
from stroke_classifier.config import CONFIG, DEVICE

router = APIRouter(prefix="/api", tags=["dataset"])


@router.get("/dataset/summary", response_model=DatasetSummary)
def get_dataset_summary(state: AppState = Depends(get_state)) -> DatasetSummary:
    dataset_cfg = CONFIG.dataset
    return DatasetSummary(
        name=dataset_cfg.name,
        n_cases=dataset_cfg.n_cases,
        n_train=len(state.split.train_subjects),
        n_val=len(state.split.val_subjects),
        n_test=len(state.split.test_subjects),
        input_modality=dataset_cfg.input_modality,
        available_modalities=list(dataset_cfg.available_modalities),
        device=str(DEVICE),
        checkpoints={name: CheckpointMeta(**meta) for name, meta in state.checkpoint_metadata.items()},
    )    