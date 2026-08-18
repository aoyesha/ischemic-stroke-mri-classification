"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

ModelName = Literal["baseline", "attention"]
SplitName = Literal["train", "val", "test"]


class SubjectSummary(BaseModel):
    subject_id: str
    split: SplitName
    has_lesion: bool


class SliceSummary(BaseModel):
    slice_index: int
    label: int
    lesion_pixel_count: int


class PredictRequest(BaseModel):
    subject_id: str
    slice_index: int
    model: ModelName


class PredictResponse(BaseModel):
    subject_id: str
    slice_index: int
    model: ModelName
    probability: float
    ground_truth: int
    default_threshold: float
    f1_optimized_threshold: float
    predicted_label_default: int
    predicted_label_f1_optimized: int


class GradCamResponse(BaseModel):
    subject_id: str
    slice_index: int
    model: ModelName
    probability: float
    ground_truth: int
    dice_score: float
    binarization_top_percent: float
    target_layer: str
    original_image_png: str
    heatmap_overlay_png: str
    heatmap_mask_outline_png: str


class TrainingHistoryPoint(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float


class PredictionRecord(BaseModel):
    case_id: str
    slice_index: int
    probability: float
    ground_truth: int
    predicted_label_default: int
    predicted_label_f1_optimized: int


class PaginatedPredictions(BaseModel):
    model: ModelName
    f1_optimized_threshold: float
    total: int
    page: int
    page_size: int
    items: list[PredictionRecord]


class CheckpointMeta(BaseModel):
    epoch: int
    val_loss: float


class DatasetSummary(BaseModel):
    name: str
    n_cases: int
    n_train: int
    n_val: int
    n_test: int
    input_modality: str
    available_modalities: list[str]
    device: str
    checkpoints: dict[ModelName, CheckpointMeta]
