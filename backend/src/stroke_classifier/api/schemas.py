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


class BestSliceResponse(BaseModel):
    """The single best-representative slice for a case (subject), plus the
    rendered comparison figure -- backs the frontend's per-case "download
    best slice" button. See gradcam.best_slice for what "best" means and
    when the no-lesion fallback criterion applies.
    """

    subject_id: str
    slice_index: int
    selection_criterion: Literal["best_gradcam_overlap", "highest_probability_no_lesion"]
    ground_truth: int
    lesion_pixel_count: int
    dice_score: float | None
    binarization_top_percent: float
    baseline_probability: float
    attention_probability: float
    default_threshold: float
    f1_optimized_threshold: float
    predicted_label_default: int
    predicted_label_f1_optimized: int
    figure_png: str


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


# --- Upload of a user-supplied ISLES 2022 case (DWI volume + optional expert mask) ---


class UploadSliceSummary(BaseModel):
    slice_index: int
    lesion_pixel_count: int | None  # None when no mask was uploaded
    label: int | None  # None when no mask was uploaded
    baseline_probability: float
    attention_probability: float


class UploadCaseResponse(BaseModel):
    upload_id: str
    has_mask: bool
    n_total_slices: int
    n_usable_slices: int
    expires_in_seconds: int
    default_threshold: float
    f1_optimized_thresholds: dict[ModelName, float]
    notice: str
    warnings: list[str] = []
    slices: list[UploadSliceSummary]


class UploadPredictResponse(BaseModel):
    upload_id: str
    slice_index: int
    model: ModelName
    probability: float
    ground_truth: int | None
    default_threshold: float
    f1_optimized_threshold: float
    predicted_label_default: int
    predicted_label_f1_optimized: int


class UploadGradCamResponse(BaseModel):
    upload_id: str
    slice_index: int
    model: ModelName
    probability: float
    ground_truth: int | None
    dice_score: float | None
    binarization_top_percent: float
    target_layer: str
    original_image_png: str
    heatmap_overlay_png: str
    heatmap_mask_outline_png: str | None  # None when no mask was uploaded
