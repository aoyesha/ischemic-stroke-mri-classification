"""
Central configuration for the ischemic stroke lesion classification system.

Where the manuscript is explicit about a number, that number is used verbatim
and the source subsection is cited in a comment. Nothing here should be
changed without a corresponding change (and citation) in the manuscript.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch


BACKEND_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = BACKEND_ROOT / "data"
RAW_DATA_DIR = DATA_ROOT / "raw" / "ISLES-2022"
PROCESSED_DATA_DIR = DATA_ROOT / "processed"
OUTPUTS_DIR = BACKEND_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
METRICS_DIR = OUTPUTS_DIR / "metrics"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"



RANDOM_SEED = 42



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class DatasetConfig:
    """ISLES 2022 dataset description (manuscript p.21, p.53)."""

    name: str = "ISLES 2022 Multi-Modal MRI Stroke Dataset"
    n_cases: int = 250
    n_stroke_centers: int = 3
    input_modality: str = "dwi"
    available_modalities: tuple = ("dwi", "adc", "flair")

    dwi_suffix: str = "dwi"
    adc_suffix: str = "adc"
    flair_suffix: str = "FLAIR"
    mask_suffix: str = "msk"
    session: str = "ses-0001"


@dataclass(frozen=True)
class PreprocessingConfig:
    """3D-to-2D conversion and normalization (manuscript p.54, p.69 Fig 3.2)."""

    slice_axis: int = 2
    image_size: tuple = (224, 224)
    intensity_range: tuple = (0.0, 1.0)

    min_nonzero_fraction: float = 0.01

    lesion_positive_voxel_threshold: int = 1


@dataclass(frozen=True)
class SplitConfig:
    """Patient-level stratified split (manuscript p.53, p.60-61)."""

    train_fraction: float = 0.80
    val_fraction: float = 0.10
    test_fraction: float = 0.10
    split_level: str = "patient"
    stratify_by: str = "lesion_presence"


@dataclass(frozen=True)
class AugmentationConfig:
    """Training-set-only augmentation (manuscript p.54-55, p.58).

    Applied only to the training split; validation/test slices are never
    augmented so evaluation metrics reflect unaugmented performance.
    """

    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_degrees: float = 15.0
    intensity_jitter_fraction: float = 0.10

    oversample_minority_class: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Architecture parameters (manuscript p.55-58, Figure 3.1)."""

    in_channels: int = 1
    conv_blocks: tuple = (32, 64, 128)
    kernel_size: int = 3
    pool_size: int = 2
    use_attention_gate: bool = True
    fc_hidden_dim: int = 128
    output_activation: str = "sigmoid"


@dataclass(frozen=True)
class TrainingConfig:
    """Training/optimization hyperparameters (manuscript p.58, p.61)."""

    framework: str = "pytorch"
    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 32
    max_epochs: int = 30
    early_stopping_metric: str = "val_loss"
    early_stopping_patience: int = 5
    loss_function: str = "binary_cross_entropy"
    use_class_weighting: bool = True


@dataclass(frozen=True)
class ThresholdConfig:
    """Decision threshold strategy (manuscript p.60-61, RQ4)."""

    default_threshold: float = 0.5
    use_f1_optimized_threshold: bool = True
    threshold_search_range: tuple = (0.05, 0.95)
    threshold_search_step: float = 0.01
    selected_on_split: str = "validation"


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation metrics (manuscript p.17-18, p.63-65)."""

    metrics: tuple = (
        "accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1_score",
        "roc_auc",
        "confusion_matrix",
    )
    interpretability_metric: str = "dice_coefficient"


@dataclass(frozen=True)
class GradCAMConfig:
    """Grad-CAM interpretability layer (manuscript p.14-15, p.58-59)."""

    target_layer: str = "final_conv"
    apply_relu: bool = True
    upsample_to_input_size: bool = True


@dataclass(frozen=True)
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    gradcam: GradCAMConfig = field(default_factory=GradCAMConfig)
    random_seed: int = RANDOM_SEED


CONFIG = Config()


def ensure_directories() -> None:
    """Create all working directories if they don't already exist."""

    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINT_DIR, METRICS_DIR, GRADCAM_DIR):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print(f"Device: {DEVICE}")
    print(f"Raw data dir: {RAW_DATA_DIR} (exists: {RAW_DATA_DIR.exists()})")
    print(f"Processed data dir: {PROCESSED_DATA_DIR}")