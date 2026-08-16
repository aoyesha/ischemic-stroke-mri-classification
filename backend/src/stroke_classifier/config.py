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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = BACKEND_ROOT / "data"
RAW_DATA_DIR = DATA_ROOT / "raw" / "ISLES-2022"        # BIDS root (contains sub-*, derivatives/)
PROCESSED_DATA_DIR = DATA_ROOT / "processed"            # cached 2D slices + labels
OUTPUTS_DIR = BACKEND_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
METRICS_DIR = OUTPUTS_DIR / "metrics"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"


# ---------------------------------------------------------------------------
# Reproducibility (manuscript p.62: "fixed random seeds set across Python,
# NumPy, and PyTorch to minimize stochastic variation between experimental
# runs")
# ---------------------------------------------------------------------------

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Device (manuscript p.61 specifies an NVIDIA RTX 4060 laptop GPU w/ CUDA
# 12.8; falls back to CPU automatically on machines without a GPU.)
# ---------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class DatasetConfig:
    """ISLES 2022 dataset description (manuscript p.21, p.53)."""

    name: str = "ISLES 2022 Multi-Modal MRI Stroke Dataset"
    n_cases: int = 250                      # p.21: "250 MRI cases"
    n_stroke_centers: int = 3               # p.21: "three stroke centers"
    input_modality: str = "dwi"             # p.21/p.53: DWI used exclusively as model input
    available_modalities: tuple = ("dwi", "adc", "flair")  # present in raw data, only dwi is used

    # BIDS filename suffixes as laid out on disk, e.g.
    #   sub-strokecase0022/ses-0001/dwi/sub-strokecase0022_ses-0001_dwi.nii.gz
    #   sub-strokecase0022/ses-0001/dwi/sub-strokecase0022_ses-0001_adc.nii.gz
    #   sub-strokecase0022/ses-0001/anat/sub-strokecase0022_ses-0001_FLAIR.nii.gz
    #   derivatives/sub-strokecase0022/ses-0001/sub-strokecase0022_ses-0001_msk.nii.gz
    dwi_suffix: str = "dwi"
    adc_suffix: str = "adc"
    flair_suffix: str = "FLAIR"
    mask_suffix: str = "msk"
    session: str = "ses-0001"


@dataclass(frozen=True)
class PreprocessingConfig:
    """3D-to-2D conversion and normalization (manuscript p.54, p.69 Fig 3.2)."""

    slice_axis: int = 2                     # axial slicing of the 3D volume
    image_size: tuple = (224, 224)          # p.54: "resized to a uniform spatial dimension of 224 x 224"
    intensity_range: tuple = (0.0, 1.0)     # p.69 workflow: "Min-Max Intensity Normalization (0,1)"

    # p.69 workflow: "Brain Tissue Filtering (Non-zero Pixel Threshold)" -- slices
    # that are almost entirely background (skull-stripped black space) are dropped
    # before labeling so the dataset isn't dominated by empty slices.
    min_nonzero_fraction: float = 0.01

    # p.54: a slice is lesion-present if its corresponding mask slice contains
    # at least one positive voxel; otherwise lesion-absent.
    lesion_positive_voxel_threshold: int = 1


@dataclass(frozen=True)
class SplitConfig:
    """Patient-level stratified split (manuscript p.53, p.60-61)."""

    train_fraction: float = 0.80
    val_fraction: float = 0.10
    test_fraction: float = 0.10
    split_level: str = "patient"            # prevents same-patient slices leaking across subsets
    stratify_by: str = "lesion_presence"    # stratified sampling to preserve class balance per subset


@dataclass(frozen=True)
class AugmentationConfig:
    """Training-set-only augmentation (manuscript p.54-55, p.58).

    Applied only to the training split; validation/test slices are never
    augmented so evaluation metrics reflect unaugmented performance.
    """

    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_degrees: float = 15.0          # +/-15 degrees
    intensity_jitter_fraction: float = 0.10  # +/-10% of original pixel intensity

    # p.55: "augmentation will be applied more frequently to the minority class"
    # plus class weighting in the loss (see TrainingConfig.use_class_weighting)
    oversample_minority_class: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Architecture parameters (manuscript p.55-58, Figure 3.1)."""

    in_channels: int = 1                    # single-channel DWI slice
    conv_blocks: tuple = (32, 64, 128)      # 3 Conv+ReLU+MaxPool blocks per Figure 3.1
    kernel_size: int = 3
    pool_size: int = 2
    use_attention_gate: bool = True         # False -> baseline 2D CNN; True -> attention-gated 2D CNN
    fc_hidden_dim: int = 128
    output_activation: str = "sigmoid"      # p.58: "sigmoid activation function"


@dataclass(frozen=True)
class TrainingConfig:
    """Training/optimization hyperparameters (manuscript p.58, p.61)."""

    framework: str = "pytorch"
    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 32
    max_epochs: int = 30
    early_stopping_metric: str = "val_loss"
    early_stopping_patience: int = 5        # not numerically specified in manuscript; conservative default
    loss_function: str = "binary_cross_entropy"
    use_class_weighting: bool = True        # higher weight for the minority lesion-present class


@dataclass(frozen=True)
class ThresholdConfig:
    """Decision threshold strategy (manuscript p.60-61, RQ4)."""

    default_threshold: float = 0.5
    use_f1_optimized_threshold: bool = True
    threshold_search_range: tuple = (0.05, 0.95)
    threshold_search_step: float = 0.01
    # Per manuscript: the F1-optimal threshold is selected on the *validation*
    # set only, never on the held-out test set.
    selected_on_split: str = "validation"


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation metrics (manuscript p.17-18, p.63-65)."""

    metrics: tuple = (
        "accuracy",
        "precision",
        "sensitivity",   # recall
        "specificity",
        "f1_score",
        "roc_auc",
        "confusion_matrix",
    )
    interpretability_metric: str = "dice_coefficient"  # Grad-CAM vs. expert lesion mask


@dataclass(frozen=True)
class GradCAMConfig:
    """Grad-CAM interpretability layer (manuscript p.14-15, p.58-59)."""

    target_layer: str = "final_conv"        # last convolutional layer of the attention-gated model
    apply_relu: bool = True                 # p.59: "ReLU activation ... to retain only positive contributions"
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