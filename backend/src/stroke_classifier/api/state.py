"""Singleton application state: trained models, precomputed artifacts, and a
lazily-populated per-subject preprocessed-slice cache.

Everything here is built once at app startup (see main.py's lifespan) rather
than per-request -- checkpoints are loaded once, metrics/history/
interpretability JSON is read once, and each subject's slices are
preprocessed at most once per process lifetime.
"""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from stroke_classifier.api.schemas import ModelName, SplitName
from stroke_classifier.config import DEVICE, METRICS_DIR
from stroke_classifier.data.paths import discover_subjects, get_case
from stroke_classifier.data.preprocessing import SliceSample, preprocess_case
from stroke_classifier.data.splits import DatasetSplit, make_patient_level_split, subject_has_lesion
from stroke_classifier.evaluation.evaluate import get_checkpoint_metadata, load_checkpoint
from stroke_classifier.gradcam.best_slice import SliceScore, select_best_slice
from stroke_classifier.gradcam.dice import gradcam_dice_percentile
from stroke_classifier.gradcam.gradcam import GradCAM
from stroke_classifier.models.cnn import StrokeCNN

MODEL_NAMES: tuple[ModelName, ...] = ("baseline", "attention")


@dataclass
class BestSliceResult:
    """Everything the /api/subjects/{subject_id}/best-slice route needs to
    describe and render the chosen slice, produced by AppState.find_best_slice().
    """

    sample: SliceSample
    selection_criterion: str
    dice_score: float | None
    heatmap: np.ndarray
    baseline_probability: float
    attention_probability: float


def _target_layer(model_name: ModelName, model: StrokeCNN) -> torch.nn.Module:
    if model_name == "attention":
        return cast(torch.nn.Module, model.conv_blocks[-1].attention_gate)
    return cast(torch.nn.Module, model.conv_blocks[-1].conv)


def _target_layer_name(model_name: ModelName) -> str:
    if model_name == "attention":
        return "conv_blocks[-1].attention_gate (post-attention-gate features)"
    return "conv_blocks[-1].conv (final convolutional layer)"


def _load_json(path) -> dict:
    with open(path) as f:
        return json.load(f)


def _load_training_history(model_name: ModelName) -> list[dict]:
    path = METRICS_DIR / f"{model_name}_training_history.csv"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return [
            {"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"]), "val_loss": float(row["val_loss"])}
            for row in reader
        ]


class AppState:
    """Holds every model/artifact the API serves. Constructed once at startup."""

    def __init__(self) -> None:
        self.split: DatasetSplit = make_patient_level_split()
        self.subject_split_lookup: dict[str, SplitName] = {
            **{s: "train" for s in self.split.train_subjects},
            **{s: "val" for s in self.split.val_subjects},
            **{s: "test" for s in self.split.test_subjects},
        }

        self.subject_lesion_flags: dict[str, bool] = {
            subject_id: subject_has_lesion(subject_id) for subject_id in discover_subjects()
        }

        self.models: dict[ModelName, StrokeCNN] = {name: load_checkpoint(name) for name in MODEL_NAMES}
        self.checkpoint_metadata: dict[ModelName, dict] = {
            name: get_checkpoint_metadata(name) for name in MODEL_NAMES
        }
        self.gradcam: dict[ModelName, GradCAM] = {
            name: GradCAM(model, _target_layer(name, model)) for name, model in self.models.items()
        }
        self.target_layer_name: dict[ModelName, str] = {name: _target_layer_name(name) for name in MODEL_NAMES}

        self.test_metrics: dict[ModelName, dict] = {
            name: _load_json(METRICS_DIR / f"{name}_test_metrics.json") for name in MODEL_NAMES
        }
        self.f1_optimized_threshold: dict[ModelName, float] = {
            name: self.test_metrics[name]["f1_optimized_threshold_metrics"]["threshold"] for name in MODEL_NAMES
        }
        self.training_history: dict[ModelName, list[dict]] = {
            name: _load_training_history(name) for name in MODEL_NAMES
        }
        self.predictions: dict[ModelName, dict] = {
            name: _load_json(METRICS_DIR / f"{name}_test_predictions.json") for name in MODEL_NAMES
        }
        self.interpretability: dict = _load_json(METRICS_DIR / "attention_gradcam_dice_test_final.json")
        self.gradcam_binarization_top_percent: float = self.interpretability["selected_top_percent"]

        self._slice_cache: dict[str, dict[int, SliceSample]] = {}

        self.inference_lock = threading.Lock()

    def subjects(self) -> list[str]:
        return list(self.subject_split_lookup.keys())

    def get_subject_slices(self, subject_id: str) -> dict[int, SliceSample]:
        if subject_id not in self.subject_split_lookup:
            raise KeyError(subject_id)

        cached = self._slice_cache.get(subject_id)
        if cached is not None:
            return cached

        case = get_case(subject_id)
        samples = preprocess_case(case)
        by_index = {s.slice_index: s for s in samples}
        self._slice_cache[subject_id] = by_index
        return by_index

    @torch.no_grad()
    def predict(self, model_name: ModelName, image_tensor: torch.Tensor) -> float:
        model = self.models[model_name]
        model.eval()
        batch = image_tensor.unsqueeze(0).to(DEVICE)
        probability = model(batch).item()
        return probability

    def find_best_slice(self, subject_id: str) -> BestSliceResult:
        """Pick this subject's single best-representative slice for the
        frontend's per-case "download best slice" feature (see
        gradcam.best_slice.select_best_slice for the selection rule: best
        Grad-CAM/expert-mask Dice among lesion-present slices, falling back
        to highest probability if the case has none), and return everything
        the API needs to describe and render it.

        Raises KeyError for an unknown subject (propagated from
        get_subject_slices) and ValueError if the subject has zero usable
        slices at all.

        Runs the whole scan under `inference_lock`: it drives the shared
        models and the shared GradCAM instance through several
        forward+backward passes, the same shared, mutable state
        /api/predict and /api/gradcam already serialize access to.
        """

        slices = self.get_subject_slices(subject_id)
        if not slices:
            raise ValueError(f"No usable slices for subject: {subject_id}")

        samples = sorted(slices.values(), key=lambda s: s.slice_index)
        attention_gradcam = self.gradcam["attention"]

        with self.inference_lock:
            scores: list[SliceScore] = []
            for sample in samples:
                image_tensor = torch.from_numpy(sample.image).unsqueeze(0).float()
                probability = self.predict("attention", image_tensor)
                dice_score = None
                if sample.label == 1:
                    heatmap = attention_gradcam.generate(image_tensor)
                    dice_score = gradcam_dice_percentile(
                        heatmap, sample.mask, self.gradcam_binarization_top_percent
                    )
                scores.append(SliceScore(sample=sample, probability=probability, dice_score=dice_score))

            chosen_sample, criterion, dice_score = select_best_slice(scores)

            chosen_image_tensor = torch.from_numpy(chosen_sample.image).unsqueeze(0).float()
            heatmap = attention_gradcam.generate(chosen_image_tensor)
            attention_probability = self.predict("attention", chosen_image_tensor)
            baseline_probability = self.predict("baseline", chosen_image_tensor)

        return BestSliceResult(
            sample=chosen_sample,
            selection_criterion=criterion,
            dice_score=dice_score,
            heatmap=heatmap,
            baseline_probability=baseline_probability,
            attention_probability=attention_probability,
        )


app_state: AppState | None = None


def get_state() -> AppState:
    if app_state is None:
        raise RuntimeError("AppState not initialized -- app startup hasn't run yet.")
    return app_state
