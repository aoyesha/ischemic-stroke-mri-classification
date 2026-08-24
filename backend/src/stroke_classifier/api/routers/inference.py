from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException

from stroke_classifier.api.schemas import GradCamResponse, ModelName, PredictRequest, PredictResponse
from stroke_classifier.api.state import AppState, get_state
from stroke_classifier.config import CONFIG
from stroke_classifier.data.preprocessing import SliceSample
from stroke_classifier.gradcam.dice import gradcam_dice_percentile

router = APIRouter(prefix="/api", tags=["inference"])

_OVERLAY_ALPHA = 0.45  # matches gradcam/visualize.py's matplotlib overlay alpha
_MASK_OUTLINE_COLOR_BGR = (0, 255, 0)


def _get_slice(state: AppState, subject_id: str, slice_index: int) -> SliceSample:
    try:
        slices = state.get_subject_slices(subject_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown subject: {subject_id}")

    sample = slices.get(slice_index)
    if sample is None:
        raise HTTPException(
            status_code=404, detail=f"Slice {slice_index} not found for {subject_id} (not a usable brain-tissue slice)"
        )
    return sample


def _image_tensor(sample: SliceSample) -> torch.Tensor:
    return torch.from_numpy(sample.image).unsqueeze(0).float()


def _to_uint8_bgr_gray(image: np.ndarray) -> np.ndarray:
    image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2BGR)


def _to_jet_bgr(heatmap: np.ndarray) -> np.ndarray:
    heatmap_uint8 = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)


def _encode_png_base64(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, state: AppState = Depends(get_state)) -> PredictResponse:
    sample = _get_slice(state, body.subject_id, body.slice_index)
    with state.inference_lock:
        probability = state.predict(body.model, _image_tensor(sample))

    default_threshold = CONFIG.threshold.default_threshold
    f1_threshold = state.f1_optimized_threshold[body.model]

    return PredictResponse(
        subject_id=body.subject_id,
        slice_index=body.slice_index,
        model=body.model,
        probability=probability,
        ground_truth=sample.label,
        default_threshold=default_threshold,
        f1_optimized_threshold=f1_threshold,
        predicted_label_default=int(probability >= default_threshold),
        predicted_label_f1_optimized=int(probability >= f1_threshold),
    )


@router.get("/gradcam", response_model=GradCamResponse)
def gradcam(
    subject_id: str,
    slice_index: int,
    model: ModelName,
    state: AppState = Depends(get_state),
) -> GradCamResponse:
    sample = _get_slice(state, subject_id, slice_index)
    image_tensor = _image_tensor(sample)

    with state.inference_lock:
        heatmap = state.gradcam[model].generate(image_tensor)
        probability = state.predict(model, image_tensor)

    top_percent = state.gradcam_binarization_top_percent
    dice_score = gradcam_dice_percentile(heatmap, sample.mask, top_percent)

    base_bgr = _to_uint8_bgr_gray(sample.image)
    heatmap_bgr = _to_jet_bgr(heatmap)
    overlay_bgr = cv2.addWeighted(base_bgr, 1 - _OVERLAY_ALPHA, heatmap_bgr, _OVERLAY_ALPHA, 0)

    outline_bgr = overlay_bgr.copy()
    contours, _ = cv2.findContours(sample.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline_bgr, contours, -1, _MASK_OUTLINE_COLOR_BGR, 2)

    return GradCamResponse(
        subject_id=subject_id,
        slice_index=slice_index,
        model=model,
        probability=probability,
        ground_truth=sample.label,
        dice_score=dice_score,
        binarization_top_percent=top_percent,
        target_layer=state.target_layer_name[model],
        original_image_png=_encode_png_base64(base_bgr),
        heatmap_overlay_png=_encode_png_base64(overlay_bgr),
        heatmap_mask_outline_png=_encode_png_base64(outline_bgr),
    )
