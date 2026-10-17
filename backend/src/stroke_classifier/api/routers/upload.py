"""Upload a user-supplied ISLES 2022 case for prediction and Grad-CAM.

Flow: POST /api/upload/case with the DWI volume (and optionally the matching
expert mask), both NIfTI. The response lists every usable slice with both
models' probabilities and an ``upload_id``; the frontend then asks for one
slice's prediction or Grad-CAM by ``upload_id`` + ``slice_index``.

Privacy: files are decoded in memory and kept only as preprocessed slices in
a short-lived store (see upload_store.py); nothing is written to disk or logged,
and file names are not kept. Results for data from outside ISLES 2022 are NOT
validated, and a case from the training or validation split is not a held-out
evaluation.
"""

from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.routing import APIRoute
from starlette.formparsers import MultiPartParser

from stroke_classifier.api.routers.inference import (
    _MASK_OUTLINE_COLOR_BGR,
    _OVERLAY_ALPHA,
    _encode_png_base64,
    _image_tensor,
    _to_jet_bgr,
    _to_uint8_bgr_gray,
)
from stroke_classifier.api.schemas import (
    ModelName,
    UploadCaseResponse,
    UploadGradCamResponse,
    UploadPredictResponse,
    UploadSliceSummary,
)
from stroke_classifier.api.state import MODEL_NAMES, AppState, get_state
from stroke_classifier.api.upload_store import UploadedCase, UploadStore, get_upload_store
from stroke_classifier.config import CONFIG
from stroke_classifier.data.nifti_io import num_axial_slices
from stroke_classifier.data.upload import (
    MAX_UPLOAD_BYTES,
    UploadError,
    collect_warnings,
    load_nifti_bytes,
    preprocess_volume,
    validate_dwi_volume,
    validate_mask_volume,
)
from stroke_classifier.gradcam.dice import gradcam_dice_percentile

# Starlette spools multipart files larger than 1 MB to a temporary file on disk.
# Keep uploads (<= MAX_UPLOAD_BYTES per file) in memory instead, so the
# "never written to disk" statement in the thesis holds.
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES + 1024 * 1024

MAX_REQUEST_BYTES = 2 * MAX_UPLOAD_BYTES + 1024 * 1024


class _SizeLimitedRoute(APIRoute):
    """Reject an oversized upload from its Content-Length header BEFORE the body is read,
    so a huge request is never buffered. (A request without a Content-Length header is
    still limited per file after reading.)"""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            length = request.headers.get("content-length", "")
            if length.isdigit() and int(length) > MAX_REQUEST_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"The upload is larger than the {MAX_REQUEST_BYTES // (1024 * 1024)} MB request limit.",
                )
            return await original(request)

        return handler


router = APIRouter(prefix="/api", tags=["upload"], route_class=_SizeLimitedRoute)

_ALLOWED_SUFFIXES = (".nii", ".nii.gz")

UPLOAD_NOTICE = (
    "Research prototype, not for clinical use. Upload only anonymized ISLES 2022 data. "
    "Results for data from outside ISLES 2022 are not validated, and cases from the training or "
    "validation split are not held-out evaluations. The upload is kept in memory only, expires "
    "after inactivity, and can be deleted at any time."
)


def _read_upload(file: UploadFile, what: str) -> bytes:
    name = (file.filename or "").lower()
    if not name.endswith(_ALLOWED_SUFFIXES):
        raise HTTPException(status_code=415, detail=f"The {what} must be a .nii or .nii.gz file.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"The {what} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    return data


def _get_case(store: UploadStore, upload_id: str) -> UploadedCase:
    case = store.get(upload_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Upload not found or expired. Please upload the case again.")
    return case


def _get_sample(case: UploadedCase, slice_index: int):
    sample = case.samples.get(slice_index)
    if sample is None:
        raise HTTPException(status_code=404, detail=f"Slice {slice_index} is not a usable brain-tissue slice of this upload.")
    return sample


@router.post("/upload/case", response_model=UploadCaseResponse)
def upload_case(
    dwi: UploadFile | None = File(default=None, description="DWI volume, .nii or .nii.gz"),
    mask: UploadFile | None = File(default=None, description="Optional expert lesion mask, .nii or .nii.gz"),
    state: AppState = Depends(get_state),
    store: UploadStore = Depends(get_upload_store),
) -> UploadCaseResponse:
    if dwi is None or not dwi.filename:
        raise HTTPException(
            status_code=400, detail="No DWI file was received. Send the DWI volume in the multipart field named 'dwi'."
        )
    has_mask = mask is not None and bool(mask.filename)
    try:
        dwi_volume = load_nifti_bytes(_read_upload(dwi, "DWI file"))
        validate_dwi_volume(dwi_volume)
        mask_volume = load_nifti_bytes(_read_upload(mask, "mask file")) if has_mask else None
        if mask_volume is not None:
            validate_mask_volume(mask_volume)
        samples = preprocess_volume(dwi_volume, mask_volume)
        upload_warnings = collect_warnings(dwi_volume, mask_volume, len(samples))
    except UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))

    n_total_slices = num_axial_slices(dwi_volume, CONFIG.preprocessing.slice_axis)
    del dwi_volume, mask_volume

    with state.inference_lock:
        probabilities = {
            name: [state.predict(name, _image_tensor(sample)) for sample in samples] for name in MODEL_NAMES
        }

    case = store.put(samples, has_mask)
    slices = [
        UploadSliceSummary(
            slice_index=sample.slice_index,
            lesion_pixel_count=int(sample.mask.sum()) if has_mask else None,
            label=sample.label if has_mask else None,
            baseline_probability=probabilities["baseline"][i],
            attention_probability=probabilities["attention"][i],
        )
        for i, sample in enumerate(samples)
    ]
    return UploadCaseResponse(
        upload_id=case.upload_id,
        has_mask=has_mask,
        n_total_slices=n_total_slices,
        n_usable_slices=len(samples),
        expires_in_seconds=store.ttl_seconds,
        default_threshold=CONFIG.threshold.default_threshold,
        f1_optimized_thresholds={name: state.f1_optimized_threshold[name] for name in MODEL_NAMES},
        notice=UPLOAD_NOTICE,
        warnings=upload_warnings,
        slices=slices,
    )


@router.get("/upload/{upload_id}/predict", response_model=UploadPredictResponse)
def predict_uploaded_slice(
    upload_id: str,
    slice_index: int,
    model: ModelName,
    state: AppState = Depends(get_state),
    store: UploadStore = Depends(get_upload_store),
) -> UploadPredictResponse:
    case = _get_case(store, upload_id)
    sample = _get_sample(case, slice_index)

    with state.inference_lock:
        probability = state.predict(model, _image_tensor(sample))

    default_threshold = CONFIG.threshold.default_threshold
    f1_threshold = state.f1_optimized_threshold[model]
    return UploadPredictResponse(
        upload_id=upload_id,
        slice_index=slice_index,
        model=model,
        probability=probability,
        ground_truth=sample.label if case.has_mask else None,
        default_threshold=default_threshold,
        f1_optimized_threshold=f1_threshold,
        predicted_label_default=int(probability >= default_threshold),
        predicted_label_f1_optimized=int(probability >= f1_threshold),
    )


@router.get("/upload/{upload_id}/gradcam", response_model=UploadGradCamResponse)
def gradcam_uploaded_slice(
    upload_id: str,
    slice_index: int,
    model: ModelName,
    state: AppState = Depends(get_state),
    store: UploadStore = Depends(get_upload_store),
) -> UploadGradCamResponse:
    case = _get_case(store, upload_id)
    sample = _get_sample(case, slice_index)
    image_tensor = _image_tensor(sample)

    with state.inference_lock:
        heatmap = state.gradcam[model].generate(image_tensor)
        probability = state.predict(model, image_tensor)

    top_percent = state.gradcam_binarization_top_percent
    base_bgr = _to_uint8_bgr_gray(sample.image)
    overlay_bgr = cv2.addWeighted(base_bgr, 1 - _OVERLAY_ALPHA, _to_jet_bgr(heatmap), _OVERLAY_ALPHA, 0)

    dice_score = None
    outline_png = None
    if case.has_mask:
        dice_score = gradcam_dice_percentile(heatmap, sample.mask, top_percent)
        outline_bgr = overlay_bgr.copy()
        contours, _ = cv2.findContours(sample.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outline_bgr, contours, -1, _MASK_OUTLINE_COLOR_BGR, 2)
        outline_png = _encode_png_base64(outline_bgr)

    return UploadGradCamResponse(
        upload_id=upload_id,
        slice_index=slice_index,
        model=model,
        probability=probability,
        ground_truth=sample.label if case.has_mask else None,
        dice_score=dice_score,
        binarization_top_percent=top_percent,
        target_layer=state.target_layer_name[model],
        original_image_png=_encode_png_base64(base_bgr),
        heatmap_overlay_png=_encode_png_base64(overlay_bgr),
        heatmap_mask_outline_png=outline_png,
    )


@router.delete("/upload/{upload_id}")
def delete_uploaded_case(upload_id: str, store: UploadStore = Depends(get_upload_store)) -> dict:
    if not store.delete(upload_id):
        raise HTTPException(status_code=404, detail="Upload not found or already expired.")
    return {"deleted": True}
