from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use("Agg")  # must run before pyplot is imported, same as every gradcam/*.py script
import matplotlib.pyplot as plt
from fastapi import APIRouter, Depends, HTTPException

from stroke_classifier.api.schemas import BestSliceResponse, SliceSummary, SubjectSummary
from stroke_classifier.api.state import AppState, get_state
from stroke_classifier.config import CONFIG
from stroke_classifier.gradcam.simulate_case import label_of, render_simulation_figure

router = APIRouter(prefix="/api", tags=["subjects"])


@router.get("/subjects", response_model=list[SubjectSummary])
def list_subjects(state: AppState = Depends(get_state)) -> list[SubjectSummary]:
    return [
        SubjectSummary(
            subject_id=subject_id,
            split=state.subject_split_lookup[subject_id],
            has_lesion=state.subject_lesion_flags[subject_id],
        )
        for subject_id in state.subjects()
    ]


@router.get("/subjects/{subject_id}/slices", response_model=list[SliceSummary])
def get_subject_slices(subject_id: str, state: AppState = Depends(get_state)) -> list[SliceSummary]:
    try:
        slices = state.get_subject_slices(subject_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown subject: {subject_id}")

    return [
        SliceSummary(
            slice_index=sample.slice_index,
            label=sample.label,
            lesion_pixel_count=int(sample.mask.sum()),
        )
        for sample in sorted(slices.values(), key=lambda s: s.slice_index)
    ]


@router.get("/subjects/{subject_id}/best-slice", response_model=BestSliceResponse)
def get_best_slice(subject_id: str, state: AppState = Depends(get_state)) -> BestSliceResponse:
    """Pick this subject's single best-representative slice (see
    gradcam.best_slice for the selection rule) and render the same
    Input DWI / Grad-CAM / Expert Mask comparison figure simulate_case.py
    produces, so the frontend can offer a one-click "download best slice"
    per case without the user having to hunt for a good slice themselves.
    """

    try:
        result = state.find_best_slice(subject_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown subject: {subject_id}")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    sample = result.sample
    lesion_pixels = int(sample.mask.sum())
    default_threshold = CONFIG.threshold.default_threshold
    f1_threshold = state.f1_optimized_threshold["attention"]

    fig = render_simulation_figure(
        subject_id=subject_id,
        slice_index=sample.slice_index,
        image=sample.image,
        mask=sample.mask,
        heatmap=result.heatmap,
        ground_truth_present=sample.label == 1,
        lesion_pixels=lesion_pixels,
        baseline_probability=result.baseline_probability,
        baseline_label=label_of(result.baseline_probability, default_threshold),
        attention_probability=result.attention_probability,
        attention_label=label_of(result.attention_probability, default_threshold),
    )
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    figure_png = base64.b64encode(buffer.getvalue()).decode("ascii")

    return BestSliceResponse(
        subject_id=subject_id,
        slice_index=sample.slice_index,
        selection_criterion=result.selection_criterion,
        ground_truth=sample.label,
        lesion_pixel_count=lesion_pixels,
        dice_score=result.dice_score,
        binarization_top_percent=state.gradcam_binarization_top_percent,
        baseline_probability=result.baseline_probability,
        attention_probability=result.attention_probability,
        default_threshold=default_threshold,
        f1_optimized_threshold=f1_threshold,
        predicted_label_default=int(result.attention_probability >= default_threshold),
        predicted_label_f1_optimized=int(result.attention_probability >= f1_threshold),
        figure_png=figure_png,
    )
