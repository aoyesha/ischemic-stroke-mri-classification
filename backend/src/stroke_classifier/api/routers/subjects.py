from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from stroke_classifier.api.schemas import SliceSummary, SubjectSummary
from stroke_classifier.api.state import AppState, get_state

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
