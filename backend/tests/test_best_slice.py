import numpy as np
import pytest

from stroke_classifier.data.preprocessing import SliceSample
from stroke_classifier.gradcam.best_slice import (
    BEST_GRADCAM_OVERLAP,
    HIGHEST_PROBABILITY_NO_LESION,
    SliceScore,
    select_best_slice,
)

_DUMMY_IMAGE = np.zeros((2, 2), dtype=np.float32)
_DUMMY_MASK = np.zeros((2, 2), dtype=np.uint8)


def _sample(slice_index: int, label: int) -> SliceSample:
    return SliceSample(
        subject_id="sub-strokecase0001",
        slice_index=slice_index,
        image=_DUMMY_IMAGE,
        mask=_DUMMY_MASK,
        label=label,
    )


def test_picks_highest_dice_among_lesion_present_slices_over_higher_probability_absent_slice() -> None:
    scores = [
        SliceScore(sample=_sample(0, label=0), probability=0.99, dice_score=None),
        SliceScore(sample=_sample(1, label=1), probability=0.60, dice_score=0.40),
        SliceScore(sample=_sample(2, label=1), probability=0.55, dice_score=0.85),
    ]

    chosen, criterion, dice_score = select_best_slice(scores)

    assert chosen.slice_index == 2
    assert criterion == BEST_GRADCAM_OVERLAP
    assert dice_score == 0.85


def test_falls_back_to_highest_probability_when_no_lesion_present_slices() -> None:
    scores = [
        SliceScore(sample=_sample(0, label=0), probability=0.10, dice_score=None),
        SliceScore(sample=_sample(1, label=0), probability=0.42, dice_score=None),
    ]

    chosen, criterion, dice_score = select_best_slice(scores)

    assert chosen.slice_index == 1
    assert criterion == HIGHEST_PROBABILITY_NO_LESION
    assert dice_score is None


def test_raises_on_empty_scores() -> None:
    with pytest.raises(ValueError):
        select_best_slice([])
