"""Selects the single "best" slice to feature for a case (subject).

Backs the frontend's per-case "download best slice" button: the
/api/subjects/{subject_id}/best-slice route (routers/subjects.py) calls
AppState.find_best_slice(), which scores every slice in the case and hands
the scores to select_best_slice() below to make the actual pick.

"Best" here means the same thing find_sample_candidates.py already looks
for when ranking manuscript examples: among this case's lesion-present
slices, the one where the attention-gated model's Grad-CAM heatmap most
closely matches the expert lesion mask -- the highest Dice score at the
manuscript's validated percentile binarization threshold (see
gradcam/evaluate_interpretability.py). That is the clearest, most
trustworthy example this case's model output produced, not just the
highest raw probability.

If the case has no lesion-present slices at all, there is no expert mask
to score Grad-CAM against, so this falls back to the slice with the
highest predicted lesion probability instead -- the endpoint should always
return *something* for a lesion-absent case rather than 404ing.

Kept free of torch/model dependencies so the selection rule itself can be
unit-tested against plain SliceSample + score data (see
tests/test_best_slice.py), independent of any trained checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

from stroke_classifier.data.preprocessing import SliceSample

BEST_GRADCAM_OVERLAP = "best_gradcam_overlap"
HIGHEST_PROBABILITY_NO_LESION = "highest_probability_no_lesion"


@dataclass(frozen=True)
class SliceScore:
    """Precomputed per-slice inputs to the selection rule."""

    sample: SliceSample
    probability: float
    dice_score: float | None  # None for lesion-absent slices (nothing to score)


def select_best_slice(scores: list[SliceScore]) -> tuple[SliceSample, str, float | None]:
    """Pick the best-slice sample from a case's precomputed per-slice scores.

    Returns (chosen_sample, selection_criterion, dice_score_or_None).
    Raises ValueError if `scores` is empty -- the caller is expected to
    have already confirmed the subject has at least one usable slice.
    """

    if not scores:
        raise ValueError("select_best_slice() called with no slices")

    lesion_present = [s for s in scores if s.sample.label == 1 and s.dice_score is not None]

    if lesion_present:
        best = max(lesion_present, key=lambda s: s.dice_score)
        return best.sample, BEST_GRADCAM_OVERLAP, best.dice_score

    best = max(scores, key=lambda s: s.probability)
    return best.sample, HIGHEST_PROBABILITY_NO_LESION, None
