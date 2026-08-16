"""Training-set-only data augmentation """

from __future__ import annotations

import cv2
import numpy as np

from stroke_classifier.config import CONFIG


def _rotate(image: np.ndarray, mask: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
    rotated_image = cv2.warpAffine(
        image, rotation_matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    rotated_mask = cv2.warpAffine(
        mask.astype(np.float32), rotation_matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0.0
    )
    return rotated_image.astype(np.float32), (rotated_mask > 0).astype(np.uint8)


def augment_slice(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the manuscript's training-only augmentation pipeline to one slice.

    ``image`` is float32 in [0, 1], shape (H, W). ``mask`` is uint8 in {0, 1},
    same shape. Returns the augmented (image, mask) pair.
    """

    aug_cfg = CONFIG.augmentation

    # p.54-55: horizontal/vertical flip, each applied with probability 0.5.
    if np.random.random() < aug_cfg.horizontal_flip_prob:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()

    if np.random.random() < aug_cfg.vertical_flip_prob:
        image = np.flipud(image).copy()
        mask = np.flipud(mask).copy()

    # p.54-55: rotation within +/-15 degrees.
    degrees = np.random.uniform(-aug_cfg.rotation_degrees, aug_cfg.rotation_degrees)
    image, mask = _rotate(image, mask, degrees)

    # p.54-55: intensity jitter within +/-10% of original pixel intensity.
    jitter = 1.0 + np.random.uniform(
        -aug_cfg.intensity_jitter_fraction, aug_cfg.intensity_jitter_fraction
    )
    image = np.clip(image * jitter, 0.0, 1.0).astype(np.float32)

    return image, mask


if __name__ == "__main__":
    from stroke_classifier.data.paths import get_case
    from stroke_classifier.data.preprocessing import preprocess_case

    case = get_case("sub-strokecase0022")
    samples = preprocess_case(case)
    original = samples[len(samples) // 2]

    augmented_image, augmented_mask = augment_slice(original.image, original.mask)

    print(f"original:  shape={original.image.shape}, range=[{original.image.min():.3f}, {original.image.max():.3f}]")
    print(f"augmented: shape={augmented_image.shape}, range=[{augmented_image.min():.3f}, {augmented_image.max():.3f}]")
    print(f"mask unique values still binary: {set(np.unique(augmented_mask).tolist()) <= {0, 1}}")