"""Per-pair metrics shared by supervised filtering, GRPO and evaluation."""

import numpy as np

from .data import binary_mask, valid_region
from .masks import parse_prediction, rasterize


def dice_iou(pred: np.ndarray, truth: np.ndarray,
             valid_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Compute Dice and IoU in [0, 1] within the annotated region."""
    pred, truth = binary_mask(pred), binary_mask(truth)
    if pred.shape != truth.shape:
        raise ValueError("Prediction and ground truth dimensions differ")
    return _overlap(pred, truth, valid_region(valid_mask, truth.shape))


def _overlap(pred, truth, valid):
    if valid is not None:
        pred, truth = pred & valid, truth & valid
    intersection = int(np.count_nonzero(pred & truth))
    total = int(np.count_nonzero(pred)) + int(np.count_nonzero(truth))
    if total == 0:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)


def score_prediction(text: str, truth: np.ndarray, valid_mask: np.ndarray | None = None,
                     *, truncated: bool = False) -> dict:
    """Penalize invalid output even if the true mask is empty. Never close a prefix."""
    valid = valid_region(valid_mask, truth.shape)
    invalid = dict(dice=0.0, iou=0.0, valid=False, truncated=bool(truncated))
    if truncated:
        return invalid
    try:
        rings = parse_prediction(text)
    except ValueError:
        return invalid
    height, width = truth.shape
    prediction = rasterize(rings, width, height)
    dice, iou = _overlap(prediction, binary_mask(truth), valid)
    return dict(dice=dice, iou=iou, valid=True, truncated=False)
