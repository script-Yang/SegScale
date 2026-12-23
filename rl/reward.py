"""Mask IoU reward for verl. Reference masks never enter the model prompt."""

from functools import lru_cache
import json

from segscale.data import load_mask
from segscale.metrics import score_prediction


@lru_cache(maxsize=32)
def _mask(path):
    mask = load_mask(path)
    mask.setflags(write=False)
    return mask


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Score one rollout. Bad labels raise an error instead of penalising the policy."""
    truth = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    mask = _mask(truth["mask"])
    valid = _mask(truth["valid_mask"]) if truth.get("valid_mask") else None
    info = extra_info or {}
    capped = bool(info.get("truncated") or info.get("finish_reason") == "length")
    metrics = score_prediction(solution_str, mask, valid, truncated=capped)
    return {
        "score": metrics["iou"],
        "iou": metrics["iou"],
        "dice": metrics["dice"],
        "valid_format": float(metrics["valid"]),
        "truncated": float(capped),
    }
