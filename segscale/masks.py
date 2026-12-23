"""Validate model output and reconstruct native-resolution masks."""

import json

import cv2
import numpy as np

from .polygon import Ring


def parse_prediction(text: str, max_vertices: int = 65536) -> list[Ring]:
    """Read only JSON integer rings. An empty outer array denotes no foreground."""
    try:
        rings = json.loads(text)
    except (TypeError, RecursionError) as exc:
        raise ValueError("Invalid polygon JSON") from exc
    if not isinstance(rings, list):
        raise ValueError("Prediction must be a list of rings")
    count = 0
    for ring in rings:
        if not isinstance(ring, list) or not ring:
            raise ValueError("Each ring must contain at least one point")
        count += len(ring)
        if count > max_vertices:
            raise ValueError("Too many vertices")
        for point in ring:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Each point must be an [x, y] pair")
            if any(type(n) is not int or not 1 <= n <= 1000 for n in point):
                raise ValueError("Coordinates must be integers in [1, 1000]")
    return rings


def rasterize(rings: list[Ring], width: int, height: int) -> np.ndarray:
    """Fill all parsed rings together so nested contours follow the even-odd rule."""
    if min(width, height) < 1:
        raise ValueError("Mask dimensions must be positive")
    mask = np.zeros((height, width), dtype=np.uint8)
    contours = []
    for ring in rings:
        points = np.rint(np.asarray(ring, dtype=np.float64) / 1000 * [width, height])
        contours.append(np.clip(points, 0, [width - 1, height - 1]).astype(np.int32))
    if contours:
        cv2.fillPoly(mask, contours, 1)
    return mask.astype(bool)
