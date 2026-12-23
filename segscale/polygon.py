"""Convert binary masks to ordered integer polygon rings in image coordinates."""

import cv2
import numpy as np

from .data import binary_mask

Ring = list[list[int]]


def signed_area2(ring: Ring) -> int:
    """Twice the signed area. Positive is clockwise when y increases downwards."""
    return sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1]))


def canonical_ring(points: Ring) -> Ring:
    """Remove zero-length edges and fix winding and the initial vertex."""
    ring = []
    for point in points:
        if not ring or point != ring[-1]:
            ring.append(point)
    if not ring:
        raise ValueError("Empty ring")
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    area = signed_area2(ring)
    if area < 0:
        ring.reverse()
    start = min(range(len(ring)), key=lambda i: (ring[i][1], ring[i][0]))
    ring = ring[start:] + ring[:start]
    if area == 0:
        # Point and line components are valid for small or thin structures.
        ring = min(ring, [ring[0], *reversed(ring[1:])])
    return ring


def mask_to_polygons(mask: np.ndarray, epsilon_ratio: float = 0.001) -> list[Ring]:
    """Apply Douglas–Peucker with tolerance relative to each contour's perimeter."""
    if not 0 <= epsilon_ratio <= 1:
        raise ValueError("epsilon_ratio must be in [0, 1]")
    pixels = binary_mask(mask).astype(np.uint8)
    height, width = pixels.shape
    contours, _ = cv2.findContours(pixels, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = []
    for contour in contours:
        tolerance = epsilon_ratio * cv2.arcLength(contour, True)
        points = cv2.approxPolyDP(contour, tolerance, True)
        if len(points) < 3 and len(contour) >= 3:
            points = cv2.approxPolyDP(contour, 0, True)
        scaled = np.rint(points.reshape(-1, 2) / [width, height] * 1000)
        rings.append(canonical_ring(scaled.clip(1, 1000).astype(np.int32).tolist()))
    rings.sort(key=lambda r: (-abs(signed_area2(r)), min(y for x, y in r),
                              min(x for x, y in r), r))
    return rings
