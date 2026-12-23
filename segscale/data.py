"""Read a JSON Lines manifest and resolve paths against its containing directory."""

from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 1024


def iter_samples(manifest: str | Path, require_mask: bool = True) -> Iterator[dict]:
    """Stream rows in order. The default sample ID is the one-based line number."""
    path = Path(manifest).expanduser().resolve()
    required = ("image", "target", "mask") if require_mask else ("image", "target")
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            location = f"{path.name}:{line_no}"
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            sample_id = row.get("id", line_no)
            row["id"] = str(sample_id) if type(sample_id) is int else sample_id
            row.setdefault("dataset", "default")
            row.setdefault("modality", "unknown")
            optional = ("valid_mask",) if row.get("valid_mask") is not None else ()
            for key in ("id", "dataset", "modality", *required, *optional):
                value = row.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{location}: expected a nonempty string for {key}")
            for key in ("id", "dataset", "modality"):
                row[key] = row[key].strip()
            for key in ("image", "mask", "valid_mask"):
                if row.get(key):
                    row[key] = str(path.parent / Path(row[key]).expanduser())
            yield row


def iter_training_samples(manifest: str | Path) -> Iterator[dict]:
    for row in iter_samples(manifest):
        if str(row.get("split", "train")).strip().lower() != "train":
            raise ValueError(f"{row['id']}: expected a train-only manifest")
        yield row


def load_image(path: str | Path) -> Image.Image:
    """Resize an already windowed 2D image for the model, leaving masks untouched."""
    with Image.open(path) as image:
        return image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


def binary_mask(array: np.ndarray) -> np.ndarray:
    """Validate a single-channel mask before converting it to boolean."""
    array = np.asarray(array)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"Expected a non-empty 2D mask, got shape {array.shape}")
    if array.dtype != bool:
        maximum = array.max()
        if maximum not in (0, 1, 255) or np.any((array != 0) & (array != maximum)):
            raise ValueError("Expected a binary mask encoded as 0/1 or 0/255")
    return array.astype(bool, copy=False)


def load_mask(path: str | Path) -> np.ndarray:
    """Read a single-channel label image at its original resolution."""
    with Image.open(path) as image:
        return binary_mask(np.asarray(image))


def valid_region(valid_mask, shape, *, sample_id=None):
    if valid_mask is None:
        return None
    valid = binary_mask(valid_mask)
    prefix = f"{sample_id}: " if sample_id is not None else ""
    if valid.shape != shape:
        raise ValueError(f"{prefix}mask and valid_mask sizes differ (expected dimensions {shape}, got {valid.shape})")
    if not valid.any():
        raise ValueError(f"{prefix}valid_mask must include at least one annotated pixel")
    return valid


def load_training_masks(row: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Check native image and label dimensions before preparing SFT or GRPO data."""
    mask = load_mask(row["mask"])
    with Image.open(row["image"]) as image:
        if image.size != mask.shape[::-1]:
            raise ValueError(f"{row['id']}: image and mask sizes differ")
    valid = load_mask(row["valid_mask"]) if row.get("valid_mask") else None
    return mask, valid_region(valid, mask.shape, sample_id=row["id"])
