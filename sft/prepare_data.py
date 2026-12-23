"""Convert training masks to supervised polygon targets at native resolution."""

import argparse
import json
import os
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from segscale.data import iter_training_samples, load_training_masks
from segscale.masks import rasterize
from segscale.metrics import dice_iou
from segscale.polygon import mask_to_polygons


def prepare(manifest, output):
    output = Path(output).resolve()
    index_path = Path(f"{output}.idx")
    for path in (output, index_path):
        if path.exists():
            raise ValueError(f"{path} already exists. Choose a different output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(kept=0, empty=0, low_iou=0)
    # Publish the JSONL and its compact byte-offset index only after a complete pass.
    with TemporaryDirectory(dir=output.parent) as work:
        data, offsets = Path(work) / "rows", Path(work) / "index"
        with data.open("wb") as rows, offsets.open("wb") as index:
            index.write(pack("<Q", 0))
            for row in iter_training_samples(manifest):
                mask, valid = load_training_masks(row)
                if valid is not None and not valid.all():
                    raise ValueError(f"{row['id']}: SFT requires a fully annotated mask")
                if not mask.any():
                    counts["empty"] += 1
                    continue
                height, width = mask.shape
                rings = mask_to_polygons(mask)
                _, iou = dice_iou(rasterize(rings, width, height), mask)
                if iou < 0.95:
                    counts["low_iou"] += 1
                    continue
                sample = {
                    "id": row["id"],
                    "image": os.path.relpath(row["image"], output.parent),
                    "target": row["target"],
                    "polygons": rings,
                }
                rows.write((json.dumps(sample, separators=(",", ":")) + "\n").encode())
                index.write(pack("<Q", rows.tell()))
                counts["kept"] += 1
        if not counts["kept"]:
            raise ValueError(f"No masks passed the SFT filter: {counts}")
        # Link the index first so a visible dataset always has its offsets.
        os.link(offsets, index_path)
        try:
            os.link(data, output)
        except OSError:
            index_path.unlink()
            raise
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Training manifest in JSONL format")
    parser.add_argument("--output", type=Path, required=True, help="Prepared JSONL file")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output)))


if __name__ == "__main__":
    main()
