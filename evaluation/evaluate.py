"""Score offline predictions using the SegScale benchmark protocol."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import fmean

from segscale.data import iter_samples, load_mask
from segscale.metrics import score_prediction


@dataclass
class Totals:
    pairs: int = 0
    invalid: int = 0
    truncated: int = 0
    dice: float = 0.0
    iou: float = 0.0

    def add(self, score):
        self.pairs += 1
        self.invalid += int(not score["valid"])
        self.truncated += int(score["truncated"])
        self.dice += score["dice"]
        self.iou += score["iou"]

    def summary(self):
        return {
            "pairs": self.pairs,
            "invalid": self.invalid,
            "truncated": self.truncated,
            "truncation_rate": 100 * self.truncated / self.pairs,
            "dice": 100 * self.dice / self.pairs,
            "iou": 100 * self.iou / self.pairs,
        }


def macro_average(groups):
    """Give each subset equal weight, regardless of its sample count."""
    return {
        "subsets": len(groups),
        **{key: sum(g[key] for g in groups) for key in ("pairs", "invalid", "truncated")},
        **{key: fmean(g[key] for g in groups) for key in ("dice", "iou", "truncation_rate")},
    }


def prediction_index(stream):
    """Keep byte offsets instead of all the generated polygon sequences."""
    offsets = {}
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            return offsets
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("Each prediction needs a nonempty string id")
        if row["id"] in offsets:
            raise ValueError(f"Duplicate prediction id: {row['id']}")
        if not isinstance(row.get("prediction"), str) or not isinstance(row.get("truncated"), bool):
            raise ValueError(f"Expected prediction text and a boolean truncated flag: {row['id']}")
        offsets[row["id"]] = position


def evaluate(manifest, predictions):
    groups = defaultdict(Totals)
    with Path(predictions).open("rb") as stream:
        offsets = prediction_index(stream)
        for sample in iter_samples(manifest):
            key = sample["id"]
            if key not in offsets:
                raise ValueError(f"Missing prediction or repeated manifest id: {key}")
            stream.seek(offsets.pop(key))
            record = json.loads(stream.readline())
            finish = record.get("finish_reason", "stop")
            valid_region = load_mask(sample["valid_mask"]) if sample.get("valid_mask") else None
            score = score_prediction(
                record["prediction"] if finish == "stop" else "",
                load_mask(sample["mask"]), valid_region,
                truncated=record["truncated"] or finish == "length",
            )
            groups[(sample["modality"], sample["dataset"])].add(score)
        if offsets:
            raise ValueError(f"Unexpected prediction id: {next(iter(offsets))}")
    if not groups:
        raise ValueError("Cannot score an empty manifest")

    subsets = []
    modalities = defaultdict(list)
    for (modality, dataset), totals in sorted(groups.items()):
        subset = {"modality": modality, "dataset": dataset, **totals.summary()}
        subsets.append(subset)
        modalities[modality].append(subset)
    return {
        "units": "percent",
        "overall": macro_average(subsets),
        "by_modality": {name: macro_average(rows) for name, rows in modalities.items()},
        "by_dataset": subsets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Annotated JSONL manifest")
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Metrics JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output file")
    report = evaluate(args.input, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
