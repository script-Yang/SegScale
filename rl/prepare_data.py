"""Sample a balanced set of training prompts without copying images or masks."""

import argparse
from collections import Counter, defaultdict
import heapq
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from segscale.data import iter_training_samples, load_training_masks
from segscale.prompts import SYSTEM_PROMPT, user_prompt


def _target(row):
    """Balance descriptions within modalities without modifying the actual prompt."""
    return row["modality"].casefold(), " ".join(row["target"].casefold().split())


def balanced_sample(path, count=100_000, seed=42):
    """Fill the least represented target first, then uniformly sample within targets.

    Two passes keep at most `count` sample records in memory. An exhausted target
    hands its share to targets with remaining capacity.
    """
    if count < 1:
        raise ValueError("count must be positive")
    capacity = Counter(_target(row) for row in iter_training_samples(path))
    size = sum(capacity.values())
    if count > size:
        raise ValueError(f"Requested {count} prompts from {size} rows. Reduce --count.")
    rng = random.Random(seed)
    heap = [(0, rng.random(), key) for key in sorted(capacity)]
    heapq.heapify(heap)
    quota = Counter()
    for _ in range(count):
        n, tie, key = heapq.heappop(heap)
        quota[key] = n + 1
        if quota[key] < capacity[key]:
            heapq.heappush(heap, (n + 1, tie, key))

    # Reservoir sampling avoids retaining millions of unselected rows.
    selected = defaultdict(list)
    seen = Counter()
    for row in iter_training_samples(path):
        key = _target(row)
        limit = quota[key]
        seen[key] += 1
        if len(selected[key]) < limit:
            selected[key].append(row)
        elif limit:
            index = rng.randrange(seen[key])
            if index < limit:
                selected[key][index] = row
    samples = [row for rows in selected.values() for row in rows]
    rng.shuffle(samples)
    return samples


def training_record(row, index, base_dir):
    """Store only image and prompt in the policy input, with labels for the scorer."""
    label = {
        key: os.path.relpath(row[key], base_dir)
        for key in ("mask", "valid_mask") if row.get(key)
    }
    return {
        "data_source": "segscale",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "<image>\n" + user_prompt(row["target"])},
        ],
        "images": [os.path.relpath(row["image"], base_dir)],
        "reward_model": {"style": "rule", "ground_truth": json.dumps(label)},
        "extra_info": {"index": index, "id": row["id"]},
    }


def resolve_record_paths(record, base_dir):
    """Expand paths in a fresh dataset row before Ray dispatches it to workers."""
    record["images"] = [str(base_dir / image) for image in record["images"]]
    reward = record["reward_model"]
    label = json.loads(reward["ground_truth"])
    for key in ("mask", "valid_mask"):
        if label.get(key):
            label[key] = str(base_dir / label[key])
    reward["ground_truth"] = json.dumps(label)


def prepare(source, output, count=100_000, seed=42):
    output = Path(output).resolve()
    if output.suffix != ".jsonl" or output.exists():
        raise ValueError("Choose a separate .jsonl path that does not already exist")
    samples = balanced_sample(source, count, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with TemporaryDirectory(dir=output.parent) as temp:
        prepared = Path(temp) / "train.jsonl"
        with prepared.open("w", encoding="utf-8") as f:
            for i, row in enumerate(samples):
                pair = (row["image"], _target(row))
                if pair in seen:
                    raise ValueError(f"{row['id']}: duplicate image and target")
                seen.add(pair)
                load_training_masks(row)
                record = training_record(row, i, output.parent)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.link(prepared, output)
    return len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Train-only JSONL manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output .jsonl path")
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    count = prepare(args.input, args.output, args.count, args.seed)
    print(f"Saved {count} training prompts to {args.output.name}")


if __name__ == "__main__":
    main()
