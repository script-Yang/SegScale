"""Generate SegScale predictions from a single image or a JSONL manifest."""

import argparse
from itertools import islice
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from segscale.data import iter_samples, load_image
from segscale.masks import parse_prediction, rasterize
from segscale.prompts import SYSTEM_PROMPT, user_prompt


def messages(image, target):
    """Only the image and target description are passed to the model."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_pil", "image_pil": load_image(image)},
            {"type": "text", "text": "\n" + user_prompt(target)},
        ]},
    ]


def predict(engine, sampling, samples, batch_size):
    """Stream batches so decoded images need not fit in memory all at once."""
    rows = iter(samples)
    while batch := list(islice(rows, batch_size)):
        requests = [messages(row["image"], row["target"]) for row in batch]
        results = engine.chat(
            requests, sampling_params=sampling, use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        for row, result in zip(batch, results, strict=True):
            output = result.outputs[0]
            yield {
                "id": row["id"],
                "prediction": output.text,
                "truncated": output.finish_reason == "length",
                "finish_reason": output.finish_reason,
            }


def save_image_outputs(image_path, rings, paths):
    polygons, mask_path, overlay_path = paths
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
    foreground = rasterize(rings, *rgb.size)
    mask = foreground.astype(np.uint8) * 255
    overlay = np.array(rgb)
    overlay[foreground] = 0.65 * overlay[foreground] + 0.35 * np.array([0, 210, 168])
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 240, 190), max(1, max(rgb.size) // 512))

    with polygons.open("x", encoding="utf-8") as f:
        f.write(json.dumps(rings) + "\n")
    for path, array in ((mask_path, mask), (overlay_path, overlay)):
        with path.open("xb") as f:
            Image.fromarray(array).save(f, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local checkpoint or model identifier")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--input", type=Path, help="JSONL manifest")
    parser.add_argument("--target", help="Target description for a single image")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=36864, help="Combined prompt and response limit")
    parser.add_argument("--max-tokens", type=int, default=32768, help="Maximum generated tokens")
    parser.add_argument("--enforce-eager", action="store_true", help="Skip CUDA graph capture")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--gdn-prefill-backend", choices=["flashinfer", "triton", "cutedsl"])
    args = parser.parse_args()
    if args.batch_size < 1 or args.tensor_parallel_size < 1:
        parser.error("Batch size and tensor parallel size must be positive")
    image_paths = ()
    if args.image:
        if not args.target or not args.target.strip():
            parser.error("--image requires a nonempty --target")
        image_paths = (args.output / "polygons.json", args.output / "mask.png", args.output / "overlay.png")
        samples = [{"id": args.image.stem, "image": args.image, "target": args.target}]
    else:
        if args.target is not None:
            parser.error("Provide targets in the input manifest when using --input")
        samples = iter_samples(args.input, require_mask=False)

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "predictions.jsonl"
    for dest in (path, *image_paths):
        if dest.exists():
            parser.error(f"{dest.name} already exists. Choose a new output directory")

    from vllm import LLM, SamplingParams

    engine = LLM(
        model=args.model, max_model_len=args.max_model_len, tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_prefill_backend=args.gdn_prefill_backend,
        limit_mm_per_prompt={"image": 1}, seed=42, enforce_eager=args.enforce_eager,
    )
    sampling = SamplingParams(
        temperature=0, top_p=1.0, max_tokens=args.max_tokens, stop_token_ids=[248044, 248046],
    )
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for row in predict(engine, sampling, samples, args.batch_size):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
            if args.image:
                if row["finish_reason"] != "stop":
                    raise SystemExit(f"Incomplete prediction. Raw response saved in {path.name}")
                try:
                    rings = parse_prediction(row["prediction"])
                except ValueError as exc:
                    raise SystemExit(f"Invalid polygons. Raw response saved in {path.name}") from exc
                save_image_outputs(args.image, rings, image_paths)
    if not count:
        raise SystemExit("The input manifest is empty")
    print(f"Wrote {count} prediction(s) to {path.name}")


if __name__ == "__main__":
    main()
