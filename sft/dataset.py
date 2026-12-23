"""Indexed polygon targets and response-only supervision for Qwen3.5."""

import json
from functools import cached_property
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

from segscale.data import load_image
from segscale.prompts import SYSTEM_PROMPT, user_prompt


class PreparedRows:
    """Access a prepared JSONL without loading every contour into each worker."""

    def __init__(self, path, max_samples=-1):
        self.path = Path(path).resolve()
        self.offsets = np.memmap(str(self.path) + ".idx", dtype="<u8", mode="r")
        if len(self.offsets) < 2 or self.offsets[-1] != self.path.stat().st_size:
            raise ValueError("Data and offset index differ. Run sft.prepare_data again.")
        if max_samples > 0:
            self.offsets = self.offsets[:max_samples + 1]

    @cached_property
    def data(self):
        return np.memmap(self.path, dtype="uint8", mode="r")

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, stop = self.offsets[index:index + 2]
        return json.loads(self.data[start:stop].tobytes())


def messages_for(row, base_dir):
    image = load_image(Path(base_dir) / row["image"])
    answer = json.dumps(row["polygons"], separators=(",", ":"))
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "\n" + user_prompt(row["target"])},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]


def response_span(prompt_ids, full_ids, eos_id, max_length):
    """Return a token-aligned half-open range including the answer's end marker."""
    start = len(prompt_ids)
    if len(full_ids) > max_length:
        raise ValueError(f"Sequence has {len(full_ids)} tokens, exceeding {max_length}. No truncation.")
    if not start or full_ids[:start] != prompt_ids:
        raise ValueError("Generation prompt must exactly match the prefix of the training chat")
    if eos_id not in full_ids[start:] or full_ids[start] == eos_id:
        raise ValueError("Missing assistant response or end marker")
    return start, full_ids.index(eos_id, start) + 1


def position_ids(processor, input_ids, attention, types, grid):
    """Compute Qwen's three vision axes plus the text positions used by verl."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    # Both position helpers need only the spatial merge size, not model weights.
    vision = SimpleNamespace(spatial_merge_size=processor.image_processor.merge_size)
    context = SimpleNamespace(config=SimpleNamespace(vision_config=vision))
    context.get_vision_position_ids = MethodType(Qwen3_5Model.get_vision_position_ids, context)
    spatial, _ = Qwen3_5Model.get_rope_index(
        context, input_ids=input_ids, attention_mask=attention,
        mm_token_type_ids=types, image_grid_thw=grid,
    )
    text = torch.arange(input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    return torch.cat([text.unsqueeze(0), spatial[:, 0].long()], dim=0)


class PolygonDataset:
    """Map-style dataset for the verl SFT trainer's custom dataset interface."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        self.rows = PreparedRows(parquet_files, max_samples)
        self.processor = processor
        self.eos_id = tokenizer.eos_token_id
        self.max_length = config["max_length"]

    def __len__(self):
        return len(self.rows)

    def _encode(self, messages, generation):
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=generation, enable_thinking=False,
            tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={
                "padding": False, "truncation": False, "return_mm_token_type_ids": True,
                "images_kwargs": {"size": {"shortest_edge": 65536, "longest_edge": 1024**2}},
            },
        )

    def __getitem__(self, index):
        import torch

        # The final global batch may contain dummy examples with no supervised tokens.
        padding = index == len(self)
        row = self.rows[0 if padding else index]
        messages = messages_for(row, self.rows.path.parent)
        prompt = self._encode(messages[:-1], True)
        full = self._encode(messages, False)
        ids = full["input_ids"]
        try:
            start, stop = response_span(
                prompt["input_ids"][0].tolist(), ids[0].tolist(), self.eos_id, self.max_length
            )
        except ValueError as error:
            raise ValueError(f"{row['id']}: {error}") from error
        grid, types = full["image_grid_thw"], full["mm_token_type_ids"]
        loss_mask = torch.zeros_like(ids[0])
        if not padding:
            # The trainer applies the causal shift and averages over global response tokens.
            loss_mask[start:stop] = 1
        return {
            "input_ids": ids[0],
            "position_ids": position_ids(self.processor, ids, full["attention_mask"], types, grid),
            "loss_mask": loss_mask,
            "multi_modal_inputs": {"pixel_values": full["pixel_values"], "image_grid_thw": grid},
        }
