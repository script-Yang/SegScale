"""Adapters for the verl 0.9.1 Ray trainer, rollout and reward interfaces."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from verl import DataProto
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.trainer.main_ppo_v0 import BaseTaskRunner
from verl.trainer.ppo import ray_trainer
from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.workers.utils.padding import left_right_2_no_padding

from rl.prepare_data import resolve_record_paths
from segscale.data import load_image


class SegScaleDataset(RLHFDataset):
    def _build_messages(self, example, key):
        # Use the source manifest directory, even when verl caches the JSONL.
        resolve_record_paths(example, Path(self.original_data_files[0]).parent)
        return super()._build_messages(example, key)

    @classmethod
    def _process_multi_modal_info(cls, messages, image_patch_size, config):
        images = [
            load_image(part["image"])
            for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part["type"] == "image"
        ]
        if len(images) != 1:
            raise ValueError("Each SegScale prompt must contain one image")
        return images, None, None


class SegScaleRewardManager(NaiveRewardManager):
    """Treat a final stop token as completion even at the response limit."""

    async def run_single(self, data):
        item = data[-1]
        responses = item.batch["responses"]
        length = int(item.batch["attention_mask"][-responses.shape[-1]:].sum().item())
        extra = dict(item.non_tensor_batch.get("extra_info") or {})
        ids = responses[:length].tolist()

        def score():
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            for stop in ("<|im_end|>", "<|endoftext|>"):
                if text.endswith(stop):
                    text = text[:-len(stop)]
                    break
            else:
                if length >= self.config.actor_rollout_ref.rollout.response_length:
                    extra["truncated"] = True
            return self.compute_score(
                data_source=item.non_tensor_batch["data_source"],
                solution_str=text,
                ground_truth=item.non_tensor_batch["reward_model"]["ground_truth"],
                extra_info=extra,
            )

        result = await self.loop.run_in_executor(None, score)
        return {"reward_score": result["score"], "reward_extra_info": result}


def pack_multimodal_batch(batch):
    """Pack all four Qwen position channels along the same token axis as input_ids."""
    positions = batch["position_ids"]
    # verl 0.9.1 infers a ragged channel axis when responses have equal length.
    batch["position_ids"] = positions[:, 0]
    packed = left_right_2_no_padding(batch)
    values = positions.transpose(1, 2)[packed["attention_mask"].bool()]
    packed["position_ids"] = torch.nested.nested_tensor_from_jagged(
        values.T.contiguous(), offsets=packed["input_ids"].offsets(), jagged_dim=2,
    )
    return packed


class SegScaleTrainer(ray_trainer.RayPPOTrainer):
    """Use every training prompt once and avoid a dummy validation dataset."""

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        data = self.config.data
        self.train_dataset = train_dataset
        self.val_dataset = self.val_dataloader = None
        self.train_dataloader = StatefulDataLoader(
            train_dataset, batch_size=data.train_batch_size, sampler=train_sampler,
            collate_fn=collate_fn, num_workers=data.dataloader_num_workers, drop_last=False,
        )
        self.total_training_steps = self.config.trainer.total_training_steps
        self.config.actor_rollout_ref.actor.optim.total_training_steps = self.total_training_steps

    def _balance_batch(self, batch, metrics, **kwargs):
        # Pad the final batch after generation and exclude padding from the loss.
        group = self.config.actor_rollout_ref.rollout.n
        missing = self.config.data.train_batch_size * group - len(batch)
        if missing < 0 or missing % group:
            raise ValueError("Incomplete rollout group")
        metrics["training/prompts"] = len(batch) // group
        # The engine's generic statistics include the padding below. Report
        # SegScale's IoU curve over only the responses that were generated.
        if "rm_scores" in batch.batch:
            scores = batch.batch["rm_scores"].sum(dim=-1)
            metrics["training/mean_iou_reward"] = scores.float().mean().item()
        if missing:
            pad = batch.select_idxs(np.arange(missing) % len(batch))
            pad.non_tensor_batch["uid"] = np.array(
                [f"padding-{i // group}" for i in range(missing)], dtype=object
            )
            for name in ("response_mask", "loss_mask", "rm_scores"):
                if name in pad.batch:
                    pad.batch[name].zero_()
            full = DataProto.concat([batch, pad])
            batch.batch, batch.non_tensor_batch = full.batch, full.non_tensor_batch
        return super()._balance_batch(batch, metrics, **kwargs)


@ray.remote
class SegScaleRunner(BaseTaskRunner):
    def run(self, config):
        _, group_cls = self.add_actor_rollout_worker(config)
        self.add_reward_model_resource_pool(config)
        model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        dataset = create_rl_dataset(
            config.data.train_files, config.data, model.tokenizer, model.processor,
            max_samples=config.data.train_max_samples,
        )
        trainer = SegScaleTrainer(
            config=config,
            tokenizer=model.tokenizer,
            processor=model.processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=self.init_resource_pool_mgr(config),
            ray_worker_group_cls=group_cls,
            train_dataset=dataset,
            train_sampler=create_rl_sampler(config.data, dataset),
            collate_fn=collate_fn,
        )
        trainer.init_workers()
        with patch.object(ray_trainer, "left_right_2_no_padding", pack_multimodal_batch):
            trainer.fit()
