"""Full-parameter SegScale SFT with verl's FSDP2 trainer."""

import argparse
from importlib.util import find_spec
import math
import os
from pathlib import Path

import numpy as np
import yaml

from sft.dataset import PreparedRows


class EpochSampler:
    """Shard one permutation across ranks and mark final-batch padding explicitly."""

    def __init__(self, size, rank, world, batch, seed):
        self.size, self.rank, self.world = size, rank, world
        self.padded_size = math.ceil(size / batch) * batch
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.padded_size // self.world

    def __iter__(self):
        order = np.random.default_rng(self.seed + self.epoch).permutation(self.size)
        for index in range(self.rank, self.padded_size, self.world):
            yield int(order[index]) if index < self.size else self.size


def settings(args, world, local_world):
    recipe = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = recipe["data"]
    batch = data["train_batch_size"]
    if batch < 1 or batch % world:
        raise ValueError("Global batch must be divisible by WORLD_SIZE")
    if not data["use_dynamic_bsz"]:
        micro = data["micro_batch_size_per_gpu"]
        if micro < 1 or (batch // world) % micro:
            raise ValueError("Per-GPU batch must be divisible by micro_batch_size_per_gpu")
    elif data["max_token_len_per_gpu"] < data["max_length"]:
        raise ValueError("The token budget must accommodate one full sequence")
    shard = min(local_world, recipe["engine"]["fsdp_size"])
    if shard <= 0 or local_world % shard:
        raise ValueError("The FSDP group size must divide the GPUs on each node")
    recipe["engine"]["fsdp_size"] = shard
    data["train_files"] = str(args.data)
    recipe["trainer"].update(
        default_local_dir=str(args.output), nnodes=world // local_world,
        n_gpus_per_node=local_world,
    )
    if args.model:
        recipe["model"]["path"] = os.path.expanduser(args.model)
    return recipe


def compose_config(recipe):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = Path(find_spec("verl").origin).parent / "trainer" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        defaults = compose(config_name="sft_trainer_engine")
    OmegaConf.set_struct(defaults.model.override_config, False)
    return OmegaConf.merge(defaults, recipe)


def train(recipe):
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.trainer.sft_trainer import SFTTrainer
    from verl.utils.dataset.dataset_utils import SFTTensorCollator
    from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group

    class Trainer(SFTTrainer):
        def _build_dataloader(self):
            # The default sampler drops incomplete batches. A masked tail lets
            # every real annotation contribute exactly once to the epoch.
            world = self.engine.get_data_parallel_size()
            rank = self.engine.get_data_parallel_rank()
            self.global_batch_size = self.config.data.train_batch_size
            self.train_batch_size_per_dp = self.global_batch_size // world
            self.train_sampler = EpochSampler(
                len(self.train_dataset), rank, world, self.global_batch_size, self.config.trainer.seed
            )
            self.train_dataloader = StatefulDataLoader(
                self.train_dataset, batch_size=self.train_batch_size_per_dp,
                sampler=self.train_sampler, collate_fn=SFTTensorCollator("no_padding"),
                num_workers=self.config.data.num_workers,
            )
            self.val_dataloader = None

    config = compose_config(recipe)
    initialize_global_process_group()
    try:
        trainer = Trainer(config)
        if config.model.use_remove_padding and not trainer.engine.pass_packed_cu_seqlens:
            raise RuntimeError("Packed Qwen3.5 training requires explicit sequence boundaries")
        trainer.fit()
    finally:
        destroy_global_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data", type=Path, required=True, help="Prepared SFT JSONL")
    parser.add_argument("--model", help="Model ID or local directory, defaults to config.yaml")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint directory")
    parser.add_argument("--dry-run", action="store_true", help="Check paths and batch sizes on CPU")
    args = parser.parse_args()
    # Schedulers may set WORLD_SIZE before torchrun has launched any workers.
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    world = int(os.environ["WORLD_SIZE"]) if "LOCAL_WORLD_SIZE" in os.environ else 1
    recipe = settings(args, world, local_world)
    if args.dry_run:
        data = recipe["data"]
        count = len(PreparedRows(args.data, data.get("train_max_samples", -1)))
        batch = data["train_batch_size"]
        steps = math.ceil(count / batch)
        trainer = recipe["trainer"]
        updates = trainer.get("total_training_steps") or steps * trainer["total_epochs"]
        print(f"examples={count} steps_per_epoch={steps} world_size={world} updates={updates} "
              f"global_batch={batch} max_length={data['max_length']} lr={recipe['optim']['lr']}")
        return
    if "LOCAL_RANK" not in os.environ:
        parser.error("Launch training with sft/train.sh or torchrun")
    if any(args.output.glob("global_step_*")):
        parser.error("This output directory already contains checkpoints")
    train(recipe)


if __name__ == "__main__":
    main()
