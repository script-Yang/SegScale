"""Validate a SegScale GRPO run and launch the pinned verl trainer."""

import argparse
import json
import os
from pathlib import Path
import sys

import yaml


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def build_config(data, model, output, config=DEFAULT_CONFIG):
    """Resolve input paths and verify the batch and context budgets on CPU."""
    data = Path(data).resolve()
    with data.open(encoding="utf-8") as stream:
        lines = (line for line in stream if line.strip())
        first = next(lines, None)
        if not first:
            raise ValueError("Empty GRPO training set")
        if json.loads(first).get("data_source") != "segscale":
            raise ValueError("Expected output from python -m rl.prepare_data")
        rows = 1 + sum(1 for _ in lines)
    recipe = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    dataset, trainer = recipe["data"], recipe["trainer"]
    if "NNODES" in os.environ:
        trainer["nnodes"] = int(os.environ["NNODES"])
    policy = recipe["actor_rollout_ref"]
    actor, rollout = policy["actor"], policy["rollout"]
    limit = dataset.get("train_max_samples", -1)
    if limit > 0:
        rows = min(rows, limit)
    batch = dataset["train_batch_size"]
    group = rollout["n"]
    workers = rollout["agent"]["num_workers"]
    if group < 2:
        raise ValueError("GRPO requires at least two responses per prompt")
    # verl distributes all responses in a batch before padding the final update.
    if workers < 1 or any(size * group % workers for size in (min(rows, batch), rows % batch)):
        raise ValueError("Each rollout batch must divide evenly across workers")
    tokens = dataset["max_prompt_length"] + dataset["max_response_length"]
    if tokens > min(rollout["max_model_len"], actor["ppo_max_token_len_per_gpu"]):
        raise ValueError("Insufficient context or actor token budget")
    if not trainer["balance_batch"] or trainer["val_before_train"] or trainer["test_freq"] > 0:
        raise ValueError("The train-only adapter requires batch balancing and disabled validation")
    dataset["train_files"] = [str(data)]
    path = Path(model).expanduser()
    policy["model"]["path"] = str(path.resolve()) if path.exists() else str(model)
    trainer["default_local_dir"] = str(Path(output).resolve())
    if trainer.get("total_training_steps") is None:
        trainer["total_training_steps"] = (rows + batch - 1) // batch * trainer["total_epochs"]
    return recipe


def compose_config(recipe, config_dir):
    """Merge this recipe with the defaults shipped with verl."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        defaults = compose(config_name="ppo_trainer")
    # Leave strict key checking enabled outside the extensible kwargs.
    for section in (
        defaults.actor_rollout_ref.rollout.engine_kwargs.vllm,
        defaults.actor_rollout_ref.model.override_config,
        defaults.data.apply_chat_template_kwargs,
        defaults.ray_kwargs.ray_init.runtime_env,
    ):
        OmegaConf.set_struct(section, False)
    runtime = defaults.ray_kwargs.ray_init.runtime_env
    runtime.py_executable = sys.executable
    runtime.env_vars = {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    config = OmegaConf.merge(defaults, recipe)
    OmegaConf.resolve(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Final SFT checkpoint in Hugging Face format")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Check the training data and print the update count")
    args = parser.parse_args()
    recipe = build_config(args.data, args.model, args.output, args.config)
    if args.dry_run:
        trainer = recipe["trainer"]
        batch = recipe["data"]["train_batch_size"]
        group = recipe["actor_rollout_ref"]["rollout"]["n"]
        print(f"GPUs: {trainer['nnodes']} x {trainer['n_gpus_per_node']}, "
              f"updates: {trainer['total_training_steps']}, prompts per batch: {batch}, "
              f"responses per prompt: {group}")
        return
    if any(args.output.glob("global_step_*")):
        parser.error("This output directory already contains checkpoints")

    import verl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.config import validate_config
    from rl.verl_adapter import SegScaleRunner

    config = compose_config(recipe, Path(verl.__file__).parent / "trainer/config")
    validate_config(config, use_reference_policy=True, use_critic=False)
    run_ppo(config, task_runner_class=SegScaleRunner)


if __name__ == "__main__":
    main()
