<h1 align="center">SegScale: Exploring Scaling Laws<br>for Generalizable Medical Image Segmentation</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.39464"><img src="https://img.shields.io/badge/arXiv-2612.39464-b31b1b" alt="arXiv:2612.39464"></a>
  <a href="https://huggingface.co/yscript/SegScale"><img src="https://img.shields.io/badge/Hugging_Face-SegScale-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="SegScale on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code_License-Apache_2.0-2e8540" alt="Code license: Apache 2.0"></a>
  <a href="requirements-gpu.txt"><img src="https://img.shields.io/badge/PyTorch-2.11.0-ee4c2c" alt="PyTorch 2.11.0"></a>
  <a href="#vllm-inference"><img src="https://img.shields.io/badge/vLLM-0.24.0-1675b6" alt="vLLM 0.24.0"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> &nbsp;·&nbsp; <a href="#vllm-inference">Inference</a> &nbsp;·&nbsp; <a href="#data-format">Data Format</a> &nbsp;·&nbsp; <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp; <a href="#training">Training</a> &nbsp;·&nbsp; <a href="#citation">Citation</a> &nbsp;·&nbsp; <a href="#acknowledgements">Acknowledgements</a>
</p>

<details>
<summary><strong>Abstract</strong></summary>

Medical image segmentation involves outlining structures across diverse imaging modalities and organs. Existing approaches often rely on task-specific networks or dedicated mask decoders to predict whether each pixel belongs to the target. We found that tracing a boundary one point at a time naturally aligns with the autoregressive generation of large language models. We developed SegScale, a vision–language model that takes an image and a text prompt as input and generates the target's boundary coordinates directly as text. Training and evaluation spanned 270 datasets across 12 imaging modalities. During the training stage, we used 3.62 million images with 16.15 million annotations drawn from 246 datasets after filtering and deduplication. We tested SegScale on 774,619 image–target pairs from 34 public subsets, 77 internal subsets and 24 external datasets. Our results suggest that larger models and more training data improve segmentation performance. We improved mask overlap through reinforcement learning and visualised how the model's attention shifted as it traced each boundary. SegScale demonstrated strong segmentation performance across all three benchmarks. By framing segmentation as next-token prediction, SegScale offers a simple and effective way to make segmentation a native capability of vision–language models, enabling it to benefit directly from advances in training, post-training and inference within the rapidly evolving large language model ecosystem.

</details>

<p align="center">
  <a href="assets/segscale-overview.png"><img src="assets/segscale-overview.png" width="100%" alt="SegScale overview showing anatomical targets, training annotations across 12 imaging modalities, mask-to-polygon conversion, SFT, GRPO and Dice scores by modality."></a>
</p>
<p align="center"><sub><strong>Figure 1.</strong> SegScale data, training and segmentation performance.</sub></p>

## Installation

Run commands from the repository root with Python 3.12. Choose the installation for your task.

**Inference** — Install [vLLM](#vllm-inference) with the [base dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt vllm==0.24.0
```

**CPU only** — For data preparation and offline scoring, run `python -m pip install -r requirements.txt`.

**Training** — On each Linux node with CUDA Toolkit 13.0, install PyTorch before building FlashAttention, then install the remaining [training dependencies](requirements-gpu.txt).

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install "setuptools<82" wheel packaging psutil ninja
python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip install -r requirements-gpu.txt
```

## vLLM Inference

> [!IMPORTANT]
> SegScale requires **1024 × 1024 RGB** inputs. The [shared image loader](segscale/data.py) resizes images automatically using bicubic interpolation without cropping or padding. Using a different resolution can substantially reduce segmentation accuracy.

Set `MODEL` to a [SegScale checkpoint](#training) in Hugging Face format. Choose a fresh output directory for each run.

```bash
export MODEL=models/segscale
```

### Single image

```bash
python -m evaluation.inference --model "$MODEL" \
  --image data/images/001.png --target "liver" --output outputs/single
```

[Single-image inference](evaluation/inference.py) saves `overlay.png`, `mask.png`, `polygons.json` and `predictions.jsonl` in `outputs/single/`.

### Batch inference

Use a [JSONL manifest](#data-format) to generate predictions for multiple image–target pairs. For predictions and scores in one run, skip to [Evaluation](#evaluation).

```bash
python -m evaluation.inference --model "$MODEL" \
  --input data/test.jsonl --batch-size 8 --output outputs/predict
```

[Inference](evaluation/inference.py) uses greedy decoding with thinking disabled. The RL default allows 36,864 tokens in total and up to 32,768 generated tokens. For SFT evaluation, add `--max-model-len 32768`. To split a model across eight GPUs, add `--tensor-parallel-size 8`.

## Data Format

Use one row per image–target pair in `data/train.jsonl` or `data/test.jsonl`. The [loader](segscale/data.py) resolves paths relative to the manifest. Data preparation and scoring require new output files.

```json
{"id":"001","image":"images/001.png","mask":"masks/001.png","target":"liver","dataset":"study-a","modality":"CT"}
```

- **IDs** — Give each pair a unique `id`. The default is the one-based line number for JSONL input or the filename stem for a single image.
- **Masks** — Keep binary masks (0/1 or 0/255) at the original image size. Inference can omit `mask`.
- **Partial labels** — For GRPO and evaluation, an optional binary `valid_mask` must mark at least one annotated pixel. SFT requires a fully annotated mask.
- **Splits** — Deduplicate images before splitting by case. Keep separate rows for different targets in the same image. If training rows include `split`, set it to `train`.

## Evaluation

**From a checkpoint.** With [`MODEL` set](#vllm-inference), run [inference and scoring](evaluation/evaluate.sh) together. The script writes `predictions.jsonl` and `metrics.json` to `outputs/test/`.

```bash
bash evaluation/evaluate.sh "$MODEL" data/test.jsonl outputs/test
```

**From saved predictions.** To reuse the [batch output](#batch-inference), score it on CPU. Each row needs the matching `id` (string), `prediction` (generated text) and `truncated` (boolean).

```bash
python -m evaluation.evaluate --input data/test.jsonl \
  --predictions outputs/predict/predictions.jsonl --output outputs/predict/metrics.json
```

Run each benchmark separately. The [evaluator](evaluation/evaluate.py) averages Dice, IoU and truncation rate within each `(modality, dataset)` group, then gives every group equal weight. Use a distinct group for each subset. Malformed or truncated predictions score 0%. A valid empty prediction against an empty reference scores 100%.

## Training

[SFT](#supervised-fine-tuning) and [GRPO](#reinforcement-learning) default to **one node with 8 GPUs**. The [multi-node commands](#multi-node-training) use the same global batch sizes and learning rates.

### Supervised Fine-Tuning

The [SFT recipe](sft/config.yaml) uses a global batch of 192 and supervises response tokens through the end marker. Data preparation keeps nonempty masks whose [polygon targets](segscale/polygon.py) reconstruct with IoU ≥ 0.95.

```bash
python -m sft.prepare_data --input data/train.jsonl --output outputs/sft.jsonl
bash sft/train.sh --model Qwen/Qwen3.5-9B --data outputs/sft.jsonl --output outputs/sft
```

Keep the generated `.idx` beside the JSONL. For a run with only one global batch, set `optim.lr_warmup_steps` to `0` in the [SFT config](sft/config.yaml).

### Reinforcement Learning

[GRPO](rl/config.yaml) starts Ray locally and loads the final SFT checkpoint. For smaller datasets, pass `--count N` to the [sampler](rl/prepare_data.py), with `N` no larger than the number of training pairs.

```bash
python -m rl.prepare_data --input data/train.jsonl --output outputs/rl.jsonl
SFT_STEP=$(cat outputs/sft/latest_checkpointed_iteration.txt)
RAY_ADDRESS=local bash rl/train.sh \
  --model "outputs/sft/global_step_${SFT_STEP}/huggingface" \
  --data outputs/rl.jsonl --output outputs/rl
```

Each update uses up to 96 prompts with eight vLLM responses per prompt (TP=4), scored by [mask IoU](rl/reward.py). The RL export is `outputs/rl/global_step_<N>/actor/huggingface/`.

### Multi-Node Training

<details>
<summary><strong>Paper setup · 3 nodes × 8 NVIDIA B200 GPUs</strong></summary>

Use identical code and environment paths on all nodes and share the data and checkpoints. Run both `prepare_data` commands once on node 0, then use the launchers below for FSDP2 hybrid sharding.

**SFT on all three nodes.** Set `HEAD_IP` to the private IP of node 0 and choose a unique rank for each node.

```bash
export HEAD_IP="<node-0-ip>"
export NODE_RANK=0  # 0 on the head, 1 or 2 on the workers
NNODES=3 MASTER_ADDR="$HEAD_IP" bash sft/train.sh \
  --model Qwen/Qwen3.5-9B --data outputs/sft.jsonl --output outputs/sft
```

**Ray for RL.** After SFT, create a [Ray token](https://docs.ray.io/en/latest/ray-security/token-auth.html) and start the head on **node 0** within a trusted network.

```bash
export RAY_AUTH_MODE=token
(umask 077 && ray get-auth-token --generate > /dev/null)
ray start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=8
```

If home directories are separate, securely copy `~/.ray/auth_token` from the head to each worker. Run on **nodes 1 and 2**.

```bash
export RAY_AUTH_MODE=token
ray start --address="$HEAD_IP:6379" --num-gpus=8
```

**GRPO on node 0 only.** Check that Ray reports 3 active nodes and 24 GPUs before launching training.

```bash
ray status --address="$HEAD_IP:6379"
```

```bash
SFT_STEP=$(cat outputs/sft/latest_checkpointed_iteration.txt)
NNODES=3 RAY_ADDRESS="$HEAD_IP:6379" bash rl/train.sh \
  --model "outputs/sft/global_step_${SFT_STEP}/huggingface" \
  --data outputs/rl.jsonl --output outputs/rl
```

</details>

## Citation

```bibtex
@misc{yang2026segscale,
  title         = {{SegScale}: Exploring Scaling Laws for Generalizable Medical Image Segmentation},
  author        = {Yang, Sicheng and Wang, Hongqiu and Zhou, Haipeng and Song, Fei and
                   Xu, Jiashu and Tang, Rui and Bai, Long and Yang, Guang and
                   Navab, Nassir and Guo, Yike and Zhu, Lei},
  year          = {2026},
  eprint        = {2612.39464},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.39464}
}
```

## Acknowledgements

We thank the teams behind [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [verl](https://github.com/verl-project/verl) and [vLLM](https://github.com/vllm-project/vllm), and the researchers who curated and shared the medical imaging datasets used in this work.

Figure 1a adapts the DBCLS illustration [*Human anatomy skeleton and organs*](https://doi.org/10.7875/togopic.2024.039) and icons from [TogoTV](https://togotv.dbcls.jp/en/) and [Bioicons](https://bioicons.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), along with [Servier Medical Art](https://smart.servier.com/) icons from [Bioicons](https://github.com/duerrsimon/bioicons/tree/main/static/icons/cc-by-3.0/Human_physiology/Servier) ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). We repositioned the limbs, resized and overlaid the organs, mirrored one kidney, and added labels and markers.
