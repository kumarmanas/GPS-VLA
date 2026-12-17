<h1 align="center">🧭 GPS-VLA 🧭</h1>

<h3 align="center">Grounded Perceptual and Symbolic Memory for Vision-Language-Action Models</h3>

<p align="center">
Kumar Manas, Sanjay Haresh, Pankhuri Vanjani, Zhuoyue Li, Rudolf Lioutikov, Georgia Chalvatzaki
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.14078-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.14078)
[![Project page](https://img.shields.io/badge/Project-Page-1f6feb)](https://kumarmanas.github.io/GPS-VLA/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20Data-FFD21E)](https://huggingface.co/manasmishra/GPS-VLA)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

</div>

<div align="center">
<img src="assets/readme/demo.gif" alt="GPS-VLA on three real-robot memory tasks (Plant, Pot Timer, Sponge) and on RoboMME InsertPeg in simulation" width="85%"/>

**GPS-VLA on memory tasks**, sped up. Real robot (Franka): *Plant* needs counting, *Pot Timer* needs timing,
*Sponge* needs spatial recall. Simulation: RoboMME *InsertPeg*. More videos on the
[project page](https://kumarmanas.github.io/GPS-VLA/).
</div>

🔗 Quick Links
---------------

[🧠 Overview](#-overview) |
[✨ Highlights](#-highlights) |
[🧩 Architecture](#-architecture) |
[📊 Results](#-results-on-robomme) |
[💾 Pretrained Models](#-pretrained-models) |
[🔧 Setup](#-setup) |
[📦 Data](#-data-and-pretrained-weights) |
[🚀 Training](#-training) |
[🧪 Evaluation](#-evaluation) |
[🌱 Generated Data](#-generated-data) |
[📄 Citation](#-citation)

📰 News
--------

* **[2026-12]** Code release: training, evaluation and the data pipeline for RoboMME.
* **[2026-12]** Checkpoints, token compressor, symbolic records and generated data on
  [Hugging Face](https://huggingface.co/manasmishra/GPS-VLA).
* **[2026-12]** Preprint on arXiv: [arXiv:2612.14078](https://arxiv.org/abs/2612.14078).

📝 TODO
--------

- [x] arXiv preprint ([arXiv:2612.14078](https://arxiv.org/abs/2612.14078))
- [x] Pretrained models and generated data ([Hugging Face](https://huggingface.co/manasmishra/GPS-VLA))
- [x] RoboMME training and evaluation code
- [x] RoboMME-Plus zero-shot evaluation (`BENCHMARK=plus`, see [Evaluation](#-evaluation))
- [x] RoboMME OOD split zero-shot evaluation (`SPLIT=ood_test`, see [Evaluation](#-evaluation))
- [ ] LIBERO-Mem training and evaluation code, with checkpoints
- [ ] LIBERO training and evaluation code, with checkpoints

🧠 Overview
------------

Long-horizon tasks ask memory for two different things. Some need the exact look of the past: the path shown
in a video, the pose of an object before it moved. Others need facts that stop being visible: which container
hides the green cube, how many times a button was pressed, which step comes next.

Frames keep the details but do not say what has been done. Records keep the facts but are lossy by design: a
record says "inside container 2", not how the cube looked. GPS-VLA is a π0.5 policy that carries both, built
from the same observations.

<div align="center">
<a href="assets/readme/teaser.png"><img src="assets/readme/teaser.png" alt="Each task needs a different memory; with both memories GPS-VLA reaches 94% on each" width="95%"/></a>

*Each task needs a different memory. In "which cup hides green", only the records know where the cube went.
In "repeat the video's path", the path exists only in the frames. Bottom row: success on every benchmark
against π0.5 without memory.*
</div>

This repository contains the RoboMME code of GPS-VLA: training, evaluation, and the data pipeline.

✨ Highlights
--------------

* **🥇 RoboMME: 86.0%** with generated data and **77.7%** on the benchmark's 1,600 demonstrations only
  (16 tasks, 3 evaluation seeds), against 17.9% for π0.5 without memory.
* **🧱 LIBERO-Mem: 66.8%** on unseen initial states, against 36.5% for π0.5 without memory.
* **🌪 RoboMME-Plus: 4.3%** zero-shot under scene shifts, the highest of the compared methods (best prior 2.9%).
* **🦾 Real robot: 75.0%** full-task success on three Franka tasks (counting, timing, spatial recall),
  45 of 60 rollouts, against 8.3% for π0.5 without memory.
* **🎯 No cost on tasks that need no memory:** 97.5% on LIBERO (π0.5 base: 96.9%).
* **🔬 The two memories fail on different tasks.** Perceptual only / symbolic only / both: 27 / 81 / 94% on
  "which cup hides green" and 88 / 15 / 94% on "repeat the video's path".

🧩 Architecture
----------------

<div align="center">
<a href="assets/readme/architecture.png"><img src="assets/readme/architecture.png" alt="GPS-VLA architecture: symbolic memory in the VLM prefix, perceptual memory modulating the action expert, goal-cell head for training" width="95%"/></a>
</div>

1. **Perceptual memory.** 128 past frames, 4 learned tokens per frame, each stamped with absolute time and
   recency. The memory modulates the action expert.
2. **Symbolic memory.** Up to 64 records (goals, beliefs, events, groundings) written from observations by a
   rule-based writer. A record names its entities, a relation, a state and a cell of a 32 × 32 image grid.
   A small transformer, the Reader, turns each record into one token of the language prefix.
3. **Goal-cell loss.** A training-only head on the action expert predicts the image patch of the current goal
   record. It ties the records to the actions.

📊 Results on RoboMME
----------------------

Test split, 16 tasks × 50 episodes, 3 evaluation seeds (7, 17, 27), success rate in %.

| Config | Training data | Counting | Permanence | Reference | Imitation | Average |
|---|---|---|---|---|---|---|
| `gps_vla` | benchmark demonstrations + generated data (2.2×) | 90.2 | 94.7 | 80.8 | 78.2 | **86.0 ± 0.1** |
| `gps_vla_1x` | benchmark demonstrations only | 85.4 | 92.0 | 81.7 | 51.8 | **77.7 ± 0.3** |

**Other benchmarks.** RoboMME is the main test. We also evaluate on three more:

| Benchmark | What it tests | GPS-VLA | Comparison |
|---|---|---|---|
| **LIBERO-Mem** | object-centric partial observability, 10 tasks × 20 episodes, unseen initial states | **66.8** | 36.5 (π0.5 without memory) |
| **RoboMME-Plus** | zero-shot shifts of RoboMME, 16 tasks × 50 episodes | **4.3** | 2.9 (best prior, PonderPounce) |
| **LIBERO** | tasks that need no memory, 4 suites | **97.5** | 96.9 (π0.5 base) |

*Why RoboMME-Plus.* A memory policy can score well on RoboMME by fitting its scenes. RoboMME-Plus changes
the scenes without retraining: more objects, moving objects, tighter timing, occluders and fewer retries. We
run the RoboMME checkpoint on it zero-shot to see how much of the memory carries over. Every policy fails
almost always; GPS-VLA degrades least, but no method transfers reliably.

The code in this repository covers RoboMME and RoboMME-Plus. LIBERO-Mem and LIBERO are on the
[TODO list](#-todo).

💾 Pretrained Models
---------------------

The checkpoints are on [Hugging Face](https://huggingface.co/manasmishra/GPS-VLA):

| Path | Content |
|---|---|
| `checkpoints/gps_vla/109999` | GPS-VLA trained with generated data (86.0%). Also the checkpoint of the zero-shot RoboMME-Plus result. |
| `checkpoints/gps_vla_1x/119999` | GPS-VLA trained on the benchmark demonstrations only (77.7%) |
| `token_compressor/latest.pt` | frame compressor of the perceptual memory, needed for training and serving |
| `records/memory_combined.npz` | symbolic records of the benchmark demonstrations and of our generated episodes |
| `generated_data/` | the four generated data roots of the 2.2× setting (183 GB), see [Generated data](#-generated-data) |

```bash
huggingface-cli download manasmishra/GPS-VLA --exclude "generated_data/*" --local-dir runs/hf
mkdir -p runs/token_compressor && cp runs/hf/token_compressor/latest.pt runs/token_compressor/
CKPT=runs/hf/checkpoints/gps_vla/109999 NAME=gps_vla-s7 SEED=7 scripts/eval.sh
```

See [Evaluation](#-evaluation) for the full protocol. With the downloaded compressor and records you can skip
the compressor training in step 3 and all of step 4 below: `export GPS_VLA_RECORDS=$PWD/runs/hf/records/memory_combined.npz`.

<details>
<summary><b>📁 Repository layout</b></summary>

```
assets/robomme/norm_stats.json     normalization statistics of the RoboMME demonstrations
examples/robomme/                  simulator client (evaluation loop, RoboMME and RoboMME-Plus runners)
packages/openpi-client/            websocket client between simulator and policy server
scripts/                           training, serving, evaluation and data preparation
src/mme_vla_suite/
  models/integration/              π0.5 with memory (history_pi0.py: goal-cell head and loss)
  models/representation/           perceptual memory encoder
  models/compression/              learned 4-token frame compressor
  models/config/robomme/           model yamls (gps-vla*.yaml)
  memory_writer/, symbolic_memory/writer.py  rule-based writer of the symbolic records
  symbolic_memory/reader.py        Reader and goal-cell target
  corrections/                     generated data (hand-off to the scripted solver)
  training/config.py               training configs
src/openpi/                        openpi, with small changes
```

</details>

Training configs (`src/mme_vla_suite/training/config.py`):

| Config | Model yaml | Serving yaml |
|---|---|---|
| `gps_vla`, `gps_vla_1x` | `gps-vla.yaml` | `gps-vla-eval.yaml` |
| `gps_vla_perceptual_only` | `gps-vla-perceptual-only.yaml` | `gps-vla-eval-no-symbolic.yaml` |
| `gps_vla_symbolic_only` | `gps-vla-symbolic-only.yaml` | `gps-vla-eval-no-perceptual.yaml` |
| `gps_vla_no_recency_clock` | `gps-vla-no-recency-clock.yaml` | `gps-vla-eval-no-recency-clock.yaml` |
| `pi05_baseline` (no memory) | none | none |

The three ablation configs use the same data, schedule and seed as `gps_vla`.

🔧 Setup
---------

Two Python environments are used: one for the policy (training and serving) and one for the simulator. They talk
over a websocket, as in openpi.

**Policy environment**

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
export OPENPI_DATA_HOME=<directory for the π0.5 weights>
```

**Simulator environment**

```bash
git clone https://github.com/RoboMME/robomme_benchmark third_party/robomme_benchmark
git -C third_party/robomme_benchmark checkout 856bc3a189d4172f3f47dbee4424d585f8d78db3

micromamba create -n robomme python=3.11 -y
micromamba activate robomme
pip install -r examples/robomme/requirements.txt
pip install -e third_party/robomme_benchmark
pip install -e packages/openpi-client
python examples/robomme/simple_test.py   # checks the simulator
```

The scripts take the two interpreters from `POLICY_PYTHON` (default `uv run python`) and `SIM_PYTHON`
(default `python`, so activate the simulator environment or set the variable). Run everything from the
repository root.

📦 Data and pretrained weights
-------------------------------

**1. π0.5 weights**

```bash
uv run scripts/download_pi05_base.py
git clone https://huggingface.co/Yinpei/pi05_vision_encoder $OPENPI_DATA_HOME/pi05_vision_encoder
```

**2. RoboMME demonstrations** (raw H5 files and the preprocessed samples with SigLIP features)

```bash
git clone https://huggingface.co/datasets/Yinpei/robomme_data_h5 data/robomme_data_h5
uv run scripts/tarxz_h5.py decompress --input_dir data/robomme_data_h5 --jobs 16 --remove_archive
git clone https://huggingface.co/datasets/Yinpei/robomme_preprocessed_data data/robomme_preprocessed_data
uv run scripts/unzip_data.py data/robomme_preprocessed_data
# or build the root yourself from the raw files (2-3 hours):
#   uv run scripts/build_dataset.py --raw_data_path data/robomme_data_h5 --preprocessed_data_path data/robomme_preprocessed_data
```

The downloaded root has no episode map. Build it once (`scripts/build_dataset.py` writes it itself):

```bash
python scripts/build_episode_map.py --raw data/robomme_data_h5 --processed data/robomme_preprocessed_data \
    --output data/robomme_preprocessed_data/meta/episodes.json
```

**3. Frame compressor and learned features** (perceptual memory)

The compressor reduces the 64 SigLIP patch tokens of a frame to 4 tokens. It is trained once on frames of the
demonstrations and then frozen.

```bash
uv run scripts/train_token_compressor.py --dataset-path data/robomme_preprocessed_data \
    --output-dir runs/token_compressor --rates=4,12 --latent-dim=512 --num-heads=8 --steps=5000 \
    --batch-size=256 --num-workers=0 --learning-rate=3e-4 --max-files=20000 --preload-features \
    --validation-fraction=0.05 --validate-every=500 --validation-batches=4 --save-every=1000 --log-every=50

uv run scripts/precompute_token_compressor.py --dataset-path data/robomme_preprocessed_data \
    --checkpoint runs/token_compressor/latest.pt \
    --output-root data/robomme_preprocessed_data/learned_features/token_compressor_v1_uniform4 \
    --output-tokens=4 --batch-size=256 --num-workers=16
```

The policy server loads the same `runs/token_compressor/latest.pt`. Set `GPS_VLA_COMPRESSOR` if it is elsewhere.

**4. Symbolic records**

```bash
scripts/build_records.sh data/robomme_preprocessed_data/records/memory.npz \
    data/robomme_preprocessed_data=data/robomme_data_h5
```

This runs the writer over every demonstration and stores its memory at every step. The writer sees only what the
policy sees at test time (front image, end-effector pose, gripper opening, camera extrinsic, instruction).
At evaluation the same writer runs online in the simulator client.

🚀 Training
------------

4 GPUs with 80 GB each, global batch 64. π0.5 base weights, vision encoder and compressor frozen, one cosine
schedule over 130k steps (warmup 6.5k, 5e-5 to 1e-6), EMA weights. About 24 hours per 60k steps on 4 A100.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MME_REQUIRE_FINITE=1 MME_SKIP_TENTATIVE=1

# benchmark demonstrations only (77.7%)
uv run scripts/train.py gps_vla_1x --exp-name=gps_vla_1x-seed42 \
    --batch-size=64 --fsdp-devices=4 --seed=42 --num-workers=8 --no-wandb-enabled

# with generated data (86.0%), see "Generated data" below
export GPS_VLA_RECORDS=$PWD/data/records/memory_combined.npz
uv run scripts/train.py gps_vla --exp-name=gps_vla-seed42 \
    --batch-size=64 --fsdp-devices=4 --seed=42 --num-workers=8 --no-wandb-enabled
```

- Checkpoints go to `runs/ckpts/<config>/<exp-name>/<step>`. A rolling checkpoint is written every 1k steps and
  every 10k checkpoint is kept. Each kept checkpoint holds the full training state and is large (about 39 GB).
- Add `--resume` to continue a run. Resume on the same number of GPUs: the optimizer state is sharded per device.
- `--num-train-steps` is the length of the schedule, not the number of new updates.
- `MME_CAUSAL_SANITY_UPDATES=32` runs 32 updates, checks that the loss is finite and that every memory module
  receives gradients, and exits.
- Other paths: `--dataset-path` (default `data/robomme_preprocessed_data`), `--checkpoint-base-dir`
  (default `runs/ckpts`), `GPS_VLA_GENERATED_DATA` (default `data/generated`).

🧪 Evaluation
--------------

```bash
CKPT=runs/ckpts/gps_vla/gps_vla-seed42/109999 NAME=gps_vla-s7 SEED=7 scripts/eval.sh
python scripts/summarize_results.py --results runs/evaluation --ckpt 109999 --seeds 7 --name gps_vla
```

`scripts/eval.sh` starts the policy server on one GPU and the simulator client on a second one. The policy
predicts 20 actions and executes 16 per query. A full seed is 800 episodes. To split it, start several runs with
different `NAME`, `TASKS` and `EPISODES` (for example 10 episodes of one task each) and summarize them together:

```bash
for seed in 7 17 27; do for task in BinFill PickXtimes; do   # ... all 16 tasks
  CKPT=<step dir> NAME=gps_vla-s$seed-$task SEED=$seed TASKS=$task scripts/eval.sh
done; done
python scripts/summarize_results.py --results runs/evaluation --ckpt 109999 --seeds 7,17,27 --name gps_vla
```

Variables of `scripts/eval.sh`: `CONFIG` (default `gps_vla`; use `gps_vla_1x` for the 1× model, the architecture
is the same), `YAML` (default `gps-vla-eval.yaml`), `SPLIT`, `BENCHMARK`, GPU ids and ports. See the header of
the script.

**Test-time memory removal.** Serve the trained `gps_vla` checkpoint with another yaml:
`YAML=gps-vla-eval-no-symbolic.yaml`, `YAML=gps-vla-eval-no-perceptual.yaml` or `YAML=gps-vla-eval-no-memory.yaml`.

**RoboMME-Plus (zero-shot).** The RoboMME checkpoints run on RoboMME-Plus without any adaptation. RoboMME-Plus
needs its own simulator environment with a benchmark revision that contains `src/robomme_plus`; we used `5753639`:

```bash
git clone https://github.com/RoboMME/robomme_benchmark third_party/robomme_plus_benchmark
git -C third_party/robomme_plus_benchmark checkout 5753639d62c167ba74fa64fcce8b2f4895d08e7b

micromamba create -n robomme_plus python=3.11 -y
micromamba activate robomme_plus
pip install -r examples/robomme/requirements.txt
pip install "mani-skill @ git+https://github.com/YinpeiDai/ManiSkill.git@07be6fbc66350ddca200abfb0a11b692f078f7fd" sapien==3.0.2
pip install --no-deps -e third_party/robomme_plus_benchmark
pip install -e packages/openpi-client

for seed in 7 17 27; do
  SIM_PYTHON=$(which python) BENCHMARK=plus CKPT=runs/hf/checkpoints/gps_vla_1x/119999 CONFIG=gps_vla_1x \
      NAME=gps_vla_1x-plus-s$seed SEED=$seed scripts/eval.sh
done
python scripts/summarize_results.py --results runs/evaluation_plus --ckpt 119999 --seeds 7,17,27 --name gps_vla_1x-plus
```

For the 2.2× model use `CKPT=runs/hf/checkpoints/gps_vla/109999 CONFIG=gps_vla` and `--ckpt 109999`. Results go to
`runs/evaluation_plus`. For RoboMME-Plus, `scripts/eval.sh` raises the client's frame buffer to 8,192 frames,
because demonstration and execution together can exceed the RoboMME default of 4,096.

The longest demonstrations (about 2,000 frames in VideoPlaceButton and VideoPlaceOrder) need more than 32 GB of GPU
memory on the policy server: on 32 GB V100 GPUs those episodes fail with an out-of-memory error, while a 40 GB A100
is sufficient.

Our zero-shot results, success rate in % over 16 tasks × 50 episodes:

| Config | Seed 7 | Seed 17 | Seed 27 | Average |
|---|---|---|---|---|
| `gps_vla_1x` (119999) | 3.38 | 3.25 | 3.75 | **3.46** |
| `gps_vla` (109999) | 4.62 | 3.75 | 4.50 | **4.29** |

**RoboMME OOD split (zero-shot).** The benchmark's `ood_test` split extrapolates the 16 RoboMME tasks to larger
counts, longer sequences and changed geometry (16 tasks × 20 episodes, 1,500 execution steps per episode). It needs
a benchmark revision that contains the split, in its own simulator environment; we used `75d3573`:

```bash
git clone https://github.com/RoboMME/robomme_benchmark third_party/robomme_ood_benchmark
git -C third_party/robomme_ood_benchmark checkout 75d357326fee8493667fb64dd6b3e2d622561842

micromamba create -n robomme_ood python=3.11 -y
micromamba activate robomme_ood
pip install -r examples/robomme/requirements.txt
pip install "mani-skill @ git+https://github.com/YinpeiDai/ManiSkill.git@07be6fbc66350ddca200abfb0a11b692f078f7fd" sapien==3.0.2
pip install --no-deps -e third_party/robomme_ood_benchmark
pip install -e packages/openpi-client

for seed in 7 17 27; do
  SIM_PYTHON=$(which python) SPLIT=ood_test CKPT=runs/hf/checkpoints/gps_vla_1x/119999 CONFIG=gps_vla_1x \
      NAME=gps_vla_1x-ood-s$seed SEED=$seed scripts/eval.sh
done
python scripts/summarize_results.py --results runs/evaluation_ood/ood_test --ckpt 119999 --seeds 7,17,27 \
    --name gps_vla_1x-ood --episodes 20
```

With `SPLIT=ood_test`, `scripts/eval.sh` sets the 1,500-step limit and the 8,192-frame buffer itself. Zero-shot
success rate in % over 16 tasks × 20 episodes. The other methods are the single runs reported in the benchmark's
[`doc/ood_split.md`](https://github.com/RoboMME/robomme_benchmark/blob/main/doc/ood_split.md); ours are three runs
with model seeds 7, 17 and 27:

| Method | Type | Seed 7 | Seed 17 | Seed 27 | Average |
|---|---|---|---|---|---|
| FrameSamp+Modul | VLA | – | – | – | 8.13 |
| PonderPounce | VLA | – | – | – | 31.25 |
| SimpleMemVLA | VLA | – | – | – | 35.00 |
| Embodied-Astra | agentic | – | – | – | 84.06 |
| GPS-VLA 1× (`gps_vla_1x`, 119999) | VLA | 41.25 | 40.94 | 43.44 | **41.88** |
| GPS-VLA 2.2× (`gps_vla`, 109999) | VLA | 43.75 | 45.00 | 45.00 | **44.58** |

🌱 Generated Data
------------------

The 2.2× setting adds four data roots to the 1,600 benchmark demonstrations. All of them use scene seeds that
are in no benchmark split (`src/mme_vla_suite/corrections/allocation.py`). In every batch 65% of the samples
come from the benchmark demonstrations and 35% from the generated roots.

| Root | Share of a batch | Episodes | Episode ids | Content |
|---|---|---|---|---|
| `corrections_r1b` | 5% | 116 (StopCube, RouteStick, BinFill) | from 1600 | corrections |
| `corrections_r2` | 5% | 135 (StopCube, RouteStick, BinFill) | from 5000 | corrections from a later policy |
| `demos_r1` | 10% | 896 (InsertPeg, PatternLock, RouteStick) | from 3000 | solver demonstrations |
| `demos_r2` | 15% | 841 (InsertPeg, PatternLock) | from 4000 | solver demonstrations |

Our four roots are on [Hugging Face](https://huggingface.co/manasmishra/GPS-VLA/tree/main/generated_data)
(183 GB as tar parts), together with the record cache that covers them:

```bash
huggingface-cli download manasmishra/GPS-VLA --include "generated_data/*" "records/*" --local-dir runs/hf
mkdir -p data/generated
for f in runs/hf/generated_data/*/*.tar; do tar -xf "$f" -C data/generated; done
export GPS_VLA_RECORDS=$PWD/runs/hf/records/memory_combined.npz
```

With these and the benchmark demonstrations, `gps_vla` trains as in the paper. The rest of this section
describes how the roots were made.

A solver demonstration is a rollout of the benchmark's scripted solver on a new scene. In a correction the
policy acts until it stalls or fails, and the scripted solver finishes the episode in the same environment. The
policy's steps are memory context only; the action labels come from the solver's steps.

```bash
# collect (one task per call)
SOLVER_ONLY=1 TASK=InsertPeg ROUND=demos_r1 EPISODES=300 SOURCE=new scripts/collect_generated_data.sh
CKPT=<step dir of an earlier policy> CONFIG=gps_vla_1x TASK=StopCube ROUND=corrections_r1b EPISODES=60 SOURCE=new \
    scripts/collect_generated_data.sh

# build a training root per row of the table
ROUNDS="demos_r1" OUT=demos_r1 EPISODE_OFFSET=3000 scripts/build_generated_root.sh

# one record cache over all roots
scripts/build_records.sh data/records/memory_combined.npz \
    data/robomme_preprocessed_data=data/robomme_data_h5 \
    data/generated/corrections_r1b=data/generated_raw/corrections_r1b_merged \
    data/generated/corrections_r2=data/generated_raw/corrections_r2_merged \
    data/generated/demos_r1=data/generated_raw/demos_r1_merged \
    data/generated/demos_r2=data/generated_raw/demos_r2_merged
export GPS_VLA_RECORDS=$PWD/data/records/memory_combined.npz
```

The corrections depend on the policy that was rolled out, so a new collection will not give the same episodes as
ours; the solver demonstrations do not depend on a policy.

Tests
---------

```bash
uv run pytest src/mme_vla_suite
```

Acknowledgements
--------------------

This code builds on [openpi](https://github.com/Physical-Intelligence/openpi) and on the
[RoboMME policy learning code](https://github.com/RoboMME/robomme_policy_learning) (MME-VLA suite), and it is
evaluated on [RoboMME](https://github.com/RoboMME/robomme_benchmark).

📄 Citation
------------

If you find GPS-VLA useful, please cite:

```bibtex
@article{manas2026gpsvla,
  title   = {{GPS-VLA}: Grounded Perceptual and Symbolic Memory
             for Vision-Language-Action Models},
  author  = {Manas, Kumar and Haresh, Sanjay and Vanjani, Pankhuri and
             Li, Zhuoyue and Lioutikov, Rudolf and Chalvatzaki, Georgia},
  journal = {arXiv preprint arXiv:2612.14078},
  year    = {2026}
}
```

## License

Apache 2.0, see `LICENSE`. The π0.5 backbone uses Gemma, see `LICENSE_GEMMA.txt`.
