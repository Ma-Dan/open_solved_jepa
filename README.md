<div align="center">

# open_solved_jepa

**Unofficial Reproduction & Empirical Audit of *"I Have Solved JEPA / Platonic INTACT"* (Zero-Template Centered `CKA + Δz`)**

<p>
  <a href="https://vanwayplus.github.io/open_solved_jepa/"><img src="assets/badges/blog.svg" height="24" alt="Project Blog (GitHub Pages)"></a>
  <a href="https://x.com/Evanwwwwei"><img src="assets/badges/author_x.svg" height="24" alt="Repro Author X (@Evanwwwwei)"></a>
  <a href="https://x.com/DavidSunok47"><img src="assets/badges/orig_x.svg" height="24" alt="Original X Post (@DavidSunok47)"></a>
  <a href="https://x.com/HaoZhang623"><img src="assets/badges/thread_x.svg" height="24" alt="Follow-up X Thread (@HaoZhang623)"></a>
</p>
<p>
  <a href="docs/TECHNICAL_REPORT.md"><img src="assets/badges/report_en.svg" height="24" alt="English Technical Report"></a>
  <a href="docs/FAQ_CN.md"><img src="assets/badges/faq_cn.svg" height="24" alt="中文大白话解读 & FAQ"></a>
  <a href="benchmarks/"><img src="assets/badges/benchmarks.svg" height="24" alt="Benchmark Suite & Leaderboard JSONs"></a>
</p>

</div>

> [!IMPORTANT]
> **Unofficial Reproduction Disclaimer (非官方复现声明)**:
> - **EN**: This repository is **NOT the original author's official code release** and is unaffiliated with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). Following the viral Dec 13, 2026 X post (*"I have completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."* — see [@DavidSunok47](https://x.com/DavidSunok47) and quote thread [@HaoZhang623](https://x.com/HaoZhang623)), for which official code/paper have not yet been published, **this repository is strictly an independent community reproduction and stress-test version** built with **zero hand-written antonym templates** on top of the author's prior open-source [SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives.
> - **中文**：本仓库**不是原作者官方开源版本**，仅为**第三方独立复现与压力测试版本**。针对 X 热帖（[@DavidSunok47](https://x.com/DavidSunok47) 与转述帖 [@HaoZhang623](https://x.com/HaoZhang623)），因官方尚未发布论文与代码，本项目基于作者过往开源的 `SADL` / `INTACT-JEPA` 组件与**零手写模板的纯居中 `CKA + Cosine` 物理位移 $`\Delta z`$ 对齐**进行端到端重建与实测审计。

---

## Contents / 目录

1. [Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)](#1-spec-by-spec-replication-table-leaked-original-vs-our-v0-reproduction)
2. [Standalone Benchmark Suite (`benchmarks/`): Official 40-Task `LIBERO` & 3D Bidirectional Reversal](#2-standalone-benchmark-suite-benchmarks-official-40-task-libero--3d-bidirectional-reversal)
3. [Core Mechanism & Alignment Architecture (De-Hyped)](#3-core-mechanism--alignment-architecture-de-hyped)
4. [Live 3D MuJoCo Demonstrations](#4-live-3d-mujoco-demonstrations)
5. [Internal Ablations & Three Hard Structural Limitations](#5-internal-ablations--three-hard-structural-limitations)
6. [Frozen-Backbone Object Position & Motion Side-Head](#6-frozen-backbone-object-position--motion-side-head)
7. [Repository Structure & Quick Start](#7-repository-structure--quick-start)
8. [Citation & License](#8-citation--license)

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original *(unpublished ref)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | **`15.16M`** active training / **`10.16M`** inference (`16.22M` full class; [`src/bench_v0_latency.py`](src/bench_v0_latency.py)) |
| **Closed-Loop Latency (H200)** | `~2 ms` (`~500 Hz`) | **`1.62 ms`** eager (`616 Hz`) / **`0.44 ms`** CUDA Graph *(isolated `act_direct`)* |
| **Visual Backbone** | Small pure-VA visual encoder | ImageNet-pretrained `ResNet-18 + SpatialSoftmax` *(no robot/VLA pretraining)* |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | **Zero-Template Centered `SigLIP` + Bilinear $`\Delta z`$** (`val_cos = 0.739`, `CKA = 0.742`, `Goal R@1 = 100%`) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |
| **Zero-Shot Unseen Speed & Reversal** | Conversational speed & antonym flip | Live drawer **`4.49×`** (`2.07 → 9.30 cm/s`; 160-trial batch **`37.5%`**) · 3D Bidir emergent reversal **`75.0%`** *(zero templates)* |

---

## 2. Standalone Benchmark Suite (`benchmarks/`): Official 40-Task `LIBERO` & 3D Bidirectional Reversal

All structured benchmark JSONs, evaluation protocols, and the unified machine-readable leaderboard live in the dedicated **[`benchmarks/`](benchmarks/)** directory ([`benchmarks/README.md`](benchmarks/README.md) · [`benchmarks/leaderboard.json`](benchmarks/leaderboard.json)). Every JSON is directly reproducible via [`src/`](src/).

### A. Official 40-Task `LIBERO` Closed-Loop Control (20-Shot, 360 Rollouts)

| Model / Protocol | Train Demos/Task | Params | Latency | `LIBERO-Spatial` | `LIBERO-Object` | `LIBERO-Goal` | `LIBERO-10` (Long) | **40-Task Macro Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenVLA-OFT`** *(published ref)* | Full (50) | 7B | ~25–40 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| **`π0 / π0.5`** *(published ref)* | Full (50) | ~3B | ~50–100 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| **`OpenVLA`** *(published ref)* | Full (50) | 7B | ~150–200 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| **`Octo`** *(published ref)* | Full (50) | 93M | ~15–25 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| **`Diffusion Policy`** *(published ref)* | Full (50) | ~25M | ~40–60 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0`: `Centered Δz` (20-shot)** (`src/`) | **20-shot** | `15.16M` | **`1.62 ms`** *(iso.)* | 30.0% | **66.7%** | **66.7%** | **23.3%** | **46.7%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | `12.46M` | ~1.6 ms | **40.0%** | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(ablation)* | 20-shot | `13.51M` | ~1.6 ms | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

### B. Live 3D MuJoCo RGB Emergent Antonym Reversal (Zero Hand-Written Templates, 800 Rollouts)

Because `LIBERO-40` contains one-way demonstrations, we evaluate **emergent zero-shot antonym reversal** in a dedicated real 3D MuJoCo RGB (`128×128`) bidirectional multi-task suite ([`src/bidirectional_emergent_reversal.py`](src/bidirectional_emergent_reversal.py), [`bidirectional_zero_wlex_3d.json`](benchmarks/02_unseen_language/bidirectional_zero_wlex_3d.json)) where all 5 models share the exact same **frozen Pure-VA JEPA** visual-motor manifold and **zero hand-written templates**:

| Model (Same Frozen Pure-VA 3D JEPA) | `Open/Close` White Box *(Unseen Comp.)* | `Push/Pull` Red Block *(Unseen Verb)* | `Pick/Put` Red Block *(Cross-Obj)* | `Slide L/R` Red Block *(Unseen Verb)* | **4-Pair Aligned Macro** | `Raise/Lower` *(Orth. Bound.)* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bidir Centered Bilinear Δz` (Repo Head)** | **100.0%** | **87.5%** *(100% rev)* | 50.0% *(100% rev)* | **62.5%** | **75.0%** | 50.0% |
| **`Bidir Centered Linear Δz`** | **100.0%** | **100.0%** | **68.8%** | 31.2% | **75.0%** | 0.0% |
| `Bidir Centered 2-Layer MLP Δz` | 0.0% *(overfits)* | 100.0% | 100.0% | 50.0% | 62.5% | 0.0% |
| `Bidir Static Frame Align` *(Control)* | 6.2% | 56.2% | 43.8% | 0.0% | **26.6%** | 0.0% |
| `One-Way Data Control` *(No Opposite Demos)* | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% |

> **Empirical Verdict**: Pure zero-template centered $`\Delta z`$ alignment reaches **`46.7%`** on 40-task `LIBERO` (**`2.67×`** over static frame alignment `17.5%`, beating the visual-goal oracle on `LIBERO-Goal` at **`66.7%`**) at **`1.62 ms` (`616 Hz`)** isolated eager (`0.44 ms` CUDA Graph), and spontaneously emerges **`75.0%`** zero-shot antonym reversal in live 3D MuJoCo when bidirectional motion axes exist in training data—while exposing clear boundaries on long-horizon memory (`LIBERO-10: 23.3%`), orthogonal frozen `SigLIP` verbs (`raise/lower` raw delta cos `+0.053`), and multi-instance clutter (`0.0%`).

---

## 3. Core Mechanism & Alignment Architecture (De-Hyped)

<p align="center">
  <img src="assets/00_architecture_alignment.png" width="100%" alt="Architecture & Zero-Template Centered Tangent Alignment Pipeline">
</p>

In raw frozen `SigLIP` text space, antonym commands (`"open the white box"` vs. `"close the white box"`) have **`+0.925` to `+0.985` cosine similarity** because `>90%` of sentence embedding energy comes from static nouns. Pulling static JEPA states $`z_t`$ toward sentence vectors (**Static Frame/Endpoint Alignment**) collapses multi-object geometry (`6.7%` on `LIBERO-Object`) and drops 3D bidirectional reversal to **`26.6%`**.

Instead, `platonic_intact` keeps the visual-motor latent manifold $`\mathcal{M}_z`$ pure (`SADL + SIGReg` + `ARPredictor` + `IntentActionActor`, with stop-gradient $`\mathrm{sg}(z_t)`$ blocking static text collapse) and aligns **training-corpus centered** `SigLIP` embeddings solely to the **physical state displacement** $`\Delta z_t = z_{t+\tau} - z_t \in T_{z_t}\mathcal{M}_z`$ — with **zero hand-written templates**:

1. **Corpus Centering (Zero Templates)**: subtract the training-instruction mean $`\bar{e}`$ to obtain $`e_c(u) = e(u) - \bar{e}`$, stripping shared static noun energy.
2. **State-Conditioned Bilinear Tangent Head** (strictly linear in $`e_c`$ for any fixed visual state $`z_t`$):

```math
\hat{m}_t(z_t, u) = W_{\mathrm{lin}}\,e_c(u) + J_\psi\big(\mathrm{sg}(z_t)\big)\,P_{\mathrm{sem}}\,e_c(u) \in T_{z_t}\mathcal{M}_z
```

3. **Zero-Search `1.62 ms` Execution**: align $`\hat{m}_t \leftrightarrow \Delta z_t`$ with `Linear CKA + Cosine + Norm + Pairwise Delta` hybrid loss, and feed $`\hat{m}_t`$ directly into the official 4-slot `IntentActionActor` $`G([z_t, \hat{m}_t, z_t \odot \hat{m}_t, A(a_{t-1})])`$.

---

## 4. Live 3D MuJoCo Demonstrations

### 1. Pixel-Identical Starting Room (`L1 diff = 0.000`) → 3 Divergent 3D Trajectories from Pure Text
<p align="center">
  <img src="assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Same Room 3 Fates">
</p>

### 2. Zero-Shot Unseen Conversational Adverb Speed Control (`2.07 → 5.75 → 9.30 cm/s`, `4.49×`, Zero Hand-Coded Tempo Rules)
*In this live 3-prompt drawer rollout, Slow (`2.07 cm/s`, jerk `0.0657`) and Steady (`5.75 cm/s`) scale smoothly while Fast (`9.30 cm/s`) opens the drawer at 113 ticks; across all 160 offline unseen-adverb trials (`results/offline_eval.json`), strict scaling accuracy reaches **`37.5%`** (`1.201×` tangent norm ratio).*
<p align="center">
  <img src="assets/04_demo2_voice_speed_control.gif" width="96%" alt="Unseen Adverb Speed Control">
</p>

### 3. Live 3D MuJoCo Emergent Zero-Shot Antonym Reversal (Zero Hand-Written Templates: Unseen `pull` & `close white box`)
<p align="center">
  <img src="assets/07_emergent_reversal_zero_wlex.gif" width="96%" alt="Live 3D MuJoCo Zero-Template Emergent Antonym Reversal">
</p>

### 4. Dual-Arm White-Table Red-Block Handoff: Mid-Air Yank Recovery vs. Duplicate-Block Clutter Failure
<p align="center">
  <img src="assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Limit">
</p>

### 5. Real-Time Interactive Viewer on macOS / Linux (`live_jepa.py`)
`live_jepa.py` loads a trained checkpoint from `runs/` and the local frozen SigLIP encoder from `models/siglip-base-patch16-224/`, runs the policy in closed loop inside LIBERO/MuJoCo, and renders both `agentview` and wrist cameras in an OpenCV window with real-time pacing. On macOS it automatically selects `MUJOCO_GL=glfw` and uses Apple `MPS` when available (CPU fallback); it also works with minimal envs that lack `timm` or `transformers` (automatic torchvision/tokenizer fallback).

```bash
# Real-time interactive rollout (default: runs/platonic_intact.pt)
python live_jepa.py --suite libero_goal --task 0 --mode platonic_intact

# Counterfactual prompt switching with T (push -> pull)
python live_jepa.py --suite libero_goal --task 5 \
  --prompt "push the plate to the front of the stove" \
  --alt-prompt "pull the plate back from the stove"
```

Window keys: `Q/ESC` quit · `R` reset episode · `N` next task · `SPACE/P` pause · `T` toggle `--alt-prompt` · `O` toggle Object Position & Motion side-head overlay · `-` / `=` adjust target sim FPS. Use `--list-tasks --suite <suite>` to list task indices and `--headless` for automated smoke tests.

If `runs/side_head.pt` exists (or is passed via `--side-head`), `live_jepa.py` also runs the frozen-backbone **Object Position & Motion side-head** every frame and overlays predicted object positions (colored dots + presence confidence) and velocity vectors (arrows scaled by `--side-head-arrow-seconds`, default 0.5s) on the upright `agentview` image. Relevant options: `--no-side-head`, `--side-head-every`, `--side-head-threshold`, `--side-head-max-slots`. Note: the current side-head is supervised only on rigid objects exposed in LIBERO `obs` as `*_pos` (bowls, plates, bottles, boxes, etc.); articulated drawer/cabinet bodies are not among its training labels, so task 0's drawer is not annotated.

---

## 5. Internal Ablations & Three Hard Structural Limitations

<p align="center">
  <img src="assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Reproduction">
</p>

<p align="center">
  <img src="assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Benchmark">
</p>

**Three Hard Structural Limitations**:
1. **Memoryless Markov Bottleneck (`23.3%` on `LIBERO-10`)**: $`\hat{m}_t`$ is a purely reactive vector field over $`(z_t, a_{t-1})`$ with no task-history state. Multi-subgoal instructions (`"put BOTH A and B in the basket"`) alias once subgoal A finishes.
2. **Pretrained Text-Geometry & Data-Support Boundary**: Emergent zero-shot verb reversal requires both bidirectional motion axes in training data (one-way control: `0.0%`) and non-orthogonal difference vectors in frozen `SigLIP` (aligned pairs hit `75.0%–100%`, while orthogonal `raise/lower` with raw `SigLIP` delta cos `+0.053` drops to `0.0%` under linear alignment). The encoder and $`J_\psi`$ remain standard neural networks.
3. **Clean White-Table Servoing ≠ Open-World Grounding (`0%` under Clutter)**: Single-task dual-arm handoff relies on high-frequency (`~1.6 ms`) pure-visual reflex without pretrained VLM object grounding—tossing two identical red distractor blocks onto the white table immediately drops success to **`0.0%`**.

---

## 6. Frozen-Backbone Object Position & Motion Side-Head

To test whether the trained latent representation supports an auxiliary scene-state readout without changing the action policy, we added a **frozen-backbone object side-head** prototype. The base `platonic_intact` encoder and projector (`16.22M` parameters) are kept frozen in `eval()` mode; only a `3.55M`-parameter object-query decoder is trained.

**Architecture**: multi-scale spatial tokens from the frozen ResNet18 `f2` (`16×16×128`) and `f3` (`8×8×256`) maps of both `agentview` and wrist cameras are projected and combined with positional/camera embeddings and the frozen global latent $`z_t`$. A 3-layer Transformer decoder with `12` learned object queries predicts per slot:
- `pos_cm`: world-frame object position (`cm`)
- `vel_cms`: 5-step object velocity (`cm/s`, `0.25s` horizon)
- `presence_logit`: object-slot existence logit

Orientation is intentionally omitted; predictions are matched to simulator ground-truth objects with Hungarian matching and trained with position/velocity Smooth-L1 + presence BCE losses (scripts: [`src/collect_side_head_data.py`](src/collect_side_head_data.py), [`src/object_side_head.py`](src/object_side_head.py), [`src/train_object_side_head.py`](src/train_object_side_head.py)).

### Training Record (RTX 4090)

- **Data collection**: all 40 LIBERO tasks × 8 init states × max 140 steps = **42,185 frames**, `74/320` successful episodes, **2.0 GB** of compressed shards (`runs/side_head_data/` on the GPU machine, not committed to git).
- **Split**: 31,519 train frames / 10,666 validation frames (2 held-out init episodes per task).
- **Optimization**: `40` epochs, batch size `64`, `lr=3e-4`, `12` slots, `val_loss` selection; best checkpoint at epoch **38**, ~13 min total.
- **Checkpoint**: `runs/side_head.pt` (14 MB); logs: `runs/side_head_train.log`, `runs/side_head_collect.log`. All three are published on ModelScope at [`CandyMa/open_solved_jepa`](https://modelscope.cn/models/CandyMa/open_solved_jepa).

| Validation metric | Result |
|---|---:|
| Position R² | **0.9986** |
| Position MAE | **0.504 cm** |
| Position constant-baseline MAE | 20.256 cm |
| Velocity R² | **0.897** |
| Velocity R² (zero baseline) | **0.898** |
| Active-frame velocity cosine | **0.803** |
| Active-frame velocity R² (zero baseline) | **0.904** |
| Presence accuracy | **0.961** |
| Mean presence probability (matched / unmatched slots) | **0.944 / 0.040** |

Example training command (GPU):

```bash
python src/collect_side_head_data.py --tasks all --out-dir runs/side_head_data --n-init 8 --max-steps 140 --device cuda
python src/train_object_side_head.py --data-dir runs/side_head_data --output runs/side_head.pt \
    --device cuda --epochs 40 --batch-size 64 --lr 3e-4 --val-episodes 2 --num-slots 12
```

---

## 7. Repository Structure & Quick Start

```text
open_solved_jepa/
├── benchmarks/                     # Standalone Benchmark Suite & Machine-Readable Leaderboard
│   ├── README.md                   # Spec replication table + LIBERO-40 & 3D bidirectional tables
│   ├── leaderboard.json            # Unified machine-readable JSON across all suites
│   ├── 01_libero_40/               # Published baselines + V0 20-shot + isolated H200 latency/params
│   ├── 02_unseen_language/         # LIBERO offline eval, live demos, & 3D bidirectional zero-template suite
│   └── 03_bimanual_stress_test/    # Bimanual handoff, mid-air yank & clutter JSON
├── assets/                         # Architecture diagram, benchmark plots, and 4 merged 3D MuJoCo GIFs
├── docs/
│   ├── TECHNICAL_REPORT.md         # Full English mathematical & empirical audit report
│   └── FAQ_CN.md                   # Plain-language Chinese blog/Q&A summary (大白话拆解)
├── results/                        # Raw evaluation JSONs mirrored into benchmarks/
├── scripts/
│   └── verify_archive.py           # Zero-GPU stdlib check for JSON arithmetic, mirrors & local links
├── src/
│   ├── bench_v0_latency.py         # Reproducible parameter count & isolated H200 Eager / CUDA Graph latency
│   ├── bidirectional_emergent_reversal.py # Real 3D MuJoCo RGB zero-template bidirectional reversal suite
│   ├── cka_losses.py               # Linear CKA, tangent hybrid loss, and official SADL + SIGReg wrapper
│   ├── models.py                   # DualViewSpatialEncoder, CenteredTangentAlignHead, UnifiedPlatonicJEPA
│   ├── dataset.py                  # 4-suite multi-stride LIBERO loader + frozen SigLIP corpus centering
│   ├── train.py                    # Unified trainer for visual_intact, frame_align, and platonic_intact
│   ├── eval_offline.py             # Held-out alignment, retrieval R@1, and unseen adverb evaluation
│   ├── eval_mujoco.py              # Live 40-task 3D MuJoCo closed-loop rollout & GIF recorder
│   ├── collect_side_head_data.py   # Collect LIBERO rollouts + object position/velocity labels
│   ├── object_side_head.py         # Frozen-backbone object-query side-head (pos_cm, vel_cms, presence)
│   ├── train_object_side_head.py   # Train / eval frozen-backbone object side-head
│   ├── bimanual_handoff.py         # 3-camera 14-DoF red-block handoff + mid-air yank + clutter test
│   ├── plot_results.py             # 3-panel benchmark plotter
│   ├── render_architecture_diagram.py
│   └── render_same_style_card.py
├── live_jepa.py                    # Real-time interactive macOS/Linux viewer (OpenCV + MPS/CPU)
├── index.html                      # Bilingual GitHub Pages project blog
└── requirements.txt
```

*Note: This repository ships source code and archived JSON results; LIBERO HDF5 demos (`./data`) and `zju3dv/SADL` are external setup steps. Trained checkpoints (`runs/*.pt`), training/eval JSON logs, demo GIFs, and the frozen SigLIP text encoder (`models/siglip-base-patch16-224/`) are published on ModelScope: [`CandyMa/open_solved_jepa`](https://modelscope.cn/models/CandyMa/open_solved_jepa). Place `runs/` and `models/` at the repository root for `live_jepa.py`.*

```bash
# 0. Verify all archived benchmark totals, mirrors, and local links (zero GPU, stdlib only)
python scripts/verify_archive.py

pip install -r requirements.txt
git clone https://github.com/zju3dv/SADL.git third_party/SADL

# 1. Train all 3 comparison models across 40 LIBERO tasks (20-shot, zero hand-written templates)
python src/train.py --modes visual_intact,frame_align,platonic_intact --train-demos 20 --steps 2200 --batch-size 128

# 2. Run LIBERO held-out cross-modal retrieval & unseen adverb evaluation
python src/eval_offline.py

# 3. Run live 3D LIBERO MuJoCo closed-loop evaluation & record GIFs
MUJOCO_GL=egl python src/eval_mujoco.py --episodes-per-task 3

# 4. Run real 3D MuJoCo RGB bidirectional emergent antonym reversal suite (zero templates, 800 rollouts)
MUJOCO_GL=egl python src/bidirectional_emergent_reversal.py

# 5. Benchmark exact V0 parameters & isolated single-GPU Eager / CUDA Graph latency
python src/bench_v0_latency.py --ckpt ./runs/platonic_intact.pt

# 6. Run 3-camera bimanual red-block handoff + mid-air yank + duplicate-block clutter stress test
MUJOCO_GL=egl python src/bimanual_handoff.py

# 7. Launch the real-time interactive viewer on macOS/Linux (after fetching runs/ and models/)
python live_jepa.py --suite libero_goal --task 0 --mode platonic_intact

# 8. Train the frozen-backbone object position & motion side-head (GPU recommended)
python src/collect_side_head_data.py --tasks all --out-dir runs/side_head_data --n-init 8 --max-steps 140 --device cuda
python src/train_object_side_head.py --data-dir runs/side_head_data --output runs/side_head.pt \
    --device cuda --epochs 40 --batch-size 64 --lr 3e-4 --val-episodes 2 --num-slots 12
```

Trained artifacts: https://modelscope.cn/models/CandyMa/open_solved_jepa (`runs/` checkpoints + logs/GIFs including `runs/side_head.pt`, `runs/side_head_train.log`, `runs/side_head_collect.log`, and `models/siglip-base-patch16-224/`, excluding `.cache`).

---

## 8. Citation & License

If you find this open reproduction, benchmark suite, or empirical audit helpful, please cite this repository alongside the foundational open-source `INTACT` and `SADL` works that our implementation builds upon:

```bibtex
@misc{opensolvedjepa2026,
  title        = {{open\_solved\_jepa}: An Unofficial 40-Task Reproduction and Empirical Audit of Tangent-Space Language Grounding for JEPA Action World Models},
  author       = {{open\_solved\_jepa Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/vanwayplus/open_solved_jepa}}
}

@misc{sun2026intact,
  title         = {{INTACT}: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author        = {Sun, Junhan and Zhao, Hao and Zhang, Guofeng},
  year          = {2026},
  eprint        = {2607.26056},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.26056}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
             Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
             Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}
```

**License**: MIT License. Built on top of MIT-licensed [zju3dv/SADL](https://github.com/zju3dv/SADL), [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
