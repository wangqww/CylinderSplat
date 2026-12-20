# CylinderSplat+ (512×1024 & 256×512) — Training & Evaluation Guide

[← Back to Main README](../README.md) · [Original CylinderSplat Guide](CYLINDERSPLAT.md) · [Baselines Guide](../baselines/README.md)

This guide covers pretrained checkpoints, data setup, evaluation, and single-stage training from scratch for **CylinderSplat+** at the primary **`512×1024`** resolution, as well as the four lower-VRAM [**`256×512` models**](#models-256x512) below.

## Architecture Overview

- **Unified single-stage `512×1024` model (`OmniGaussianCylTriPlane`):** handles both single-view (`V=1`) and two-view (`V=2`) equirectangular panorama inputs across indoor (MP3D / Replica / Residential) and outdoor/real-world (360Loc) scenes in a single training stage, without multi-stage checkpoint handoff.
- **100 m contracted cylindrical thin-shell tri-plane:** lifts ERP-converted `BackboneResnet` features into a contracted cylindrical tri-plane spanning `ρ ∈ [0.5, 100.0]` m (`r0 = 2.5`, `z0 = 2.5`, `u_r ∈ [0.03, 0.975]`, `u_z ∈ [0.05, 0.95]`, `r_coarse = 64`, `r_fine = 12`, 3-layer / 4-head tri-plane attention), followed by fine thin-shell refinement and two-tier foreground/background Gaussians (`bg_depth_cap = 3.0`).
- **Sparse ray-angle vMF-gated pixel residual branch:** pairs the cylindrical volume with a lightweight per-pixel Gaussian residual branch modulated by von Mises–Fisher ray-angle gating (`β ∈ [10, 250]`, `β_init = 80`) to retain sharp near-context detail while handing off cleanly to the volume branch at wider baselines.
- **Zero ground-truth depth supervision:** trained end-to-end with log-space 41-point UniK3D self-calibration (`s ∈ [0.40, 1.80]`, `d_max = 60` m, `w_cons_floor = 0.15`), confidence-weighted deadzone depth regularisation (`depth_supervision = "unik3d_v2"`, deadzone `0.12`, near clamping, `sup_c_floor = 0.20`), and deadzone structural PCC regularisation (`w_rd_pcc = 0.025`, deadzone `0.08`).
- **Self-contained `89.6 MB` checkpoints:** each released `model.safetensors` bundles the complete model (including the ERP-converted `BackboneResnet`), so evaluation requires no external backbone file.

## Pretrained `512×1024` Checkpoints

All four CylinderSplat+ `512×1024` checkpoints (`89.6 MB` each, self-contained for evaluation) are hosted on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) under `checkpoints/cylindersplat_plus/<name>/model.safetensors`, with SHA-256 checksums in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS):

| `<name>` | Setting | Step | Config (`configs/OmniScene/cylindersplat_plus/`) | Eval `--dataset` | Download |
|---|---|---|---|---|---|
| `mp3d_double_512x1024` | MP3D, `V=2` | 22500 | [`cylindersplat_plus_mp3d_double_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py) | `plus_mp3d_double_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_double_512x1024/model.safetensors) |
| `mp3d_single_512x1024` | MP3D, `V=1` | 15012 | [`cylindersplat_plus_mp3d_single_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_512x1024.py) | `plus_mp3d_single_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_single_512x1024/model.safetensors) |
| `loc360_double_512x1024` | 360Loc, `V=2` | 13008 | [`cylindersplat_plus_loc360_double_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_512x1024.py) | `loc360_double_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_double_512x1024/model.safetensors) |
| `loc360_single_512x1024` | 360Loc, `V=1` | 17344 | [`cylindersplat_plus_loc360_single_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_512x1024.py) | `loc360_single_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_single_512x1024/model.safetensors) |

**Backbone initialisation (`pansplat_last.ckpt`):** Needed **only** for training from scratch (initialises the ResNet backbone via `CYLINDERSPLAT_PANSPLAT_CKPT` from [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt)); **not** required for CylinderSplat+ evaluation.

## Data Preparation

1. **Evaluation-only quickstart:** Skip straight to [`scripts/reproduce_plus.sh`](../scripts/reproduce_plus.sh) below — it automatically downloads the requested `512×1024` checkpoint(s) and evaluation archives (`eval/pano_grf_evalsets_{images,depth}.tar`, `eval/360Loc_atrium_{images,depth}.tar`) from `eacsai/CylinderSplat`, verifies SHA-256 checksums against `SHA256SUMS`, and extracts them into `hf_data/` (override with `--data-dir`).
2. **Full training data:** Follow the shared PanoGRF and 360Loc dataset, depth-archive, directory-layout, and UniK3D prior generation instructions in [`../README.md#data`](../README.md#data).
3. **Environment variables** (read via [`data/paths.py`](../data/paths.py), `train.py`, and `evaluate.py`; use absolute paths):

| Variable | Needed for | Purpose |
|---|---|---|
| `CYLINDERSPLAT_PANO_GRF` | MP3D eval & train | PanoGRF root containing `png_render_*` folders |
| `CYLINDERSPLAT_360LOC` | 360Loc eval & train | 360Loc root containing `atrium`, `concourse`, `hall`, `piatrium` |
| `CYLINDERSPLAT_PANSPLAT_CKPT` | Train from scratch only | Path to `pansplat_last.ckpt` (unused during CylinderSplat+ evaluation) |
| `CYLINDERSPLAT_NUM_WORKERS` | Optional (`train.py`) | Overrides DataLoader worker count (**must be `<= 1` for 360Loc** `IterableDataset`) |
| `CYLINDERSPLAT_RUNS_ROOT` | Optional (`train.py` / `evaluate.py`) | Output root for `--run-id` runs (default: `workdirs/`) |

## Evaluation (`512×1024`)

Run all commands below from the repository root. See [`../README.md#plus-vs-baselines`](../README.md#plus-vs-baselines) for the full `512×1024` benchmark tables (Tables 1–3) and [`../README.md#eval-protocol-note`](../README.md#eval-protocol-note) for metric and scene-key definitions.

### One-Command Reproduction (`scripts/reproduce_plus.sh`)

`scripts/reproduce_plus.sh` downloads missing checkpoints and eval archives, checks SHA-256 against `SHA256SUMS`, runs `evaluate.py --novel-only --strict-load` by default (pass `--all-views` to score all target views instead), writes logs and `metrics.json` to `workdirs/reproduce_plus/<mode>/<name>/`, and prints a reproduced-vs-reference metrics table. Re-running skips any checkpoint whose `metrics.json` already exists.

```bash
# Single-model strict --novel-only evaluation (default mode)
bash scripts/reproduce_plus.sh --model mp3d_double_512x1024
bash scripts/reproduce_plus.sh --model mp3d_single_512x1024
bash scripts/reproduce_plus.sh --model loc360_double_512x1024
bash scripts/reproduce_plus.sh --model loc360_single_512x1024

# 3-GPU comma-joined parallel run (append ,loc360_single_512x1024 for all four; HF_ENDPOINT is optional)
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce_plus.sh \
    --model mp3d_double_512x1024,mp3d_single_512x1024,loc360_double_512x1024 \
    --gpus 0,1,2

# All-views mode (scores every target view instead of strict --novel-only)
bash scripts/reproduce_plus.sh \
    --model mp3d_double_512x1024,mp3d_single_512x1024,loc360_double_512x1024,loc360_single_512x1024 \
    --all-views --gpus 0,1,2,3
```

Optional path overrides: `--data-dir DIR` (default `hf_data`), `--ckpt-dir DIR` (default `<data-dir>/checkpoints/cylindersplat_plus`), and `--out-dir DIR` (default `workdirs/reproduce_plus`).

### Manual Single-GPU Evaluation (`evaluate.py`)

`evaluate.py` runs on one GPU, enforces `--strict-load` by default, and writes `<timestamp>.log`, the dumped config, and `metrics.json` to `--out-dir` (or `$CYLINDERSPLAT_RUNS_ROOT/<run-id>`):

- **Strict `--novel-only`:** scores only held-out views (`[1]` for MP3D `V=2`, `[0, 2]` for MP3D `V=1` and 360Loc `V=1`, `[1, 2]` for 360Loc `V=2`).
- **`All-views` (omit `--novel-only`):** scores all target views (`[0, 1, 2]` on MP3D and 360Loc `V=1`, `[0, 1, 2, 3]` on 360Loc `V=2`).
- **Visualisations & Gaussian exports:** pass `--save-vis` to write one PNG per sample (supported on all four datasets) and `--save-ply` to write one `.ply` per sample (supported on MP3D `plus_mp3d_*` entries; refused on 360Loc entries).
- **360Loc depth PCC reference:** `loc360_double_512_da` and `loc360_single_512_da` compute PCC against Depth Anywhere (matching the benchmark tables); `loc360_double_512` and `loc360_single_512` compute PCC against UniK3D depth instead.

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
CK=hf_data/checkpoints/cylindersplat_plus
P=configs/OmniScene/cylindersplat_plus

# MP3D / Replica / Residential (512x1024, n=71) — strict --novel-only
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset plus_mp3d_double_512 \
    --py-config "$P/cylindersplat_plus_mp3d_double_512x1024.py" \
    --ckpt "$CK/mp3d_double_512x1024" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/mp3d_double_512x1024_novel

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset plus_mp3d_single_512 \
    --py-config "$P/cylindersplat_plus_mp3d_single_512x1024.py" \
    --ckpt "$CK/mp3d_single_512x1024" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/mp3d_single_512x1024_novel

# 360Loc atrium (512x1024, n=500, Depth Anywhere PCC) — strict --novel-only
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset loc360_double_512_da \
    --py-config "$P/cylindersplat_plus_loc360_double_512x1024.py" \
    --ckpt "$CK/loc360_double_512x1024" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/loc360_double_512x1024_novel

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset loc360_single_512_da \
    --py-config "$P/cylindersplat_plus_loc360_single_512x1024.py" \
    --ckpt "$CK/loc360_single_512x1024" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/loc360_single_512x1024_novel
```

To evaluate **`All-views`** (omitting `--novel-only`) and export visualisations / point clouds:

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
CK=hf_data/checkpoints/cylindersplat_plus
P=configs/OmniScene/cylindersplat_plus

# MP3D All-views with PNG + PLY export
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset plus_mp3d_double_512 \
    --py-config "$P/cylindersplat_plus_mp3d_double_512x1024.py" \
    --ckpt "$CK/mp3d_double_512x1024" \
    --strict-load --save-vis --save-ply \
    --out-dir workdirs/eval_plus/mp3d_double_512x1024_all

# 360Loc All-views with PNG export (--save-ply is not supported on 360Loc)
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset loc360_double_512_da \
    --py-config "$P/cylindersplat_plus_loc360_double_512x1024.py" \
    --ckpt "$CK/loc360_double_512x1024" \
    --strict-load --save-vis \
    --out-dir workdirs/eval_plus/loc360_double_512x1024_all
```

## Training (`512×1024`, Single-Stage from Scratch)

All four `512×1024` CylinderSplat+ models train in a single stage from scratch (`resume_from = False`, `bf16` mixed precision, `seed = 1111`, `load_gt_depth_train = False` on MP3D) on **4 GPUs** via [`configs/accelerate/accel_4proc.yaml`](../configs/accelerate/accel_4proc.yaml). Each row in [`configs/entries.py`](../configs/entries.py) (`PLUS_ENTRIES`) uses OneCycleLR with `lr = 1.7678e-4 · √B_global` (`backbone_lr_mult = 0.15`), initialising the ResNet backbone from `CYLINDERSPLAT_PANSPLAT_CKPT`:

| `--entry` | `--py-config` (`configs/OmniScene/cylindersplat_plus/`) | `coarse_hw` | Epochs | `bs / GPU (B_global)` | `lr` | Steps |
|---|---|---|---|---|---|---|
| `plus_mp3d_double_512` | [`cylindersplat_plus_mp3d_double_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py) | `(128, 256)` | 18 | 4 (16) | `7.071e-4` | 22500 |
| `plus_mp3d_single_512` | [`cylindersplat_plus_mp3d_single_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_512x1024.py) | `(128, 256)` | 18 | 6 (24) | `8.660e-4` | 15012 |
| `plus_loc360_double_512` | [`cylindersplat_plus_loc360_double_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_512x1024.py) | `(128, 256)` | 16 | 4 (16) | `7.071e-4` | 13008 |
| `plus_loc360_single_512` | [`cylindersplat_plus_loc360_single_512x1024.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_512x1024.py) | `(64, 128)` | 16 | 3 (12) | `6.124e-4` | 17344 |

*(In `cylindersplat_plus_loc360_single_512x1024.py`, `coarse_hw` is omitted and uses the `CylTriPlaneNet` default `(64, 128)`.)*

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs

# MP3D / Replica / Residential (512x1024, 4 GPUs)
# Add --gpu_ids 0,1,2,3 or --main_process_port <port> to accelerate launch as needed
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_mp3d_double_512 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py \
    --run-id plus_mp3d_double_512 \
    --save-final

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_mp3d_single_512 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_512x1024.py \
    --run-id plus_mp3d_single_512 \
    --save-final

# 360Loc (512x1024, 4 GPUs) — Dataset360Loc is an IterableDataset and requires num_workers <= 1
export CYLINDERSPLAT_NUM_WORKERS=1

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_loc360_double_512 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_512x1024.py \
    --run-id plus_loc360_double_512 \
    --save-final

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_loc360_single_512 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_512x1024.py \
    --run-id plus_loc360_single_512 \
    --save-final
```

- **`--save-final`** writes the final weights as `checkpoint-<steps>/model.safetensors` under `$CYLINDERSPLAT_RUNS_ROOT/<run-id>/` (matching the released `512×1024` checkpoints), alongside periodic checkpoints every `save_freq` steps and a `latest` symlink.
- **Validation & smoke checks:** MP3D entries run distributed validation every `val_freq` steps; 360Loc entries disable in-loop validation (`validation=None` in `configs/entries.py` for the `IterableDataset`) and should be evaluated post-training with `evaluate.py`. Pass `--max-steps N` to `train.py` for a quick smoke check before starting a full run.

---

<a id="models-256x512"></a>
## 256×512 Models (Checkpoints, Training, Evaluation & Results)

For lower-VRAM training and faster evaluation, all four **`256×512`** CylinderSplat+ models share the same unified single-stage `OmniGaussianCylTriPlane` architecture (using the default coarse ray grid `coarse_hw = (64, 128)`), the same data roots and environment variables above, and self-contained `89.6 MB` checkpoints (488 tensors, no `pansplat_last.ckpt` needed for evaluation).

### Pretrained `256×512` Checkpoints

All four `256×512` checkpoints are hosted on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) under `checkpoints/cylindersplat_plus/<name>/model.safetensors`, with SHA-256 checksums in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS):

| `<name>` | Setting | Step | Config (`configs/OmniScene/cylindersplat_plus/`) | Eval `--dataset` | Download |
|---|---|---|---|---|---|
| `mp3d_double_256x512` | MP3D, `V=2` | 22500\* | [`cylindersplat_plus_mp3d_double_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py) | `plus_mp3d_double_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_double_256x512/model.safetensors) |
| `mp3d_single_256x512` | MP3D, `V=1` | 8896\* | [`cylindersplat_plus_mp3d_single_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py) | `plus_mp3d_single_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_single_256x512/model.safetensors) |
| `loc360_double_256x512` | 360Loc, `V=2` | 7440 | [`cylindersplat_plus_loc360_double_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_256x512.py) | `loc360_double_256_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_double_256x512/model.safetensors) |
| `loc360_single_256x512` | 360Loc, `V=1` | 6516 | [`cylindersplat_plus_loc360_single_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_256x512.py) | `loc360_single_256_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_single_256x512/model.safetensors) |

\* See the [checkpoint step notes](#mp3d-256-provenance) under `256×512` training below (`mp3d_double_256x512` is the 18-epoch `B_global = 16` run; `mp3d_single_256x512` is epoch 16 of the shipped 18-epoch run; both 360Loc checkpoints are final `--save-final` weights).

### Evaluation (`256×512`)

#### One-Command Reproduction (`scripts/reproduce_plus.sh`)

[`scripts/reproduce_plus.sh`](../scripts/reproduce_plus.sh) defaults to `--model mp3d_double_256x512` under strict `--novel-only` evaluation (downloads missing checkpoints and evaluation archives, verifies `SHA256SUMS`, runs `evaluate.py --strict-load`, and prints a reproduced-vs-reference metrics table):

```bash
# Single-model strict --novel-only evaluation (default mode)
bash scripts/reproduce_plus.sh --model mp3d_double_256x512
bash scripts/reproduce_plus.sh --model mp3d_single_256x512
bash scripts/reproduce_plus.sh --model loc360_double_256x512
bash scripts/reproduce_plus.sh --model loc360_single_256x512

# 4-GPU comma-joined parallel run for all four 256x512 models (HF_ENDPOINT is optional)
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce_plus.sh \
    --model mp3d_double_256x512,mp3d_single_256x512,loc360_double_256x512,loc360_single_256x512 \
    --gpus 0,1,2,3

# All-views mode (scores every target view instead of strict --novel-only)
bash scripts/reproduce_plus.sh \
    --model mp3d_double_256x512,mp3d_single_256x512,loc360_double_256x512,loc360_single_256x512 \
    --all-views --gpus 0,1,2,3
```

Pass `--model all` (or `--model mp3d` / `--model loc360`) to evaluate both `256×512` and `512×1024` checkpoints together.

#### Manual Single-GPU Evaluation (`evaluate.py`)

Omit `--novel-only` below to score **`All-views`** instead. Pass `--save-vis` for per-sample PNGs (all four models) or `--save-ply` for per-sample `.ply` exports (MP3D `plus_mp3d_*` entries only; unsupported on 360Loc). On 360Loc, `loc360_double_256_da` and `loc360_single_256_da` compute depth PCC against Depth Anywhere; use `loc360_double_256` / `loc360_single_256` from [`configs/eval_entries.py`](../configs/eval_entries.py) for UniK3D-prior PCC instead:

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
CK=hf_data/checkpoints/cylindersplat_plus
P=configs/OmniScene/cylindersplat_plus

# MP3D / Replica / Residential (256x512, n=71) — strict --novel-only
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset plus_mp3d_double_256 \
    --py-config "$P/cylindersplat_plus_mp3d_double_256x512.py" \
    --ckpt "$CK/mp3d_double_256x512" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/mp3d_double_256x512_novel

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset plus_mp3d_single_256 \
    --py-config "$P/cylindersplat_plus_mp3d_single_256x512.py" \
    --ckpt "$CK/mp3d_single_256x512" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/mp3d_single_256x512_novel

# 360Loc atrium (256x512, n=500, Depth Anywhere PCC) — strict --novel-only
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset loc360_double_256_da \
    --py-config "$P/cylindersplat_plus_loc360_double_256x512.py" \
    --ckpt "$CK/loc360_double_256x512" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/loc360_double_256x512_novel

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset loc360_single_256_da \
    --py-config "$P/cylindersplat_plus_loc360_single_256x512.py" \
    --ckpt "$CK/loc360_single_256x512" \
    --strict-load --novel-only \
    --out-dir workdirs/eval_plus/loc360_single_256x512_novel
```

### Training (`256×512`, Single-Stage from Scratch)

All four `256×512` models train in a single stage from scratch (`resume_from = False`, `bf16`, `seed = 1111`, `load_gt_depth_train = False` on MP3D) on **4 GPUs** via [`configs/accelerate/accel_4proc.yaml`](../configs/accelerate/accel_4proc.yaml) and [`configs/entries.py`](../configs/entries.py) (`PLUS_ENTRIES`), using OneCycleLR (`lr = 1.7678e-4 · √B_global`, `backbone_lr_mult = 0.15`) and ResNet backbone initialisation from `CYLINDERSPLAT_PANSPLAT_CKPT`. All four configs omit `coarse_hw` and use the `CylTriPlaneNet` default `(64, 128)`:

| `--entry` | `--py-config` (`configs/OmniScene/cylindersplat_plus/`) | `coarse_hw` | Epochs | `bs / GPU (B_global)` | `lr` | Steps |
|---|---|---|---|---|---|---|
| `plus_mp3d_double_256` | [`cylindersplat_plus_mp3d_double_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py) | `(64, 128)` | 18 | 7 (28) | `9.354e-4` | 12870\* |
| `plus_mp3d_single_256` | [`cylindersplat_plus_mp3d_single_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py) | `(64, 128)` | 18 | 9 (36) | `1.061e-3` | 10008\* |
| `plus_loc360_double_256` | [`cylindersplat_plus_loc360_double_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_256x512.py) | `(64, 128)` | 16 | 7 (28) | `9.354e-4` | 7440 |
| `plus_loc360_single_256` | [`cylindersplat_plus_loc360_single_256x512.py`](../configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_256x512.py) | `(64, 128)` | 18 | 9 (36) | `1.061e-3` | 6516 |

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs

# MP3D / Replica / Residential (256x512, 4 GPUs)
# Add --gpu_ids 0,1,2,3 or --main_process_port <port> to accelerate launch as needed
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_mp3d_double_256 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py \
    --run-id plus_mp3d_double_256 \
    --save-final

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_mp3d_single_256 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py \
    --run-id plus_mp3d_single_256 \
    --save-final

# 360Loc (256x512, 4 GPUs) — Dataset360Loc is an IterableDataset and requires num_workers <= 1
export CYLINDERSPLAT_NUM_WORKERS=1

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_loc360_double_256 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_256x512.py \
    --run-id plus_loc360_double_256 \
    --save-final

accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_loc360_single_256 \
    --py-config configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_256x512.py \
    --run-id plus_loc360_single_256 \
    --save-final
```

<a id="mp3d-256-provenance"></a>
\* **Checkpoint step notes for the two MP3D `256×512` releases:**
- **`mp3d_single_256x512` (`checkpoint-8896`):** epoch 16 of 18 (`556` steps/epoch, saved by `save_freq = 1112`) from running the shipped `cylindersplat_plus_mp3d_single_256x512.py` config unchanged (the run continues to `checkpoint-10008`).
- **`mp3d_double_256x512` (`checkpoint-22500`):** full 18-epoch run at `bs = 4/GPU`, `B_global = 16`, `lr = 7.071e-4` (`1250` steps/epoch × 18). The shipped config is the batch-scaled `bs = 7/GPU`, `B_global = 28`, `12870`-step recipe; to match the exact `22500`-step release trajectory without editing the shipped config (keep the copy in the same directory so `_base_` paths resolve):

```bash
C=configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512
cp "${C}.py" "${C}_b16.py"
sed -i -e 's/^lr = .*/lr = 7.071e-4/' -e 's/^max_train_steps = .*/max_train_steps = 22500/' \
       -e 's/batch_size_train=7,/batch_size_train=4,/' "${C}_b16.py"
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py \
    --entry plus_mp3d_double_256 \
    --py-config "${C}_b16.py" \
    --run-id plus_mp3d_double_256_b16 \
    --save-final
```

### Verified `256×512` Reference Results

All numbers below are verified against the reference tables in [`scripts/reproduce_plus.sh`](../scripts/reproduce_plus.sh) (rounded directly from the full-precision `metrics.json` outputs) and follow the paper column order (`M3D 2.0 m` → `1.5 m` → `1.0 m` → `Replica / Res`).

**1. MP3D / Replica / Residential (`256×512`, `WS-PSNR↑ / SSIM↑ / LPIPS↓`):**

| Model & Protocol | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Avg (n=51) | Total (n=71) |
|---|---|---|---|---|---|---|
| `mp3d_double_256x512` (`V=2`, `All-views` `[0, 1, 2]`) | 28.98 / 0.893 / 0.129 | 31.59 / 0.928 / 0.085 | 35.11 / 0.969 / 0.035 | 36.40 / 35.65 | 33.70 / 0.950 / 0.063 | 34.86 / 0.960 / 0.050 |
| `mp3d_double_256x512` (`V=2`, `--novel-only` `[1]`) | 22.06 / 0.769 / 0.221 | 24.88 / 0.847 / 0.146 | 29.09 / 0.930 / 0.070 | 31.17 / 32.30 | 27.81 / 0.893 / 0.111 | 29.40 / 0.914 / 0.090 |
| `mp3d_single_256x512` (`V=1`, `All-views` `[0, 1, 2]`) | 26.91 / 0.750 / 0.222 | 28.18 / 0.804 / 0.174 | 30.19 / 0.868 / 0.104 | 31.32 / 34.08 | 29.78 / 0.857 / 0.126 | 30.84 / 0.883 / 0.103 |
| `mp3d_single_256x512` (`V=1`, `--novel-only` `[0, 2]`) | 18.97 / 0.627 / 0.331 | 20.88 / 0.708 / 0.260 | 23.89 / 0.803 / 0.154 | 25.48 / 29.55 | 23.23 / 0.788 / 0.187 | 24.84 / 0.825 / 0.153 |

*(`Avg (n=51)` is the sample-weighted average over the five displayed splits — `10` each for M3D `2.0 / 1.5 / 1.0 m`, `18` for Replica, `3` for Residential — matching [`../README.md#plus-vs-baselines`](../README.md#plus-vs-baselines). `Total (n=71)` averages all seven PanoGRF test splits reported by `evaluate.py` and `scripts/reproduce_plus.sh`, including `m3d_0.1` and `m3d_0.25`; corresponding `n=71` depth `PCC`: `0.882` / `0.898` for `V=2` `All-views` / `--novel-only` and `0.876` / `0.853` for `V=1` `All-views` / `--novel-only`.)*

**2. 360Loc (`atrium`, `n=500`, `256×512`, Depth Anywhere `PCC_DA`):**

| Model | Protocol | WS-PSNR↑ | SSIM↑ | LPIPS↓ | PCC_DA↑ |
|---|---|---|---|---|---|
| `loc360_double_256x512` (`V=2`) | `All-views` `[0, 1, 2, 3]` | 28.64 | 0.904 | 0.092 | 0.831 |
| `loc360_double_256x512` (`V=2`) | `--novel-only` `[1, 2]` | 24.39 | 0.832 | 0.151 | 0.831 |
| `loc360_single_256x512` (`V=1`) | `All-views` `[0, 1, 2]` | 26.20 | 0.816 | 0.151 | 0.822 |
| `loc360_single_256x512` (`V=1`) | `--novel-only` `[0, 2]` | 20.98 | 0.730 | 0.221 | 0.815 |
