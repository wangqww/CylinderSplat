# Original CylinderSplat (ICLR 2026) — Training & Evaluation Guide

[← Main README](../README.md) · [CylinderSplat+ (512×1024) Guide](CYLINDERSPLAT_PLUS.md) · [Baselines Guide](../baselines/README.md)

---

## Overview

Original **CylinderSplat** (ICLR 2026) is a feed-forward panoramic 3D Gaussian Splatting model with two complementary branches rendered directly through an equirectangular rasteriser:
- **Pixel branch** (`OmniGaussianCylinderPixel`): predicts per-pixel 3D Gaussians from a ResNet + multi-view attention backbone initialized from PanSplat together with a UniK3D metric depth prior.
- **Volume branch** (`OmniGaussianCylinderVolume`): constructs a cylindrical triplane around each input camera, refines it via triplane attention, and decodes volume Gaussians to complete occluded and unseen regions.
- **Progressive training pipeline**: four stages on Matterport3D (`Stage 1 pixel → Stage 2 volume (pixel frozen) → Stage 3 joint → Stage 4 512×1024 joint`), plus optional **360Loc fine-tuning** (from Stage 3) and **single-view (`V=1`)** fine-tuning.

[`train.py`](../train.py) and [`evaluate.py`](../evaluate.py) are the only entry points; each run selects a row of [`configs/entries.py`](../configs/entries.py) or [`configs/eval_entries.py`](../configs/eval_entries.py) paired with a model config under [`configs/OmniScene/`](../configs/OmniScene/).

---

## Pretrained Checkpoints

All five ICLR 2026 checkpoints are hosted on Hugging Face at [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) under `checkpoints/<name>/model.safetensors`, with checksums in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS). Pass the `<name>` directory (or its `model.safetensors` file) to `evaluate.py --ckpt` or `train.py --resume-from`.

The **`mp3d_stage4_joint_512x1024`** checkpoint is the `512×1024` joint model; the Stage 1–3 and 360Loc checkpoints are provided below as training/reproduction checkpoint links:

| Checkpoint `<name>` | Role & Resolution | Training Recipe (`configs/OmniScene/`) | Released Step | Eval `--dataset` | Download |
|---|---|---|---|---|---|
| **`mp3d_stage4_joint_512x1024`** | **Joint model (`512×1024` release)** | Stage 4 from Stage 3, `omni_gs_160x320_mp3d_cylinder_all_512x1024.py` (stopped at 44000 / 50000) | step 21000 | `mp3d_double_512_full` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage4_joint_512x1024/model.safetensors) |
| `mp3d_stage1_pixel_256x512` | Pixel branch (Stage 1 prerequisite) | Stage 1, `release/stage1_pixel_256_b4.py` | step 24000 (best val) | `mp3d_double_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage1_pixel_256x512/model.safetensors) |
| `mp3d_stage2_volume_256x512` | Volume branch (Stage 2 prerequisite) | Stage 2 from Stage 1, `release/stage2_volume_256_b4.py` | step 24000 (best val) | `mp3d_double_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage2_volume_256x512/model.safetensors) |
| `mp3d_stage3_joint_256x512` | Joint model (Stage 3 prerequisite for Stage 4 & 360Loc) | Stage 3 from Stage 2, `release/stage3_all_256.py` | step 78000 (best val) | `mp3d_double_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage3_joint_256x512/model.safetensors) |
| `loc360_finetune_256x512` | 360Loc fine-tune (ICLR 2026 release) | Fine-tuned from Stage 3, `release/loc360_finetune_256.py` | step 21670 (final) | `loc360_double_256_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/loc360_finetune_256x512/model.safetensors) |

**PanSplat backbone initialisation (`pansplat_last.ckpt`).** Download [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) (SHA-256 `05b893817f9605d228db20221fbf7b983b35ef9f0473b255afd8409b58782cd1`) and point `CYLINDERSPLAT_PANSPLAT_CKPT` at it (or set `model.backbone_ckpt` in pixel configs). It is required whenever constructing stage-1 / single-view pixel models (`OmniGaussianCylinderPixel`) during training or evaluation (the evaluated checkpoint overwrites the backbone weights after construction), and [`scripts/reproduce.sh`](../scripts/reproduce.sh) downloads and exports it automatically before running original pixel/joint evaluations.

---

## Data & Environment Variables

See [`../README.md#data`](../README.md#data) for dataset archives, extraction commands, directory layouts, and the UniK3D depth-prior script. For evaluation only, [`scripts/reproduce.sh`](../scripts/reproduce.sh) downloads and extracts the evaluation archives automatically into `hf_data/`.

Always set **absolute paths** for the environment variables below, because `train.py` and `evaluate.py` change their working directory to `<work_dir>/cwd`:

| Environment Variable | Purpose | Required For |
|---|---|---|
| `CYLINDERSPLAT_PANO_GRF` | Root containing `png_render_*` folders (Matterport3D, Replica, Residential), read via [`data/paths.py`](../data/paths.py) | All `mp3d_*` training and evaluation runs |
| `CYLINDERSPLAT_360LOC` | Root containing 360Loc scene folders (`atrium`, `concourse`, `hall`, `piatrium`), read via [`data/paths.py`](../data/paths.py) | All `loc360_*` training and evaluation runs |
| `CYLINDERSPLAT_PANSPLAT_CKPT` | Path to `pansplat_last.ckpt` | Building Stage 1 / single-view pixel models and running original pixel/joint evaluation workflows |
| `CYLINDERSPLAT_RUNS_ROOT` | Output root for `--run-id NAME` (default: `workdirs/` inside the repository) | Optional (`--work-dir` / `--out-dir` overrides it) |
| `CYLINDERSPLAT_NUM_WORKERS` | Override DataLoader worker count in `train.py` (entry defaults: `32` for MP3D, `1` for 360Loc) | Optional; **must be `<= 1` for 360Loc** (`Dataset360Loc` is an `IterableDataset`) |

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
```

---

## Training

`train.py --entry <row>` selects a row of [`configs/entries.py`](../configs/entries.py), fixing the dataloader, LR schedule, forward mode, validation hook, and required process count (mismatched process counts exit immediately). Launch with the matching Accelerate config under [`configs/accelerate/`](../configs/accelerate/) (`accel_3proc.yaml`, `accel_4proc.yaml`, or `accel_1proc.yaml`); pass `--gpu_ids` to override the default GPU list and `--main_process_port <port>` if another distributed job is active.

| `--entry` | Task & Resolution | Processes | Accelerate Config | Configs (`configs/OmniScene/`) |
|---|---|---|---|---|
| `mp3d_double_256` | MP3D two-view, Stages 1–3 | 3 | `accel_3proc.yaml` | `release/stage{1,2,3}_*.py`, `omni_gs_160x320_mp3d_cylinder_{pixel,volume,all}_256.py` |
| `mp3d_double_512_ddp4` / `mp3d_double_512_ddp3` | MP3D two-view, Stage 4 (`512×1024`) | 4 / 3 | `accel_4proc.yaml` / `accel_3proc.yaml` | `omni_gs_160x320_mp3d_cylinder_all_512x1024.py` |
| `loc360_all_256` | 360Loc two-view fine-tune | 3 | `accel_3proc.yaml` | `release/loc360_finetune_256.py`, `omni_gs_160x320_360Loc_cylinder_all_256.py` |
| `mp3d_single_256` | MP3D single-view (`V=1`) | 3 | `accel_3proc.yaml` | `omni_gs_160x320_mp3d_cylinder_{pixel,all}_256_single.py` |
| `mp3d_double_512` | MP3D two-view (`all_512` / `pixel_512`) | 1 | `accel_1proc.yaml` | `omni_gs_160x320_mp3d_cylinder_{pixel,all}_512.py` |
| `kansas_double_160` | Kansas City / VIGOR (App. F) | 1 | `accel_1proc.yaml` | `omni_gs_160x320_VIGOR_cylinder_*.py` |

Key training flags: `--run-id NAME` (writes to `$CYLINDERSPLAT_RUNS_ROOT/NAME`) or `--work-dir DIR`; `--resume-from CKPT` (loads weights only; optimizer and scheduler start fresh); `--transfer NAME` (explicit allowlist for expected missing/extra keys, default `exact`); `--no-resume` (ignore `cfg.resume_from`); `--switch NAME=VALUE` (repeatable); `--save-final` (save final weights as `checkpoint-<steps>`); `--max-steps N`.

### MP3D Two-View (Stages 1 → 4)

Stage 1 trains the pixel branch (`lr=4e-4`, batch 4/GPU × 3 GPUs, 15 epochs), Stage 2 trains the cylindrical volume branch with the pixel branch frozen (`lr=4e-4`, batch 4/GPU × 3 GPUs, 15 epochs), Stage 3 trains both branches jointly (`lr=2e-4`, batch 2/GPU × 3 GPUs, 25 epochs), and Stage 4 continues the joint model at `512×1024` (`lr=2e-4`, batch 1/GPU, 10 epochs).

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
RUNS="$CYLINDERSPLAT_RUNS_ROOT"
R=configs/OmniScene/release
L3="accelerate launch --config-file configs/accelerate/accel_3proc.yaml --gpu_ids 0,1,2 train.py"

# Stage 1: pixel branch (initialises backbone from CYLINDERSPLAT_PANSPLAT_CKPT)
$L3 --entry mp3d_double_256 --py-config "$R/stage1_pixel_256_b4.py" \
    --run-id s1 --switch ddp_forward=true

# Stage 2: volume branch (pixel branch frozen; select best Stage-1 checkpoint on val split)
$L3 --entry mp3d_double_256 --py-config "$R/stage2_volume_256_b4.py" \
    --run-id s2 --switch ddp_forward=true \
    --resume-from "$RUNS/s1/checkpoint-24000" --transfer stage1_to_stage2

# Stage 3: joint fine-tuning (select best Stage-2 checkpoint on val split)
$L3 --entry mp3d_double_256 --py-config "$R/stage3_all_256.py" \
    --run-id s3 --switch ddp_forward=true \
    --resume-from "$RUNS/s2/checkpoint-24000" --transfer stage2_to_stage3

# Stage 4: 512x1024 joint training on 4 GPUs (~26 GB VRAM/GPU at batch 1)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml --gpu_ids 0,1,2,3 train.py \
    --entry mp3d_double_512_ddp4 \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_512x1024.py \
    --run-id s4 --switch ddp_forward=true \
    --resume-from "$RUNS/s3/checkpoint-78000" --transfer stage3_to_stage4_512
```

- **3-GPU Stage 4**: Replace `accel_4proc.yaml --gpu_ids 0,1,2,3` and `mp3d_double_512_ddp4` with `accel_3proc.yaml --gpu_ids 0,1,2` and `mp3d_double_512_ddp3`.
- **Checkpoint selection**: After each stage, evaluate its saved `checkpoint-*` folders on the MP3D validation split (`--dataset mp3d_double_256_val` for Stages 1–3; `--dataset mp3d_double_512_full_val` for Stage 4) and advance from the checkpoint with the highest validation WS-PSNR. The step numbers above (`24000`, `24000`, `78000`, and `21000` for Stage 4) are the checkpoints selected in the released runs.
- **GPU memory & runtime**: Stage 4 (`512×1024`, batch 1) requires **~26 GB per GPU** (fits 48 GB GPUs such as L40; exceeds 24 GB RTX 4090 memory for training, though single-GPU evaluation fits comfortably on 24 GB). On 3 × RTX 4090, Stages 1, 2, and 3 take roughly 5 h, 7.5 h, and 20 h.

### 360Loc Fine-Tuning

Fine-tunes from the selected Stage 3 checkpoint for 10 epochs (`lr=2e-4`, `seed=1111`). Because 360Loc has no separate validation split (`val` is the test scene `atrium`), pass `--save-final` to save the final weights (`checkpoint-21670`). `Dataset360Loc` is an `IterableDataset`, so keep `CYLINDERSPLAT_NUM_WORKERS=1`:

```bash
export CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
export CYLINDERSPLAT_NUM_WORKERS=1
RUNS="$CYLINDERSPLAT_RUNS_ROOT"

accelerate launch --config-file configs/accelerate/accel_3proc.yaml --gpu_ids 0,1,2 train.py \
    --entry loc360_all_256 \
    --py-config configs/OmniScene/release/loc360_finetune_256.py \
    --run-id loc360 --save-final \
    --resume-from "$RUNS/s3/checkpoint-78000" \
    --transfer mp3d_all_256_to_loc360_pan2 \
    --switch ddp_forward=true \
    --switch loc360_interleave=true \
    --switch depth_valid_mask=true
```

### Single-View Training (`V=1`)

The single-view configs build the pixel or joint model with `num_frames=1` and fine-tune from two-view weights (no parameter shape depends on the number of input views):

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
RUNS="$CYLINDERSPLAT_RUNS_ROOT"

# Single-view pixel model (from Stage-1 two-view pixel checkpoint)
accelerate launch --config-file configs/accelerate/accel_3proc.yaml --gpu_ids 0,1,2 train.py \
    --entry mp3d_single_256 \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_pixel_256_single.py \
    --run-id single_pixel --switch ddp_forward=true \
    --resume-from "$RUNS/s1/checkpoint-24000" \
    --transfer double_pixel_to_single_pixel

# Single-view joint model (from Stage-3 two-view joint checkpoint; identical keys)
accelerate launch --config-file configs/accelerate/accel_3proc.yaml --gpu_ids 0,1,2 train.py \
    --entry mp3d_single_256 \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_256_single.py \
    --run-id single_all --switch ddp_forward=true \
    --resume-from "$RUNS/s3/checkpoint-78000" \
    --transfer exact
```

<details>
<summary><b>Kansas City Street-View Training &amp; Evaluation (Paper App. F)</b></summary>

The Kansas City (`VIGOR`) models train at `160×320` on a single GPU. Point `root_dir` in `data/vigor_dataloader_double.py` and the `kansas_double_160` entry of `configs/entries.py` at your Kansas City dataset root (containing `Kansas/{train_list.txt,test_list_om.txt}` and per-road `Ground/`, `Satellite/`, `GrdInSat_dist_dir_month_new/`, `depth_metric/`):

```bash
# Train joint model on 1 GPU
accelerate launch --config-file configs/accelerate/accel_1proc.yaml --gpu_ids 0 train.py \
    --entry kansas_double_160 \
    --py-config configs/OmniScene/omni_gs_160x320_VIGOR_cylinder_all.py \
    --run-id kansas

# Evaluate on the Kansas City test split
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --dataset vigor_double \
    --py-config configs/OmniScene/omni_gs_160x320_VIGOR_cylinder_all.py \
    --ckpt workdirs/kansas/latest --out-dir runs/eval_kansas
```

If training `omni_gs_160x320_VIGOR_cylinder_pixel_unifuse.py` (UniFuse depth prior), place its depth network weights under `checkpoints/` relative to the process working directory.

</details>

### Training Switches

Opt-in switches defined in [`tools/switches.py`](../tools/switches.py) are all `false` by default (pass `--switch NAME=true` or set `switches = dict(...)` in a config):

| Switch | Effect |
|---|---|
| `ddp_forward` | Runs forward through the DDP wrapper (`find_unused_parameters=True`) so gradients are synchronised across ranks; without it, each rank trains an independent replica and only rank 0 is saved |
| `loc360_interleave` | Interleaves 360Loc training sequences into one globally shuffled stream instead of iterating through one full sequence at a time |
| `depth_valid_mask` | In the 360Loc model, excludes pixels whose UniK3D prior depth lies outside `(0.45, 50.0)` m from the depth loss |

---

## Evaluation

### One-Command Reproduction (`scripts/reproduce.sh`)

[`scripts/reproduce.sh`](../scripts/reproduce.sh) downloads the selected checkpoints, `pansplat_last.ckpt`, and required evaluation archives from [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) into `hf_data/` (`--data-dir`), verifies every file against `SHA256SUMS`, extracts the archives, evaluates on `--gpus`, and writes logs + `metrics.json` to `workdirs/reproduce/<name>/` (`--out-dir`). Re-running skips already-completed checkpoints.

```bash
# Evaluate the 512x1024 joint model on GPU 0
bash scripts/reproduce.sh --only mp3d_stage4_joint_512x1024 --gpus 0

# Evaluate all five original ICLR 2026 checkpoints across 3 GPUs
bash scripts/reproduce.sh --gpus 0,1,2

# Optional: download through the hf-mirror.com mirror
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce.sh --only mp3d_stage4_joint_512x1024 --gpus 0
```

All five checkpoints take roughly 20 minutes on one RTX 4090 (~14 minutes across 3 GPUs), mostly for the 500-sample 360Loc evaluation.

### Manual `evaluate.py` Commands

`evaluate.py` runs on one GPU (`CUDA_VISIBLE_DEVICES`) and writes `<timestamp>.log`, the dumped config, and `metrics.json` to `--out-dir`. Checkpoint loading is strict by default (pass `--allow-extra PATTERN` or `--allow-partial` only when intentionally skipping extra tensors).

```bash
D="$PWD/hf_data"                         # absolute path to extracted data & checkpoints
export CYLINDERSPLAT_PANO_GRF="$D/pano_grf"
export CYLINDERSPLAT_360LOC="$D/360Loc"
export CYLINDERSPLAT_PANSPLAT_CKPT="$D/checkpoints/pansplat_backbone/pansplat_last.ckpt"
C="$D/checkpoints"
O=configs/OmniScene

# Stage 4 (512x1024 joint model): default All-views [0, 1, 2] and strict --novel-only [1]
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_512_full \
    --py-config "$O/omni_gs_160x320_mp3d_cylinder_all_512x1024.py" \
    --ckpt "$C/mp3d_stage4_joint_512x1024" --out-dir runs/eval_stage4_all

CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_512_full \
    --py-config "$O/omni_gs_160x320_mp3d_cylinder_all_512x1024.py" \
    --ckpt "$C/mp3d_stage4_joint_512x1024" --novel-only --out-dir runs/eval_stage4_novel

# Stages 1-3 & 360Loc reproduction checkpoints (add --novel-only for held-out views only)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_256 \
    --py-config "$O/omni_gs_160x320_mp3d_cylinder_pixel_256.py" \
    --ckpt "$C/mp3d_stage1_pixel_256x512" --out-dir runs/eval_stage1

CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_256 \
    --py-config "$O/omni_gs_160x320_mp3d_cylinder_volume_256.py" \
    --ckpt "$C/mp3d_stage2_volume_256x512" --out-dir runs/eval_stage2

CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_256 \
    --py-config "$O/omni_gs_160x320_mp3d_cylinder_all_256.py" \
    --ckpt "$C/mp3d_stage3_joint_256x512" --out-dir runs/eval_stage3

CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset loc360_double_256_da \
    --py-config "$O/omni_gs_160x320_360Loc_cylinder_all_256.py" \
    --ckpt "$C/loc360_finetune_256x512" --out-dir runs/eval_loc360
```

Useful optional flags on `evaluate.py`:
- `--novel-only`: score only held-out target views (omitting it scores default `All-views`).
- `--save-vis`: export rendered and ground-truth panorama PNGs per sample into `<out-dir>/<iteration>/`.
- `--save-ply`: export per-sample 3D Gaussian `.ply` files (supported on MP3D and VIGOR; refused on 360Loc).
- `--align-depth` / `--fast-ssim`: add median-scale-aligned GT depth columns (MP3D) or GPU SSIM columns alongside the standard metrics.

Original `--dataset` rows in [`configs/eval_entries.py`](../configs/eval_entries.py) (context → default `All-views` targets, with **`--novel-only`** views in bold):

| `--dataset` | Split & Metrics | Context → Targets (**`--novel-only`**) |
|---|---|---|
| `mp3d_double_512_full` / `mp3d_double_512_full_val` | MP3D, Replica, Residential (`512×1024`) test / MP3D val (full metrics) | `[0, 2]` → `[0, 1, 2]` (**`[1]`**) |
| `mp3d_double_512` | MP3D, Replica, Residential (`512×1024`) test (reduced metrics, `all_512` / `pixel_512`) | `[0, 2]` → `[0, 1, 2]` (**`[1]`**) |
| `mp3d_double_256` / `mp3d_double_256_val` | MP3D, Replica, Residential test / MP3D val (Stages 1–3) | `[0, 2]` → `[0, 1, 2]` (**`[1]`**) |
| `mp3d_single_256` | MP3D, Replica, Residential single-view (`V=1`) | `[1]` → `[0, 1, 2]` (**`[0, 2]`**) |
| `loc360_double_256_da` (`loc360_double_256`) | 360Loc `atrium` (`n=500`); PCC vs Depth Anywhere (or UniK3D prior) | `[0, 3]` → `[0, 1, 2, 3]` (**`[1, 2]`**) |
| `vigor_double` | Kansas City (`VIGOR`) test split | `[0, 2]` → `[0, 1, 2]` (**`[1]`**) |

See [`../README.md#plus-vs-baselines`](../README.md#plus-vs-baselines) for the `512×1024` benchmark comparison tables.

### `256×512` Reference Results

RTX 4090 reference metrics for the four released `256×512` checkpoints (matching `EXPECTED` in [`scripts/reproduce.sh`](../scripts/reproduce.sh); evaluated under default **`All-views`** without `--novel-only`). `Avg (n=51)` is the sample-weighted average over the five displayed splits (`10` each for M3D `2.0 / 1.5 / 1.0 m`, `18` for Replica, `3` for Residential).

**MP3D / Replica / Residential (`V=2`, `256×512`, `All-views` `[0, 1, 2]`, `WS-PSNR↑ / SSIM↑ / LPIPS↓`):**

| Checkpoint | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Avg (n=51) |
|---|---|---|---|---|---|
| `mp3d_stage1_pixel_256x512` | 22.39 / 0.814 / 0.207 | 24.97 / 0.859 / 0.147 | 28.77 / 0.922 / 0.076 | 30.60 / 27.92 | 27.37 / 0.899 / 0.114 |
| `mp3d_stage2_volume_256x512` | 21.42 / 0.710 / 0.337 | 22.98 / 0.761 / 0.279 | 25.33 / 0.826 / 0.206 | 25.60 / 27.73 | 24.34 / 0.805 / 0.239 |
| `mp3d_stage3_joint_256x512` | 23.59 / 0.825 / 0.199 | 25.65 / 0.867 / 0.144 | 29.69 / 0.933 / 0.071 | 31.11 / 28.10 | 28.11 / 0.905 / 0.110 |

**360Loc `atrium` (`V=2`, `n=500`, `256×512`, `All-views` `[0, 1, 2, 3]`, `--dataset loc360_double_256_da`):**

| Checkpoint | WS-PSNR↑ | SSIM↑ | LPIPS↓ | PCC_DA↑ |
|---|---|---|---|---|
| `loc360_finetune_256x512` | 28.86 | 0.885 | 0.101 | 0.863 |

*(Repeated runs on an RTX 4090 vary by ~`1e-6` dB due to atomic adds in the volume branch; other GPUs and CUDA/PyTorch versions may differ slightly. Full 4-decimal per-split reference numbers, including `mp3d_stage4_joint_512x1024`, are checked automatically by [`scripts/reproduce.sh`](../scripts/reproduce.sh).)*

### Evaluation Protocol Note

The original CylinderSplat paper (ICLR 2026, Tables 1–3) evaluated `evaluate.py` under its default **`All-views`** protocol:
- **MP3D / Replica / Residential (`V=2` and `V=1`):** scored over **all three views `[0, 1, 2]`** (both context and novel views). Pass **`--novel-only`** to restrict scoring to held-out novel views (`[1]` for `V=2`; `[0, 2]` for `V=1`).
- **360Loc (`atrium`, `n=500`, `V=2`):** scored over **all four frames `[0, 1, 2, 3]`** (context `[0, 3]` plus interior frames). Pass **`--novel-only`** to restrict scoring to the two held-out interior novel views **`[1, 2]`**.

Because reconstructing input views is significantly easier than synthesising unseen views, `All-views` and `--novel-only` metrics are not directly comparable; always match the protocol flag when comparing across methods (see [`../README.md#eval-protocol-note`](../README.md#eval-protocol-note)).
