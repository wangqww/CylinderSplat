# Baseline Reproduction & Qualitative Comparison Guide

This guide documents how to reproduce and compare the three panoramic novel-view synthesis baselines evaluated alongside CylinderSplat+: **Omni-Scene\***, **Splatter360\***, and **PanSplat**. **`512×1024`** is the primary benchmark resolution matching [`README.md`](../README.md#plus-vs-baselines); **`256×512`** checkpoints, training/evaluation commands, and verified reference results are also documented below for faster, lower-VRAM reproduction.

## License & Redistribution Policy

We follow strict upstream license hygiene:

- **MIT retrained adaptations hosted by us** (`eacsai/CylinderSplat` under `checkpoints/baselines/`): `512×1024` and `256×512` weights trained by us on top of MIT-licensed codebases (**Omni-Scene\*** and our `256×512` MP3D **PanSplat** run), with full upstream attribution.
- **Unlicensed or official upstream code & weights NOT mirrored**: upstream [`thucz/splatter360`](https://github.com/thucz/splatter360) has **no `LICENSE` file**, so we do **not** mirror, fork, or redistribute Splatter360 code, dataset-adapter patches, or our retrained **Splatter360\*** checkpoints; instead, we link directly to the upstream repository and report our fair same-dataset `512×1024` training/evaluation protocol and numbers on MP3D (`n=71`) and 360Loc (`n=500`). Likewise, we do **not** re-host Cheng Zhang's official `512×1024` **PanSplat** checkpoints (`nvpl49ge`, `ls933m5x`), and instead link directly to the upstream repository and official checkpoint URLs below.
- Note that the underlying 3D Gaussian rasteriser extensions in all three methods derive from Inria GRAPHDECO's 3D Gaussian Splatting codebase and remain subject to its non-commercial research license.

## Overview

| Method | Upstream Repo & License | Code / Adaptation | Checkpoints (`512×1024` primary; `256×512` optional) | Target-View Protocol |
|---|---|---|---|---|
| **Omni-Scene\*** | [`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene) (MIT) | [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) (`panoramic-baseline` branch) | Our retrained MIT `512×1024` (primary) and `256×512` weights on HF `eacsai/CylinderSplat` (`MP3D`, `360Loc`) | Two-view (`V=2`): default all-views (`[0, 1, 2]` / `[0, 1, 2, 3]`) or `--novel-only` (`[1]` / `[1, 2]`) |
| **Splatter360\*** | [`thucz/splatter360`](https://github.com/thucz/splatter360) (No `LICENSE` file) | Upstream repo only; same-dataset MP3D & 360Loc [protocol](#splatter360-protocol) (no fork/mirror) | Retrained on MP3D & 360Loc (`512×1024` primary; `256×512` uses the same protocol); not redistributed due to missing upstream license | Two-view (`V=2`): MP3D (`n=71`, `[1]` / `[0, 1, 2]`) & 360Loc (`n=500`, `[1, 2]` / `[0, 1, 2, 3]`) |
| **PanSplat** | [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) (MIT) | Unmodified upstream repo (`512×1024` & `256×512`) | Official `512×1024` (`nvpl49ge` MP3D, `ls933m5x` 360Loc; linked) + our retrained MIT `256×512` MP3D on HF `eacsai/CylinderSplat` (no `256×512` 360Loc weight exists) | MP3D default: novel `[1]`; 360Loc default: All-4 `[0, 1, 2, 3]` (1-line edit for `[1, 2]`) |

---

## 1. Omni-Scene\* (MIT)

**Upstream credit.** Omni-Scene was developed by Dongxu Wei, Zhiqi Li, and Peidong Liu ([`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene), MIT License). Because the original repository targets multi-camera perspective driving scenes (nuScenes), **Omni-Scene\*** denotes our panoramic adaptation trained at `512×1024` (primary) and `256×512` equirectangular resolution.

**Panoramic adaptation branch.** Our MIT-licensed panoramic adaptation lives on the [`panoramic-baseline`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) branch of [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene) (pinned at commit [`ad3fe66`](https://github.com/eacsai/Omni-Scene/commit/ad3fe66513d301bb3f6e7e8b739b7c2c38339c80)). It adapts Omni-Scene's Cartesian volume + pixel branches to equirectangular panoramas (`configs/OmniScene/omni_gs_{512x1024,256x512}_{mp3d,360Loc}.py`, `train_mp3d_double.py`, `train_360Loc_double.py`, `evaluate_mp3d_double.py`, and `evaluate_360Loc_double.py`) with strict `769/769` checkpoint loading, portable CLI flags (`--ckpt`, `--data-root`, `--output-dir`, `--save-vis`, `--novel-only`, `--times-per-scene`), and per-view PNG exports.

**Released MIT `512×1024` checkpoints on Hugging Face (`eacsai/CylinderSplat`).**

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Dataset & Resolution | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors) | MP3D / Replica / Residential (`V=2`, `512×1024`; step 10000 of a 12500-step, 10-epoch schedule) | 10000 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors) | 360Loc (`V=2`, `512×1024`, trained from scratch) | 16250 | 371 MB |

Checksums are listed in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

**Download & evaluation (`512×1024`).** The Omni-Scene\* pixel branch reads precomputed UniK3D metric depth (`depth_metric.npy`, `depth_conf.npy`) as context input and computes PCC against `depth_anywhere.png`, so extract both the `*_images.tar` and `*_depth.tar` archives from `eacsai/CylinderSplat`:

```bash
# 1. Clone the panoramic-baseline branch (uses the same CUDA/PyTorch environment as CylinderSplat)
git clone -b panoramic-baseline https://github.com/eacsai/Omni-Scene.git
cd Omni-Scene

# 2. Download our retrained MIT 512x1024 Omni-Scene* checkpoints and evaluation archives from eacsai/CylinderSplat
#    (prefix with HF_ENDPOINT=https://hf-mirror.com if needed)
python - <<'EOF'
from huggingface_hub import hf_hub_download
for path in (
    "checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors",
    "eval/pano_grf_evalsets_images.tar",
    "eval/pano_grf_evalsets_depth.tar",
    "eval/360Loc_atrium_images.tar",
    "eval/360Loc_atrium_depth.tar",
):
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

mkdir -p datasets/pano_grf datasets/360Loc
tar -xf hf_data/eval/pano_grf_evalsets_images.tar -C datasets/pano_grf
tar -xf hf_data/eval/pano_grf_evalsets_depth.tar  -C datasets/pano_grf
tar -xf hf_data/eval/360Loc_atrium_images.tar     -C datasets/360Loc
tar -xf hf_data/eval/360Loc_atrium_depth.tar      -C datasets/360Loc

# 3. Evaluate MP3D / Replica / Residential at 512x1024 (V=2, n=71)
#    Default evaluates all views [0, 1, 2]; add --novel-only for strict novel view [1]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_512x1024 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_512x1024 \
    --save-vis

CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_512x1024 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_512x1024_novel \
    --novel-only \
    --save-vis

# 4. Evaluate 360Loc atrium at 512x1024 (V=2, n=500)
#    --times-per-scene defaults to 10 (50 samples); pass --times-per-scene 100 for all 500 samples
#    Default evaluates All-4 [0, 1, 2, 3]; add --novel-only for strict interior novel views [1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_512x1024 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_512x1024 \
    --times-per-scene 100 \
    --save-vis

CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_512x1024 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_512x1024_novel \
    --times-per-scene 100 \
    --novel-only \
    --save-vis
```

Each run writes `metrics.json`, stacked comparison grids (`Batch_*_Sample_*.png`), and individual rendered/GT panoramas (`views/<scene>/{pred,gt}_v*.png`) under `<output-dir>/<ckpt-tag>/`.

**Training (`512×1024`).** `train_mp3d_double.py` / `train_360Loc_double.py` (DDP via `accel_4proc.yaml`; `--batch-size` is per GPU, global batch = GPUs × `--batch-size` × `--grad-accum`; seed `1111`). Both `512×1024` models are trained from scratch (identical to `README_PANORAMIC.md` §4 of the `panoramic-baseline` branch):

| Checkpoint | GPUs × `--batch-size` × `--grad-accum` (global) | `--lr` | Epochs | Steps (released) | Initialization |
|---|---|---|---|---|---|
| `mp3d_512x1024` | 8 × 2 × 1 (`16`) | `1.6330e-4` | `10` schedule (`12500` steps) | 10000 (saved checkpoint, epoch 8 of 10) | from scratch |
| `loc360_512x1024` | 4 × 1 × 2 (`8`) | `1.1547e-4` | `10` | 16250 (end of run) | **from scratch (no `--init-from`)** |

```bash
# 512x1024 MP3D: 8 GPUs x batch 2 (global batch 16, 12500-step 10-epoch schedule; released ckpt is step 10000)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml --num_processes 8 train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py --data-root datasets/pano_grf --work-dir workdirs/mp3d_512x1024 \
    --batch-size 2 --grad-accum 1 --lr 1.6330e-4 --backbone-lr-scale 0.1 --max-epochs 10 \
    --save-freq 2500 --val-freq 2500 --val-max-batches 10 --mixed-precision bf16 \
    --use-checkpoint false --lpips-checkpoint false --lpips-max-hw 256,512 --seed 1111 --save-final

# 512x1024 360Loc: 4 GPUs x batch 1 x grad-accum 2 (global batch 8, 16250 steps), from scratch (NO --init-from)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py --data-root datasets/360Loc --work-dir workdirs/loc360_512x1024 \
    --batch-size 1 --grad-accum 2 --lr 1.1547e-4 --backbone-lr-scale 0.1 --warmup-steps 500 --max-epochs 10 \
    --save-freq 350 --val-freq 1625 --val-batch-size 1 --val-max-batches 20 --mixed-precision bf16 \
    --use-checkpoint false --lpips-checkpoint true --lpips-max-hw 256,512 --seed 1111 --save-final
```

*(Here `--lpips-max-hw 256,512` caps only the internal VGG LPIPS resolution during training; inputs, Gaussians, and rendered panoramas are `512×1024`.)*

**Reference GPU-verified `512×1024` metrics (RTX 4090, strict `769/769` load):**

| Benchmark (`V=2`, `512×1024`) | All-Views (WS-PSNR / SSIM / LPIPS / PCC) | Strict `--novel-only` (WS-PSNR / SSIM / LPIPS / PCC) |
|---|---|---|
| **MP3D / Replica / Residential `512×1024` (`n=71`)** | `24.44 / 0.859 / 0.238 / 0.860` (`[0, 1, 2]`) | `22.84 / 0.819 / 0.267 / 0.879` (`[1]`) |
| **360Loc `atrium` `512×1024` (`n=500`)** | `23.58 / 0.736 / 0.276 / 0.847` (`[0, 1, 2, 3]`) | `21.67 / 0.665 / 0.330 / 0.847` (`[1, 2]`) |

### `256×512` Reproduction (Omni-Scene\*)

For faster, lower-VRAM reproduction, we also release MIT `256×512` checkpoints on Hugging Face (`eacsai/CylinderSplat`) using the same [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) `panoramic-baseline` branch (`ad3fe66`) and the same unpacked `datasets/pano_grf` and `datasets/360Loc` archives above (the loaders resize on the fly to `256×512`).

**Released MIT `256×512` checkpoints on Hugging Face (`eacsai/CylinderSplat`):**

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Dataset & Resolution | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors) | MP3D / Replica / Residential (`V=2`, `256×512`, trained from scratch) | 12500 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_256x512/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_256x512/model.safetensors) | 360Loc (`V=2`, `256×512`, fine-tuned from MP3D `256×512`) | 10840 | 371 MB |

*(Checksums are in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS). Legacy `160×320` checkpoints `omniscene_{mp3d,loc360}_160x320` are also hosted under `checkpoints/baselines/` and documented in `README_PANORAMIC.md` of `eacsai/Omni-Scene`.)*

**Download & evaluation (`256×512`):**

```bash
# Run from the cloned Omni-Scene (panoramic-baseline) directory with datasets/{pano_grf,360Loc} extracted above
python - <<'EOF'
from huggingface_hub import hf_hub_download
for path in (
    "checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_256x512/model.safetensors",
):
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

# MP3D / Replica / Residential at 256x512 (V=2, n=71): all views [0, 1, 2] and strict novel view [1]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_256x512 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_256x512 \
    --save-vis

CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_256x512 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_256x512_novel \
    --novel-only \
    --save-vis

# 360Loc atrium at 256x512 (V=2, n=500): All-4 [0, 1, 2, 3] and strict interior novel views [1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_256x512 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_256x512 \
    --times-per-scene 100 \
    --save-vis

CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_256x512 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_256x512_novel \
    --times-per-scene 100 \
    --novel-only \
    --save-vis
```

**Training (`256×512`, 4 GPUs):** MP3D is trained from scratch, and 360Loc `256×512` is fine-tuned via `--init-from` (loads strictly with a fresh optimiser; identical to `README_PANORAMIC.md` §4 of `eacsai/Omni-Scene` `ad3fe66`):

| Checkpoint | GPUs × `--batch-size` × `--grad-accum` (global) | `--lr` | Epochs | Steps (released) | Initialization |
|---|---|---|---|---|---|
| `mp3d_256x512` | 4 × 4 × 1 (`16`) | `1.6330e-4` | `10` | 12500 (end of run) | from scratch |
| `loc360_256x512` | 4 × 3 × 1 (`12`) | `1.4142e-4` | `10` | 10840 (end of run) | `--init-from` MP3D `256×512` |

```bash
# 256x512 MP3D: 4 GPUs x batch 4 (global batch 16, 12500 steps), from scratch
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py --data-root datasets/pano_grf --work-dir workdirs/mp3d_256x512 \
    --batch-size 4 --grad-accum 1 --lr 1.6330e-4 --backbone-lr-scale 0.1 --max-epochs 10 \
    --save-freq 2500 --val-freq 2500 --val-max-batches 50 --mixed-precision bf16 --use-checkpoint false \
    --lpips-checkpoint true --seed 1111 --save-final

# 256x512 360Loc: 4 GPUs x batch 3 (global batch 12, 10840 steps), fine-tuned from MP3D 256x512
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py --data-root datasets/360Loc --work-dir workdirs/loc360_256x512 \
    --init-from workdirs/mp3d_256x512/latest --batch-size 3 --grad-accum 1 --lr 1.4142e-4 --backbone-lr-scale 0.1 \
    --max-epochs 10 --save-freq 2168 --val-freq 2168 --val-max-batches 20 --mixed-precision bf16 \
    --use-checkpoint false --lpips-checkpoint false --seed 1111 --save-final
```

**Reference GPU-verified `256×512` metrics (RTX 4090, strict `769/769` load):**

| Benchmark (`V=2`, `256×512`) | All-Views (WS-PSNR / SSIM / LPIPS / PCC) | Strict `--novel-only` (WS-PSNR / SSIM / LPIPS / PCC) |
|---|---|---|
| **MP3D / Replica / Residential `256×512` (`n=71`)** | `25.11 / 0.844 / 0.162 / 0.859` (`[0, 1, 2]`) | `23.92 / 0.808 / 0.188 / 0.872` (`[1]`) |
| **360Loc `atrium` `256×512` (`n=500`)** | `24.26 / 0.761 / 0.166 / 0.846` (`[0, 1, 2, 3]`) | `22.71 / 0.708 / 0.219 / 0.847` (`[1, 2]`) |

---

<a id="splatter360-protocol"></a>
## 2. Splatter360\* (Upstream Only — No License File)

**Upstream credit & license notice.** Splatter-360 was introduced by Zheng Chen, Chenming Wu, Zhelun Shen, Chen Zhao, Weicai Ye, Haocheng Feng, Errui Ding, and Song-Hai Zhang (*Splatter-360: Generalizable 360° Gaussian Splatting for Wide-baseline Panoramic Images*, [arXiv:2412.06250](https://arxiv.org/abs/2412.06250), [`thucz/splatter360`](https://github.com/thucz/splatter360)). Because the upstream repository has **no `LICENSE` file**, we do **not** mirror, fork, or redistribute any upstream code, dataset-adapter patches, or our retrained **Splatter360\*** checkpoints. Readers can clone [`https://github.com/thucz/splatter360`](https://github.com/thucz/splatter360) directly and apply the protocol documented below.

**Why same-dataset retraining (`Splatter360*`) instead of upstream `hm3d.ckpt`.** Upstream [`thucz/splatter360`](https://github.com/thucz/splatter360) ships **HM3D** and **Replica** dataset loaders only, together with an HM3D-trained checkpoint (`hm3d.ckpt`). Because HM3D is a different training dataset from MP3D and 360Loc, reporting upstream's `hm3d.ckpt` would be a cross-dataset evaluation rather than a fair same-dataset comparison with Omni-Scene\*, PanSplat, CylinderSplat, and CylinderSplat+. We therefore denote our same-dataset adaptation as **Splatter360\***: we add PanoGRF/MP3D and 360Loc loaders around upstream `thucz/splatter360` and train and evaluate separate `512×1024` two-view (`V=2`) models on **MP3D** and **360Loc**.

### Same-dataset `512×1024` training & evaluation protocol

Because upstream has no `LICENSE` file, we document the exact protocol below rather than distributing derivative adapter code or retrained checkpoints:

| Item | MP3D / Replica / Residential (`V=2`) | 360Loc `atrium` (`V=2`) |
|---|---|---|
| Base codebase | Upstream [`thucz/splatter360`](https://github.com/thucz/splatter360) + PanoGRF/MP3D loader | Upstream [`thucz/splatter360`](https://github.com/thucz/splatter360) + 360Loc loader |
| Training split | PanoGRF MP3D train split (`512×1024`) | 360Loc train split (`concourse`, `hall`, `piatrium`, `512×1024`; evaluated at `40k` steps) |
| Test split | HF `eval/pano_grf_evalsets_images.tar`, `n=71`: `m3d_{0.1, 0.25, 0.5, 0.75, 1.0}` (10 each), `replica_0.5` (18), `residential_0.15` (3) | HF `eval/360Loc_atrium_images.tar`, `n=500`: 5 `atrium` sequences (`100` samples each) |
| Views | Context `[0, 2]`; **Novel** `[1]`; **All** `[0, 1, 2]` | Context `[0, 3]`; **Novel** `[1, 2]`; **All** `[0, 1, 2, 3]` |
| Resolution & encoder | `512×1024` ERP; `model.encoder.downscale_factor=8` (`shim_patch_size=8`) | `512×1024` ERP; `model.encoder.downscale_factor=8` (`shim_patch_size=8`) |
| Depth range | `near=0.1`, `far=10.0` | `near=0.45`, `far=50.0` |
| Eval load & precision | Full strict load (`783/783` tensors), fp32, `0` NaN/Inf in renders | Full strict load (`783/783` tensors), fp32, `0` NaN/Inf in renders |
| Rendering & metrics | Render the six cubemap faces per target view with upstream's Gaussian decoder, stitch to `512×1024` ERP (`[U, B, L, F, R, D]` → `[F, R, B, L, U, D]`), and score with `evaluate.py` definitions: latitude-weighted WS-PSNR, SSIM (`skimage`), and LPIPS (VGG). | Same cubemap-to-ERP stitching and `evaluate.py` metric definitions; per sample the mean over target views, per bucket/sequence the mean over its samples. |

To reproduce from upstream: (1) clone and install [`https://github.com/thucz/splatter360`](https://github.com/thucz/splatter360); (2) add dataset loaders for PanoGRF tuples (`rgb.png`, `rot.txt`, `tran.txt`) and 360Loc sequences (`camera_pose.json`, `image/*.jpg`; see [Data](../README.md#data)), converting poses to upstream's camera convention (verify by rendering a context view — it should reproduce the input); (3) train at `512×1024` with `downscale_factor=8` and the depth ranges above (`near=0.1, far=10.0` on MP3D; `near=0.45, far=50.0`, `40k` steps on 360Loc), then render, stitch, and score in fp32 as in the table above.

For faster or lower-VRAM `256×512` reproduction, training and evaluation use the same upstream protocol at `image_shape=[256, 512]`.

**MP3D / Replica / Residential per-bucket results (`n=71`, `512×1024`, `WS-PSNR / SSIM / LPIPS`)** — bucket names match [`README.md`](../README.md#plus-vs-baselines) (`M3D 2.0 m` = `m3d_1.0`, `1.5 m` = `m3d_0.75`, `1.0 m` = `m3d_0.5`; the `0.2 m` / `0.5 m` buckets are `m3d_0.1` / `m3d_0.25` and only enter `Total`):

| Bucket | `n` | Novel `[1]` | All `[0, 1, 2]` |
|---|---|---|---|
| M3D 2.0 m | 10 | 17.63 / 0.638 / 0.443 | 21.93 / 0.789 / 0.310 |
| M3D 1.5 m | 10 | 18.88 / 0.689 / 0.379 | 23.23 / 0.820 / 0.276 |
| M3D 1.0 m | 10 | 20.38 / 0.773 / 0.299 | 24.11 / 0.851 / 0.242 |
| Replica | 18 | 19.99 / 0.831 / 0.264 | 23.96 / 0.891 / 0.213 |
| Residential | 3 | 18.52 / 0.714 / 0.468 | 22.22 / 0.800 / 0.402 |
| M3D 0.2 m (extra) | 10 | 18.39 / 0.790 / 0.345 | 23.10 / 0.859 / 0.269 |
| M3D 0.5 m (extra) | 10 | 20.43 / 0.825 / 0.267 | 24.41 / 0.874 / 0.229 |
| **Total** | **71** | **19.33 / 0.764 / 0.331** | **23.46 / 0.850 / 0.258** |

**360Loc `atrium` per-sequence results (`n=500`, `512×1024`, `40k` steps, `WS-PSNR / SSIM / LPIPS`):**

| Sequence | `n` | Novel `[1, 2]` | All `[0, 1, 2, 3]` |
|---|---|---|---|
| `atrium-daytime_360_0` | 100 | 22.95 / 0.791 / 0.209 | 24.53 / 0.832 / 0.183 |
| `atrium-daytime_360_1` | 100 | 22.55 / 0.704 / 0.233 | 23.74 / 0.752 / 0.208 |
| `atrium-daytime_360_2` | 100 | 23.07 / 0.685 / 0.245 | 24.15 / 0.741 / 0.221 |
| `atrium-nighttime_360_1` | 100 | 24.87 / 0.851 / 0.200 | 26.70 / 0.888 / 0.171 |
| `atrium-nighttime_360_2` | 100 | 25.25 / 0.853 / 0.198 | 26.95 / 0.888 / 0.169 |
| **Total** | **500** | **23.74 / 0.777 / 0.217** | **25.21 / 0.820 / 0.190** |

**Cross-method context (`512×1024`, `V=2`).**
- **MP3D `Total` (`n=71`):** Splatter360\* reaches `19.33 / 0.764 / 0.331` (Novel `[1]`) and `23.46 / 0.850 / 0.258` (All `[0, 1, 2]`), compared with Omni-Scene\* (`22.84 / 0.819 / 0.267` Novel, `24.44 / 0.859 / 0.238` All), PanSplat `nvpl49ge` (`28.51 / 0.911 / 0.120` Novel), and CylinderSplat+ (`28.83 / 0.915 / 0.115` Novel, `35.32 / 0.957 / 0.064` All).
- **360Loc `Total` (`n=500`):** Splatter360\* reaches `23.74 / 0.777 / 0.217` (Novel `[1, 2]`) and `25.21 / 0.820 / 0.190` (All `[0, 1, 2, 3]`), compared with Omni-Scene\* (`21.67 / 0.665 / 0.330` Novel, `23.58 / 0.736 / 0.276` All), PanSplat `ls933m5x` (`23.56 / 0.780 / 0.189` Novel, `28.14 / 0.860 / 0.127` All), and CylinderSplat+ (`23.78 / 0.822 / 0.173` Novel, `28.41 / 0.899 / 0.105` All). As with PanSplat, Splatter360\*'s 360Loc `PCC_DA` (`0.239` Novel / `0.250` All) uses a different depth convention and is not directly comparable with Omni-Scene\* / CylinderSplat+ (`0.83–0.85`); compare WS-PSNR / SSIM / LPIPS only.

---

## 3. PanSplat (MIT)

**Upstream credit.** PanSplat was developed by Cheng Zhang, Haofei Xu, Qianyi Wu, Camilo Cruz Gambardella, Dinh Phung, and Jianfei Cai (CVPR 2025, [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat), MIT License).

All evaluations below run directly in **unmodified upstream [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat)** (verified at commit `05d134b`) — no custom fork is required. Upstream `chengzhag/PanSplat` ships `+experiment=pansplat-512` (MP3D), `+experiment=pansplat-512-360loc` (360Loc), and `+experiment=pansplat-256` (MP3D `256×512`).

### Official `512×1024` Checkpoints (Upstream Links)

Download Cheng Zhang's official `512×1024` checkpoints directly from the links in [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat):

| Setting | Run ID | Official Download Link | Target Path in PanSplat |
|---|---|---|---|
| **MP3D `512×1024` (`V=2`)** | `nvpl49ge` | [Official SharePoint (`last.ckpt`)](https://monashuni-my.sharepoint.com/:u:/g/personal/cheng_zhang_monash_edu/EUSd23tEyjpIg-A6YMdrV-gBMSHG9hLk5zYC_Aq80csDig?e=0gMnFr) | `logs/nvpl49ge/checkpoints/last.ckpt` |
| **360Loc `512×1024` (`V=2`)** | `ls933m5x` | [Official SharePoint folder (`ls933m5x`)](https://monashuni-my.sharepoint.com/:f:/g/personal/cheng_zhang_monash_edu/EuGRXmSPcmpLhzLr49KPpB8BNxoQATnMJjwJSN_d6THDjA?e=Ar96F4) | `logs/ls933m5x/checkpoints/last.ckpt` |

*(Note: when training CylinderSplat / CylinderSplat+ from scratch, the ResNet backbone is initialised from [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) on `eacsai/CylinderSplat`; see [Checkpoints](../README.md#checkpoints). It is not used for PanSplat baseline evaluation.)*

### Exact Target-View Protocol (MP3D vs. 360Loc)

Upstream `chengzhag/PanSplat` (`05d134b`) uses **different default target sets** on MP3D and 360Loc. Matching the target-view set is essential for fair quantitative comparisons:

| Benchmark | Context Views | Upstream `chengzhag/PanSplat` Default | Matches CylinderSplat+ Flag | Strict Novel-Only Targets | All-Views Targets |
|---|---|---|---|---|---|
| **MP3D / Replica / Residential (`V=2`, `n=71`)** | `[0, 2]` | **`[1]`** (`src/dataset/dataset_mp3d.py:118-119`) | `--novel-only` | `[1]` *(upstream default)* | `[0, 1, 2]` |
| **360Loc `atrium` (`V=2`, `n=500`)** | `[0, 3]` | **`[0, 1, 2, 3]`** (`src/dataset/view_sampler/view_sampler_bounded.py:100-104`) | `--all-views` | `[1, 2]` *(1-line edit below)* | `[0, 1, 2, 3]` *(upstream default)* |

- **MP3D All-views `[0, 1, 2]`:** change `target_indices = torch.tensor([1])` to `torch.tensor([0, 1, 2])` at `src/dataset/dataset_mp3d.py:119`.
- **360Loc strict novel-only `[1, 2]`:** apply this 1-line edit in `src/dataset/view_sampler/view_sampler_bounded.py:100-104`:

```python
# Upstream default (All-4 [0, 1, 2, 3]):
# index_target = torch.arange(index_context_left, index_context_right + 1, device=device)

# Strict novel-only interior views [1, 2]:
index_target = torch.arange(index_context_left + 1, index_context_right, device=device)
```

### Running PanSplat `512×1024` Evaluation & Rendering Qualitative Comparisons

**Environment & data caveats:**
- Install upstream [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) following its README; **`xformers` is required** (imported directly by `multiview_transformer.py` and `ldm_unet/unet.py`).
- Evaluation images can be unpacked directly from our Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) archives:
  - `eval/pano_grf_evalsets_images.tar` for MP3D / Replica / Residential (`n=71`). This archive is clean, but if you evaluate on a macOS-touched `pano_grf` folder containing `.DS_Store` files, remove them first (`find /path/to/pano_grf -name '*DS_Store*' -delete`), because upstream `src/dataset/dataset_mp3d.py` calls `os.listdir` without filtering hidden files.
  - `eval/360Loc_atrium_images.tar` for 360Loc `atrium` (`n=500`), which preserves the original `*.jpg` frames expected by `camera_pose.json`.
- Use Hydra's `++model.weights_path=...` override (works uniformly across `pansplat-512`, `pansplat-512-360loc`, and `pansplat-256`) and pass explicit `'dataset.roots=[...]'`.

```bash
git clone https://github.com/chengzhag/PanSplat.git
cd PanSplat

# 1. 360Loc 512x1024 (official SharePoint ls933m5x/checkpoints/last.ckpt)
#    Unpacked HF eval/360Loc_atrium_images.tar (original *.jpg frames); default All-4 [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-512-360loc \
    ++model.weights_path=logs/ls933m5x/checkpoints/last.ckpt \
    'dataset.roots=[/path/to/360Loc]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# 2. MP3D 512x1024 (official SharePoint nvpl49ge/checkpoints/last.ckpt)
#    Unpacked HF eval/pano_grf_evalsets_images.tar; default target=[1] (strict novel-only)
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-512 \
    ++model.weights_path=logs/nvpl49ge/checkpoints/last.ckpt \
    'dataset.roots=[/path/to/pano_grf]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled
```

**GPU-verified `512×1024` reference results (RTX 4090, unmodified upstream `chengzhag/PanSplat` `05d134b`):**

| Setting | Checkpoint | Samples | Protocol | WS-PSNR / SSIM / LPIPS | Qualitative Output (`test.save_image=true`) |
|---|---|---|---|---|---|
| **360Loc `512×1024`** | Official SharePoint `ls933m5x/checkpoints/last.ckpt` | `n=500` | All-4 `[0, 1, 2, 3]` (default) | **28.14 / 0.860 / 0.127** (`PCC_DA` 0.394) | `color/*.png` (`512×1024`, 4 views/sample) |
| **360Loc `512×1024`** | Official SharePoint `ls933m5x/checkpoints/last.ckpt` | `n=500` | Novel-only `[1, 2]` (1-line edit) | **23.56 / 0.780 / 0.189** (`PCC_DA` 0.411) | `color/*.png` (`512×1024`, 2 views/sample) |
| **MP3D `512×1024`** | Official SharePoint `nvpl49ge/checkpoints/last.ckpt` | `n=71` | Novel-only `[1]` (default) | **28.51 / 0.911 / 0.120** | `71` `color/000001.png` (`512×1024`) |

To generate side-by-side qualitative panoramas from CylinderSplat+ on the same test splits, pass `--save-vis` to `evaluate.py` (writes rendered and ground-truth PNGs to `--out-dir`).

**Notes on these PanSplat rows.**
- **MP3D `512×1024` (`nvpl49ge`, `n=71`, strict novel-only `[1]`):** per-bucket WS-PSNR is M3D 1.0 m `28.81`, 1.5 m `24.08`, 2.0 m `20.56`, Replica `30.78`, and Residential `30.97` — matching PanSplat (CVPR 2025, Table 1) within `≤ 0.02 dB`.
- **360Loc `PCC_DA` (`ls933m5x`, `0.394` / `0.411`):** computed on true radial depth, where a nadir sign flip lowers the value; it is **not comparable** with the `0.83–0.85` PCC of Omni-Scene\* and CylinderSplat+. Compare WS-PSNR / SSIM / LPIPS only.
- Both MP3D (`n=71`, context `[0, 2]`) and 360Loc (`n=500`, context `[0, 3]`) rows align sample-for-sample with the CylinderSplat+ comparisons in [`README.md`](../README.md#plus-vs-baselines).

### `256×512` MP3D Reproduction (PanSplat)

Because upstream `chengzhag/PanSplat` publishes `512×1024` (and `2K`/`4K`) weights rather than `256×512`, we also release our MIT retrained `256×512` MP3D baseline checkpoint (trained for `100k` steps with `+experiment=pansplat-256`) on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat). It loads **`993/993`** encoder keys directly into unmodified upstream `chengzhag/PanSplat` (`05d134b`). Upstream publishes no `256×512` 360Loc config or weight, so `256×512` PanSplat reproduction covers MP3D / Replica / Residential only.

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Role | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt) | Retrained MIT `256×512` MP3D PanSplat baseline (`V=2`, loads `993/993` encoder keys in upstream PanSplat) | 100k | 357 MB |

Checksums are listed in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

**Download, evaluation, and training (`+experiment=pansplat-256`):**

```bash
# Run from the cloned upstream chengzhag/PanSplat directory
# 1. Download our retrained MIT 256x512 MP3D checkpoint from eacsai/CylinderSplat
python - <<'EOF'
from huggingface_hub import hf_hub_download
hf_hub_download(
    "eacsai/CylinderSplat",
    "checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt",
    repo_type="dataset",
    local_dir="hf_data",
)
EOF

# 2. Evaluate MP3D / Replica / Residential at 256x512 (V=2, n=71)
#    Default target=[1] (strict novel-only); edit src/dataset/dataset_mp3d.py:119 to [0, 1, 2] for All-views
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-256 \
    ++model.weights_path=hf_data/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt \
    'dataset.roots=[/path/to/pano_grf]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# 3. Train MP3D at 256x512 from scratch in upstream chengzhag/PanSplat
#    (requires upstream pretrained UniMatch & PanoGRF mono-depth weights under checkpoints/)
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-256 \
    'dataset.roots=[/path/to/pano_grf]' \
    mode=train wandb.mode=disabled
```

**GPU-verified `256×512` MP3D reference results (`chengzhag/PanSplat` `05d134b`, `993/993` encoder keys, fp32):**

| Setting | Checkpoint | Samples | Protocol | WS-PSNR / SSIM / LPIPS | Qualitative Output (`test.save_image=true`) |
|---|---|---|---|---|---|
| **MP3D `256×512`** | HF `checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt` (`993/993`) | `n=71` | Novel-only `[1]` (default) | **28.18 / 0.901 / 0.103** | `71` `color/000001.png` (`256×512`) |
| **MP3D `256×512`** | HF `checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt` (`993/993`) | `n=71` | All-views `[0, 1, 2]` (`dataset_mp3d.py:119` edit) | **27.41 / 0.899 / 0.113** | `71` `color/00000{0,1,2}.png` (`256×512`) |

**Notes on these `256×512` MP3D rows.**
- **Per-bucket WS-PSNR (`[1]` Novel / `[0, 1, 2]` All):** M3D 1.0 m `28.35 / 27.10`, 1.5 m `24.15 / 24.03`, 2.0 m `21.39 / 21.75`, Replica `30.19 / 28.96`, and Residential `30.82 / 30.66` (extra shorter-baseline splits included in `n=71`: M3D 0.2 m `31.70 / 30.88`, M3D 0.5 m `30.91 / 29.54`).
- All-views WS-PSNR (`27.41`) is slightly lower than Novel-only (`28.18`) because PanSplat is trained with novel-view supervision (`[1]`) rather than context-view reconstruction (`[0, 2]`). The `[1]` novel-only score is parity-verified on RTX 4090 (`≤ 0.001 dB` difference across runs).
