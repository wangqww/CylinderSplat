# Baseline Reproduction & Qualitative Comparison Guide

This guide documents how to reproduce and compare the three panoramic novel-view synthesis baselines evaluated alongside CylinderSplat / CylinderSplat+: **Omni-Scene\***, **Splatter360**, and **PanSplat**.

## License & Redistribution Policy

We follow strict upstream license hygiene:

- **MIT retrained adaptations hosted by us** (`eacsai/CylinderSplat` under `checkpoints/baselines/`): weights trained by us on top of MIT-licensed codebases (**Omni-Scene\*** and our `256×512` **PanSplat** run), with full upstream attribution.
- **Unlicensed or official upstream weights NOT mirrored**: we do **not** mirror **Splatter360** code or `hm3d.ckpt` (the upstream repository has no license file) and we do **not** re-host Cheng Zhang's official `512×1024` **PanSplat** checkpoints (`nvpl49ge`, `ls933m5x`). Instead, we link directly to the upstream repositories and official checkpoint URLs below.
- Note that the underlying 3D Gaussian rasteriser extensions in all three methods derive from Inria GRAPHDECO's 3D Gaussian Splatting codebase and remain subject to its non-commercial research license.

## Overview

| Method | Upstream Repo & License | Code / Adaptation | Checkpoints & Resolution | Target-View Protocol |
|---|---|---|---|---|
| **Omni-Scene\*** | [`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene) (MIT) | [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) (`panoramic-baseline` branch) | Our retrained MIT `160×320`, `256×512` & `512×1024` weights on HF `eacsai/CylinderSplat` (`MP3D`, `360Loc`) | Two-view (`V=2`): default all-views (`[0, 1, 2]` / `[0, 1, 2, 3]`) or `--novel-only` (`[1]` / `[1, 2]`) |
| **Splatter360** | [`thucz/splatter360`](https://github.com/thucz/splatter360) (No license file) | Upstream repo only (**no code mirrored**); evaluation described as a [protocol](#splatter360-protocol) | Official upstream 2-view `hm3d.ckpt` (`512×1024`, HM3D-trained), run **zero-shot** on MP3D; no weights mirrored | Upstream `num_context_views=2`; our MP3D protocol: context `[0, 2]`, novel `[1]`, all `[0, 1, 2]`, `n=71` (no 360Loc loader upstream, so no 360Loc number) |
| **PanSplat** | [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) (MIT) | Unmodified upstream repo (`256×512` & `512×1024`) | Official `512×1024` (`nvpl49ge` MP3D, `ls933m5x` 360Loc; linked, not re-hosted) + our retrained MIT `256×512` MP3D on HF `eacsai/CylinderSplat` (no `256×512` 360Loc weight exists) | Upstream MP3D default: novel-only `[1]`; upstream 360Loc default: All-4 `[0, 1, 2, 3]` (1-line edit for `[1, 2]`) |

---

## 1. Omni-Scene\* (MIT)

**Upstream credit.** Omni-Scene was developed by Dongxu Wei, Zhiqi Li, and Peidong Liu ([`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene), MIT License). Because the original repository targets multi-camera perspective driving scenes (nuScenes), **Omni-Scene\*** denotes our panoramic adaptation trained at `160×320`, `256×512`, and `512×1024` equirectangular resolution.

**Panoramic adaptation branch.** Our MIT-licensed panoramic adaptation lives on the [`panoramic-baseline`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) branch of [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene) (pinned at commit [`ad3fe66`](https://github.com/eacsai/Omni-Scene/commit/ad3fe66513d301bb3f6e7e8b739b7c2c38339c80)). It adapts Omni-Scene's Cartesian volume + pixel branches to equirectangular panoramas across all three resolutions (`configs/OmniScene/omni_gs_{160x320,256x512,512x1024}_{mp3d,360Loc}.py`, `train_mp3d_double.py`, `train_360Loc_double.py`, `evaluate_mp3d_double.py`, and `evaluate_360Loc_double.py`) with strict `769/769` checkpoint loading, portable CLI flags (`--ckpt`, `--data-root`, `--output-dir`, `--save-vis`, `--novel-only`, `--times-per-scene`), and per-view PNG exports.

**Released MIT checkpoints on Hugging Face (`eacsai/CylinderSplat`).**

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Dataset & Resolution | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors) | MP3D / Replica / Residential (`V=2`, `160×320`) | 27000 | 371 MB |
| [`checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors) | MP3D / Replica / Residential (`V=2`, `256×512`) | 12500 | 371 MB |
| [`checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors) | MP3D / Replica / Residential (`V=2`, `512×1024`; step 10000 of a 12500-step, 10-epoch schedule) | 10000 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_160x320/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_160x320/model.safetensors) | 360Loc (`V=2`, `160×320`, fine-tuned from MP3D) | 21000 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_256x512/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_256x512/model.safetensors) | 360Loc (`V=2`, `256×512`, fine-tuned from MP3D `256×512`) | 10840 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors) | 360Loc (`V=2`, `512×1024`, trained directly on 360Loc, no `--init-from`) | 16250 | 371 MB |

Checksums are listed in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

**Download & evaluation.** The Omni-Scene\* pixel branch reads precomputed UniK3D metric depth (`depth_metric.npy`, `depth_conf.npy`) as context input and computes PCC against `depth_anywhere.png`, so extract both the `*_images.tar` and `*_depth.tar` archives from `eacsai/CylinderSplat` (replace `256x512` with `160x320` or `512x1024` as needed):

```bash
# 1. Clone the panoramic-baseline branch (uses the same CUDA/PyTorch environment as CylinderSplat)
git clone -b panoramic-baseline https://github.com/eacsai/Omni-Scene.git
cd Omni-Scene

# 2. Download our retrained MIT Omni-Scene* checkpoints and evaluation archives from eacsai/CylinderSplat
#    (prefix with HF_ENDPOINT=https://hf-mirror.com if needed)
python - <<'EOF'
from huggingface_hub import hf_hub_download
for path in (
    "checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors",
    "checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_256x512/model.safetensors",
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

# 3. Evaluate MP3D / Replica / Residential (V=2, n=71; swap 256x512 -> 160x320 or 512x1024)
#    Default evaluates all views [0, 1, 2]; add --novel-only for strict novel view [1]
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

# 4. Evaluate 360Loc atrium (V=2; swap 256x512 -> 160x320 or 512x1024)
#    --times-per-scene defaults to 10 (50 samples); pass --times-per-scene 100 for all 500 samples
#    Default evaluates All-4 [0, 1, 2, 3]; add --novel-only for strict interior novel views [1, 2]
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

Each run writes `metrics.json`, stacked comparison grids (`Batch_*_Sample_*.png`), and individual rendered/GT panoramas (`views/<scene>/{pred,gt}_v*.png`) under `<output-dir>/<ckpt-tag>/`.

**Config and checkpoint per resolution** (`--py-config` is under `configs/OmniScene/`, `--ckpt` is `hf_data/checkpoints/baselines/<ckpt>`; use `evaluate_mp3d_double.py` / `evaluate_360Loc_double.py` for MP3D / 360Loc):

| Resolution | MP3D `--py-config` / `<ckpt>` | 360Loc `--py-config` / `<ckpt>` |
|---|---|---|
| `160×320` | `omni_gs_160x320_mp3d.py` / `omniscene_mp3d_160x320` | `omni_gs_160x320_360Loc.py` / `omniscene_loc360_160x320` |
| `256×512` | `omni_gs_256x512_mp3d.py` / `omniscene_mp3d_256x512` | `omni_gs_256x512_360Loc.py` / `omniscene_loc360_256x512` |
| `512×1024` | `omni_gs_512x1024_mp3d.py` / `omniscene_mp3d_512x1024` | `omni_gs_512x1024_360Loc.py` / `omniscene_loc360_512x1024` |

The `512×1024` evaluations of the tables in [`README.md`](../README.md#plus-vs-baselines) are, for example:

```bash
# MP3D / Replica / Residential, strict novel view [1] (drop --novel-only for [0, 1, 2]); n=71
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_512x1024 \
    --data-root datasets/pano_grf --output-dir workdirs/eval_mp3d_512x1024_novel --novel-only

# 360Loc atrium, interior novel views [1, 2] (drop --novel-only for [0, 1, 2, 3]); n=500
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_512x1024 \
    --data-root datasets/360Loc --output-dir workdirs/eval_loc360_512x1024_novel \
    --times-per-scene 100 --novel-only
```

**Training.** `train_mp3d_double.py` / `train_360Loc_double.py` (4-GPU DDP via `accel_4proc.yaml`; `--batch-size` is per GPU, global batch = GPUs × `--batch-size` × `--grad-accum`; seed `1111`). Recipes of the released checkpoints (identical to `README_PANORAMIC.md` §4 of the `panoramic-baseline` branch, which holds the complete commands for every resolution):

| Checkpoint | GPUs × `--batch-size` × `--grad-accum` (global) | `--lr` | Epochs | Steps (released) | Initialization |
|---|---|---|---|---|---|
| `mp3d_160x320` | config default (`batch_size_train=6` per GPU) | `1e-4` (config) | `10` (config cap) | 27000 | from scratch |
| `mp3d_256x512` | 4 × 4 × 1 (`16`) | `1.6330e-4` | `10` | 12500 (end of run) | from scratch |
| `mp3d_512x1024` | 8 × 2 × 1 (`16`) | `1.6330e-4` | `10` schedule (`12500` steps) | 10000 (saved checkpoint, epoch 8 of 10) | from scratch |
| `loc360_160x320` | config default (`batch_size_train=6` per GPU) | `1e-4` (config) | `10` (config cap) | 21000 | `--init-from` MP3D `160×320` (inferred from an old workdir; the original launch log is not part of the release) |
| `loc360_256x512` | 4 × 3 × 1 (`12`) | `1.4142e-4` | `10` | 10840 (end of run) | `--init-from` MP3D `256×512` |
| `loc360_512x1024` | 4 × 1 × 2 (`8`) | `1.1547e-4` | `10` | 16250 (end of run) | **from scratch (no `--init-from`)** |

Only `loc360_160x320` and `loc360_256x512` are fine-tuned from MP3D; **`loc360_512x1024` is trained directly on 360Loc**. Examples (`--init-from` loads strictly with a fresh optimiser; the complete flag lists are in `README_PANORAMIC.md` §4):

```bash
# 256x512: MP3D from scratch, then 360Loc fine-tuned from it
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py --data-root datasets/pano_grf --work-dir workdirs/mp3d_256x512 \
    --batch-size 4 --grad-accum 1 --lr 1.6330e-4 --backbone-lr-scale 0.1 --max-epochs 10 \
    --save-freq 2500 --val-freq 2500 --val-max-batches 50 --mixed-precision bf16 --use-checkpoint false \
    --lpips-checkpoint true --seed 1111 --save-final
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py --data-root datasets/360Loc --work-dir workdirs/loc360_256x512 \
    --init-from workdirs/mp3d_256x512/latest --batch-size 3 --grad-accum 1 --lr 1.4142e-4 --backbone-lr-scale 0.1 \
    --max-epochs 10 --save-freq 2168 --val-freq 2168 --val-max-batches 20 --mixed-precision bf16 \
    --use-checkpoint false --lpips-checkpoint false --seed 1111 --save-final

# 512x1024 360Loc: from scratch, NO --init-from (global batch 8, 16250 steps)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py --data-root datasets/360Loc --work-dir workdirs/loc360_512x1024 \
    --batch-size 1 --grad-accum 2 --lr 1.1547e-4 --backbone-lr-scale 0.1 --warmup-steps 500 --max-epochs 10 \
    --save-freq 350 --val-freq 1625 --val-batch-size 1 --val-max-batches 20 --mixed-precision bf16 \
    --use-checkpoint false --lpips-checkpoint true --lpips-max-hw 256,512 --seed 1111 --save-final
```

For `512×1024` MP3D use 8 GPUs (`--num_processes 8`) × `--batch-size 2`, `--lr 1.6330e-4`, `--lpips-max-hw 256,512`; the released checkpoint is step 10000 of its 12500-step schedule. The `160×320` configs need `--mixed-precision no`.

**Reference GPU-verified metrics (RTX 4090, strict `769/769` load):**

| Benchmark (`V=2`) | All-Views (WS-PSNR / SSIM / LPIPS / PCC) | Strict `--novel-only` (WS-PSNR / SSIM / LPIPS / PCC) |
|---|---|---|
| **MP3D / Replica / Residential `160×320` (`n=71`)** | `24.47 / 0.831 / 0.147 / 0.862` (`[0, 1, 2]`) | `23.42 / 0.794 / 0.170 / 0.874` (`[1]`) |
| **MP3D / Replica / Residential `256×512` (`n=71`)** | `25.11 / 0.844 / 0.162 / 0.859` (`[0, 1, 2]`) | `23.92 / 0.808 / 0.188 / 0.872` (`[1]`) |
| **MP3D / Replica / Residential `512×1024` (`n=71`)** | `24.44 / 0.859 / 0.238 / 0.860` (`[0, 1, 2]`) | `22.84 / 0.819 / 0.267 / 0.879` (`[1]`) |
| **360Loc `atrium` `160×320` (`n=500`)** | `22.87 / 0.745 / 0.182 / 0.841` (`[0, 1, 2, 3]`) | `21.94 / 0.701 / 0.226 / 0.842` (`[1, 2]`) |
| **360Loc `atrium` `256×512` (`n=500`)** | `24.26 / 0.761 / 0.166 / 0.846` (`[0, 1, 2, 3]`) | `22.71 / 0.708 / 0.219 / 0.847` (`[1, 2]`) |
| **360Loc `atrium` `512×1024` (`n=500`)** | `23.58 / 0.736 / 0.276 / 0.847` (`[0, 1, 2, 3]`) | `21.67 / 0.665 / 0.330 / 0.847` (`[1, 2]`) |

---

<a id="splatter360-protocol"></a>
## 2. Splatter360 (Upstream Only — No License File)

**Upstream credit & license notice.** Splatter-360 was introduced by Zheng Chen, Chenming Wu, Zhelun Shen, Chen Zhao, Weicai Ye, Haocheng Feng, Errui Ding, and Song-Hai Zhang (*Splatter-360: Generalizable 360° Gaussian Splatting for Wide-baseline Panoramic Images*, [arXiv:2412.06250](https://arxiv.org/abs/2412.06250), [`thucz/splatter360`](https://github.com/thucz/splatter360)). Because the upstream repository has **no `LICENSE` file**, we do **not** mirror, fork or redistribute any of its code, nor any Splatter360 weights (official or retrained).

**Official upstream code & checkpoint.**

1. Clone and follow the official upstream repository directly: [`https://github.com/thucz/splatter360`](https://github.com/thucz/splatter360).
2. Download the authors' official **2-view (`num_context_views=2`)** `512×1024` HM3D checkpoint (`hm3d.ckpt`, 100k steps) from the [official pretrained model link](https://drive.google.com/file/d/1v3JVll12F9ReQ71bWLnz_ca9Xd2wEnhD/view?usp=drive_link) listed in the upstream README.

**Dataset note.** Upstream ships **HM3D** and **Replica** dataset loaders; it has no PanoGRF/MP3D loader and no 360Loc loader. We therefore report Splatter360 **only** on MP3D / Replica / Residential, and **zero-shot** (the checkpoint is trained on HM3D, while Omni-Scene\*, PanSplat-256 and CylinderSplat+ are trained on MP3D). **No Splatter360 number on 360Loc is claimed.** Our earlier retrained Splatter360 checkpoints (MP3D / 360Loc) are not released and not cited.

### Zero-shot `512×1024` evaluation protocol on MP3D (recipe, not code)

The upstream evaluator scores cubemap renders on HM3D/Replica, so a PanoGRF/MP3D evaluation needs a small adapter around the **unmodified** upstream encoder/decoder. Because upstream has no license, an adapter that edits or extends its source files would be a redistributed derivative, so we publish the exact protocol and numbers instead of the glue code. Anyone can rebuild it from upstream plus the steps below:

| Item | Value |
|---|---|
| Checkpoint | upstream `hm3d.ckpt` (2-view, `512×1024`), loaded in full (`783/783` tensors, fp32, 0 NaN/Inf in the renders) |
| Test data | the CylinderSplat PanoGRF test sets (HF `eval/pano_grf_evalsets_images.tar`), `n=71`: MP3D `m3d_{0.1, 0.25, 0.5, 0.75, 1.0}` (10 each), Replica `replica_0.5` (18), Residential `residential_0.15` (3) |
| Views | context `[0, 2]`; **novel** target `[1]`; **all** targets `[0, 1, 2]` (same as `evaluate.py --novel-only` / default) |
| Resolution | `512×1024` ERP; `model.encoder.downscale_factor=8` (and `shim_patch_size=8`) |
| Depth range | `near=0.1`, `far=10.0` |
| Rendering | render the six cubemap faces of every target view with upstream's Gaussian decoder, stitch them to an ERP image (cubemap face order `[U, B, L, F, R, D]` → `[F, R, B, L, U, D]`), compare against the `512×1024` ground-truth panorama |
| Metrics | the same metric definitions as `evaluate.py`: latitude-weighted WS-PSNR, SSIM (skimage), LPIPS (VGG); per sample the mean over its target views, per scene bucket the mean over its samples; `Total` over all `n=71` |

To rebuild the adapter: (1) install upstream and `hm3d.ckpt`; (2) read each PanoGRF test tuple (`rgb.png`, `rot.txt`, `tran.txt` per view, see [Data](../README.md#data)) and feed views `[0, 2]` to upstream's encoder in its batch format, converting poses to upstream's convention; check the conversion by rendering a context view (it must reproduce the input); (3) render, stitch and score as in the table. The result must match the numbers below.

**Per-bucket results** (`WS-PSNR / SSIM / LPIPS`; bucket names as in [`README.md`](../README.md#plus-vs-baselines): `M3D 2.0 m` = `m3d_1.0`, `1.5 m` = `m3d_0.75`, `1.0 m` = `m3d_0.5`; the `0.2 m` / `0.5 m` buckets are `m3d_0.1` / `m3d_0.25` and only enter `Total`):

| Bucket | `n` | Novel `[1]` | All `[0, 1, 2]` |
|---|---|---|---|
| M3D 2.0 m | 10 | 21.27 / 0.758 / 0.296 | 24.50 / 0.860 / 0.202 |
| M3D 1.5 m | 10 | 23.83 / 0.822 / 0.225 | 26.21 / 0.875 / 0.172 |
| M3D 1.0 m | 10 | 27.22 / 0.887 / 0.147 | 28.99 / 0.919 / 0.123 |
| Replica | 18 | 29.34 / 0.947 / 0.087 | 30.88 / 0.959 / 0.074 |
| Residential | 3 | 30.83 / 0.898 / 0.232 | 30.75 / 0.907 / 0.212 |
| M3D 0.2 m (extra) | 10 | 32.47 / 0.952 / 0.087 | 32.50 / 0.954 / 0.084 |
| M3D 0.5 m (extra) | 10 | 30.33 / 0.932 / 0.105 | 31.02 / 0.942 / 0.095 |
| **Total** | **71** | **27.77 / 0.891 / 0.153** | **29.30 / 0.922 / 0.123** |

For comparison, at the same `512×1024` and protocol: Omni-Scene\* `22.84 / 0.819 / 0.267` (Novel) and `24.44 / 0.859 / 0.238` (All); CylinderSplat+ Option A `28.83 / 0.915 / 0.115` and `35.32 / 0.957 / 0.064`. Splatter360 is evaluated zero-shot (HM3D-trained), the others are MP3D-trained, so read the Splatter360 row as an upstream-weights reference rather than a like-for-like retrain.

---

## 3. PanSplat (MIT)

**Upstream credit.** PanSplat was developed by Cheng Zhang, Haofei Xu, Qianyi Wu, Camilo Cruz Gambardella, Dinh Phung, and Jianfei Cai (CVPR 2025, [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat), MIT License).

All evaluations below run directly in **unmodified upstream [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat)** (verified at commit `05d134b`) — no custom fork is required. Upstream `chengzhag/PanSplat` already ships `+experiment=pansplat-256`, `+experiment=pansplat-512`, and `+experiment=pansplat-512-360loc`, and our Hugging Face `256×512` MP3D checkpoint loads **993/993** encoder keys directly into it.

### Official `512×1024` Checkpoints (Upstream Links)

Download Cheng Zhang's official `512×1024` checkpoints directly from the links in [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat):

| Setting | Run ID | Official Download Link | Target Path in PanSplat |
|---|---|---|---|
| **MP3D `512×1024` (`V=2`)** | `nvpl49ge` | [Official SharePoint (`last.ckpt`)](https://monashuni-my.sharepoint.com/:u:/g/personal/cheng_zhang_monash_edu/EUSd23tEyjpIg-A6YMdrV-gBMSHG9hLk5zYC_Aq80csDig?e=0gMnFr) | `logs/nvpl49ge/checkpoints/last.ckpt` |
| **360Loc `512×1024` (`V=2`)** | `ls933m5x` | [Official SharePoint folder (`ls933m5x`)](https://monashuni-my.sharepoint.com/:f:/g/personal/cheng_zhang_monash_edu/EuGRXmSPcmpLhzLr49KPpB8BNxoQATnMJjwJSN_d6THDjA?e=Ar96F4) | `logs/ls933m5x/checkpoints/last.ckpt` |

### Our Retrained MIT `256×512` MP3D Checkpoints on Hugging Face (`eacsai/CylinderSplat`)

Because upstream PanSplat publishes `512×1024` (and `2K`/`4K`) weights rather than `256×512`, we also host our MIT retrained `256×512` MP3D weights (trained for 100k steps with `+experiment=pansplat-256`):

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Role | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt) | Retrained `256×512` MP3D PanSplat baseline (`V=2`, loads `993/993` in upstream PanSplat) | 100k | 357 MB |
| [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) | Retrained `256×512` MP3D PanSplat run used to initialise CylinderSplat / CylinderSplat+ backbones | 100k | 357 MB |

### Exact Target-View Protocol (MP3D vs. 360Loc)

Upstream `chengzhag/PanSplat` (`05d134b`) uses **different default target sets** on MP3D and 360Loc. Matching the target-view set is essential for fair quantitative comparisons:

| Benchmark | Context Views | Upstream `chengzhag/PanSplat` Default | Matches CylinderSplat+ Flag | Strict Novel-Only Targets | All-Views Targets |
|---|---|---|---|---|---|
| **MP3D / Replica / Residential (`V=2`, `n=71`)** | `[0, 2]` | **`[1]`** (`src/dataset/dataset_mp3d.py:118-119`) | `--novel-only` | `[1]` *(upstream default)* | `[0, 1, 2]` |
| **360Loc `atrium` (`V=2`, `n=500`)** | `[0, 3]` | **`[0, 1, 2, 3]`** (`src/dataset/view_sampler/view_sampler_bounded.py:100-104`) | `--all-views` | `[1, 2]` *(1-line edit below)* | `[0, 1, 2, 3]` *(upstream default)* |

- **MP3D (`256×512` and `512×1024`):** upstream `src/dataset/dataset_mp3d.py:118-119` defaults to `context=[0, 2]`, **`target=[1]` (novel-only)** — matching CylinderSplat+ `--novel-only` as-is. To score all views `[0, 1, 2]` (matching `--all-views`), change `target_indices = torch.tensor([1])` to `torch.tensor([0, 1, 2])` at `src/dataset/dataset_mp3d.py:119`.
- **360Loc (`512×1024`, `n=500`):** upstream `src/dataset/view_sampler/view_sampler_bounded.py:100-104` defaults to `context=[0, 3]`, **`target=[0, 1, 2, 3]` (All-4)** — matching CylinderSplat+ `--all-views` as-is. For **strict novel-only `[1, 2]`** (matching CylinderSplat+ `--novel-only`), apply this 1-line edit in `src/dataset/view_sampler/view_sampler_bounded.py:100-104`:

```python
# Upstream default (All-4 [0, 1, 2, 3]):
# index_target = torch.arange(index_context_left, index_context_right + 1, device=device)

# Strict novel-only interior views [1, 2]:
index_target = torch.arange(index_context_left + 1, index_context_right, device=device)
```

### Running PanSplat Evaluation & Rendering Qualitative Comparisons

**Environment & data caveats:**
- Install upstream [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) following its README; **`xformers` is required** (imported directly by `multiview_transformer.py` and `ldm_unet/unet.py`).
- Evaluation images can be unpacked directly from our Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) archives:
  - `eval/pano_grf_evalsets_images.tar` for MP3D / Replica / Residential (`n=71`). This archive is clean, but if you evaluate on a macOS-touched `pano_grf` folder containing `.DS_Store` files, remove them first (`find /path/to/pano_grf -name '*DS_Store*' -delete`), because upstream `src/dataset/dataset_mp3d.py` calls `os.listdir` without filtering hidden files.
  - `eval/360Loc_atrium_images.tar` for 360Loc `atrium` (`n=500`), which preserves the original `*.jpg` frames expected by `camera_pose.json`.
- Use Hydra's `++model.weights_path=...` override (works uniformly across `pansplat-256`, `pansplat-512`, and `pansplat-512-360loc`) and pass explicit `'dataset.roots=[...]'`.

```bash
git clone https://github.com/chengzhag/PanSplat.git
cd PanSplat

# 1. MP3D 256x512 (our retrained MIT checkpoint from eacsai/CylinderSplat; loads 993/993 directly)
#    Unpacked HF eval/pano_grf_evalsets_images.tar; default target=[1] (strict novel-only)
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-256 \
    ++model.weights_path=/path/to/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt \
    'dataset.roots=[/path/to/pano_grf]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# 2. 360Loc 512x1024 (official SharePoint ls933m5x/checkpoints/last.ckpt)
#    Unpacked HF eval/360Loc_atrium_images.tar (original *.jpg frames); default All-4 [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-512-360loc \
    ++model.weights_path=logs/ls933m5x/checkpoints/last.ckpt \
    'dataset.roots=[/path/to/360Loc]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# 3. MP3D 512x1024 (official SharePoint nvpl49ge/checkpoints/last.ckpt — upstream link)
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=pansplat-512 \
    ++model.weights_path=logs/nvpl49ge/checkpoints/last.ckpt \
    'dataset.roots=[/path/to/pano_grf]' \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled
```

**GPU-verified reference results (RTX 4090, unmodified upstream `chengzhag/PanSplat` `05d134b`):**

| Setting | Checkpoint | Samples | Protocol | WS-PSNR / SSIM / LPIPS | Qualitative Output (`test.save_image=true`) |
|---|---|---|---|---|---|
| **MP3D `256×512`** | HF `checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt` (`993/993`) | `n=71` | Novel-only `[1]` (default) | **28.18 / 0.901 / 0.103** | `71` `color/000001.png` (`256×512`) |
| **360Loc `512×1024`** | Official SharePoint `ls933m5x/checkpoints/last.ckpt` | `n=500` | All-4 `[0, 1, 2, 3]` (default) | **28.14 / 0.860 / 0.127** (`PCC_DA` 0.394) | `color/*.png` (`512×1024`, 4 views/sample) |
| **360Loc `512×1024`** | Official SharePoint `ls933m5x/checkpoints/last.ckpt` | `n=500` | Novel-only `[1, 2]` (1-line edit) | **23.56 / 0.780 / 0.189** (`PCC_DA` 0.411) | `color/*.png` (`512×1024`, 2 views/sample) |
| **MP3D `512×1024`** | Official SharePoint `nvpl49ge/checkpoints/last.ckpt` | `n=71` | Novel-only `[1]` (default) | *Not re-benchmarked here; cite the PanSplat paper's own MP3D `512×1024` result* | `71` `color/000001.png` (`512×1024`) |

To generate side-by-side qualitative panoramas from CylinderSplat / CylinderSplat+ on the same test splits, pass `--save-vis` to `evaluate.py` (writes rendered and ground-truth PNGs to `--out-dir`).

**Notes on these PanSplat rows.**
- `PCC_DA` of `ls933m5x` (0.394 / 0.411) is computed on true radial depth, where a nadir sign flip lowers the value; it is **not comparable** with the 0.83–0.85 PCC of Omni-Scene\* and CylinderSplat+ on 360Loc. Compare WS-PSNR / SSIM / LPIPS only.
- PanSplat MP3D `512×1024` (`nvpl49ge`) is **cited from the PanSplat paper**, not re-run by us, and upstream publishes **no `256×512` 360Loc weight**, so no such row exists in [`README.md`](../README.md#plus-vs-baselines).
- These 360Loc numbers use `n=500` samples, context `[0, 3]`, with exact-frame alignment to the CylinderSplat+ samples; they match the PanSplat row of Table 3 in [`README.md`](../README.md#plus-vs-baselines).
