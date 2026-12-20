# CylinderSplat

<h3 align="center">[ICLR 2026] 3D Gaussian Splatting with Cylindrical Triplanes for Panoramic Novel View Synthesis</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2603.05882">Paper (arXiv 2603.05882)</a> ·
  <a href="https://huggingface.co/datasets/eacsai/CylinderSplat">Checkpoints (HF)</a> ·
  <a href="baselines/README.md">Baselines Guide</a>
</p>

<a id="cylindersplat-plus"></a>
**CylinderSplat** (ICLR 2026) is a feed-forward 3D Gaussian Splatting framework that turns one or two input equirectangular panoramas into 3D Gaussians and renders novel panoramas directly with an equirectangular rasteriser, combining per-pixel Gaussians (ResNet + multi-view attention with a UniK3D depth prior) and a cylindrical tri-plane volume branch.

**CylinderSplat+** (`OmniGaussianCylTriPlane`) upgrades this pipeline into a unified, single-stage **`512×1024`** architecture supporting both single-view (`V=1`) and two-view (`V=2`) inputs across indoor (MP3D / Replica / Residential) and outdoor/real-world (360Loc) scenes with **zero ground-truth depth supervision**. It pairs a 100 m contracted cylindrical thin-shell tri-plane (`ρ ∈ [0.5, 100.0]` m, fine thin-shell refinement, two-tier foreground/background Gaussians) with a sparse, ray-angle vMF-gated pixel residual branch (`β ∈ [10, 250]`), trained end-to-end via log-space UniK3D self-calibration and confidence-weighted depth regularisation.

## Installation

Tested with Python 3.10, PyTorch 2.1.0, and CUDA 11.8 (`nvcc` required for CUDA extensions); follows [`requirements.txt`](requirements.txt):

```bash
git clone --recursive https://github.com/wangqww/CylinderSplat.git && cd CylinderSplat
git submodule update --init --recursive      # glm, required by pano_gaussian
# inside a fresh Python 3.10 environment (conda, venv, or uv)
pip install "setuptools<70" wheel ninja
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install psutil mmengine==0.10.7
git clone --branch v2.1.0 --depth 1 https://github.com/open-mmlab/mmcv.git ../mmcv
(cd ../mmcv && MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install --no-build-isolation -e . -v)
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8"
pip install -r requirements.txt
pip install --no-build-isolation ./pano_gaussian ./simple-knn
```

Pass `--no-build-isolation` for `mmcv`, `pytorch3d`, `pano_gaussian`, and `simple-knn` so they build against the installed PyTorch (works identically with `uv venv -p 3.10` + `uv pip install`).

<details><summary>Docker setup</summary>

[`docker/Dockerfile`](docker/Dockerfile) runs the same build on `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel`:

```bash
git submodule update --init --recursive
docker build -f docker/Dockerfile -t cylindersplat .
docker run --gpus all --ipc=host -it -v "$PWD":/workspace -v /path/to/data:/path/to/data cylindersplat
```

</details>

<a id="plus-vs-baselines"></a>
## Results (512×1024)

All metrics are at **`512×1024`** (`WS-PSNR↑ / SSIM↑ / LPIPS↓` unless noted), ordered to match the ICLR 2026 paper (`M3D 2.0 m` → `1.5 m` → `1.0 m` → `Replica / Res`). `Total n=71` averages all 71 PanoGRF test tuples (`m3d` `{0.1, 0.25, 0.5, 0.75, 1.0}`, `Replica`, `Residential`).

**Table 1 — Two-view MP3D / Replica / Residential (`V=2`, `512×1024`, `WS-PSNR↑ / SSIM↑ / LPIPS↓`):**

**Table 1a — `All-views` `[0, 1, 2]` (ICLR 2026 paper protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Total `n=71` |
|---|---|---|---|---|---|
| Omni-Scene\* | 21.92 / 0.788 / 0.318 | 23.82 / 0.816 / 0.280 | 26.24 / 0.862 / 0.226 | 23.57 / 24.81 | 24.44 / 0.859 / 0.238 |
| Splatter360 (official `hm3d.ckpt`, zero-shot; [protocol](baselines/README.md#splatter360-protocol)) | 24.50 / 0.860 / 0.202 | 26.21 / 0.875 / 0.172 | 28.99 / 0.919 / 0.123 | 30.88 / 30.75 | 29.30 / 0.922 / 0.123 |
| CylinderSplat (ICLR 2026 Paper Table 1) | 23.76 / 0.835 / 0.175 | 25.91 / 0.873 / 0.128 | 28.89 / 0.937 / 0.081 | 30.29 / 28.25 | — |
| **CylinderSplat+** | **27.78 / 0.871 / 0.165** | **31.71 / 0.926 / 0.104** | **36.08 / 0.970 / 0.045** | **37.71 / 37.00** | **35.32 / 0.957 / 0.064** |

**Table 1b — Strict `--novel-only` `[1]` (PanSplat protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Total `n=71` |
|---|---|---|---|---|---|
| Omni-Scene\* | 18.86 / 0.692 / 0.406 | 21.06 / 0.742 / 0.335 | 24.22 / 0.814 / 0.251 | 21.85 / 24.41 | 22.84 / 0.819 / 0.267 |
| Splatter360 (official `hm3d.ckpt`, zero-shot; [protocol](baselines/README.md#splatter360-protocol)) | 21.27 / 0.758 / 0.296 | 23.83 / 0.822 / 0.225 | 27.22 / 0.887 / 0.147 | 29.34 / 30.83 | 27.77 / 0.891 / 0.153 |
| PanSplat (Paper Table 1 / official `nvpl49ge`) | 20.56 / 0.777 / 0.265 | 24.09 / 0.849 / **0.181** | **28.83 / 0.935 / 0.091** | **30.78** / 30.97 | 28.51 / 0.911 / 0.120 |
| **CylinderSplat+** | **21.97 / 0.791 / 0.259** | **24.78 / 0.853 / 0.181** | 28.71 / 0.926 / 0.098 | 30.60 / **32.13** | **28.83 / 0.915 / 0.115** |

*(PanSplat per-bucket columns quote CVPR 2025 Table 1; `Total n=71` is evaluated from official `nvpl49ge`, which matches the five paper buckets within ≤ 0.02 dB.)*

**Table 2 — Single-view MP3D / Replica / Residential (`V=1`, `512×1024`, `WS-PSNR↑`):**

| Method & Protocol | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res | Total `n=71` (WS / SSIM / LPIPS) |
|---|---|---|---|---|---|
| Omni-Scene\* (Paper Table 2, `All-views`) | 22.52 | 23.50 | 25.22 | 24.91 / 26.97 | — |
| Splatter360\* (Paper Table 2, `All-views`) | 21.81 | 22.40 | 24.15 | 24.36 / 29.73 | — |
| CylinderSplat (Paper Table 2, `All-views`) | 23.75 | 25.13 | 27.01 | 26.14 / 27.87 | — |
| **CylinderSplat+** (`All-views` `[0, 1, 2]`) | **26.60** | **27.89** | **29.68** | **30.44 / 32.65** | **30.15 / 0.886 / 0.128** |
| PanSplat\* (Paper Table 2, `--novel-only`) | **19.72** | 20.84 | 22.43 | 23.32 / 26.59 | — |
| **CylinderSplat+** (`--novel-only` `[0, 2]`) | 18.97 | **20.90** | **23.60** | **24.69 / 28.38** | **24.30 / 0.831 / 0.189** |

*(Bold marks the best result within each protocol: `All-views` `[0, 1, 2]` vs. strict `--novel-only` `[0, 2]`.)*

**Table 3 — 360Loc (`atrium`, `n=500`, `512×1024`, `WS-PSNR↑ / SSIM↑ / LPIPS↓ / PCC_DA↑`):**

| Method & Views | `--novel-only` (`[1, 2]` for `V=2`; `[0, 2]` for `V=1`) | `All-views` (`[0, 1, 2, 3]` for `V=2`; `[0, 1, 2]` for `V=1`) |
|---|---|---|
| Omni-Scene\* (`V=2`) | 21.67 / 0.665 / 0.330 / **0.847** | 23.58 / 0.736 / 0.276 / 0.847 |
| PanSplat (official `ls933m5x`, `V=2`) | 23.56 / 0.780 / 0.189 / 0.411\* | 28.14 / 0.860 / 0.127 / 0.394\* |
| CylinderSplat (ICLR 2026 Paper Table 3, `V=2`) | — | 28.35 / 0.896 / **0.095 / 0.884** |
| **CylinderSplat+** (`V=2`) | **23.78 / 0.822 / 0.173** / 0.831 | **28.41 / 0.899** / 0.105 / 0.831 |
| **CylinderSplat+** (`V=1`) | 20.40 / 0.702 / 0.247 / 0.808 | 26.11 / 0.799 / 0.169 / 0.815 |

\* PanSplat's `PCC_DA` is computed on true radial depth with a nadir flip and is not comparable with the other rows; compare WS-PSNR / SSIM / LPIPS only.

<a id="eval-protocol-note"></a>
### Evaluation Protocol

- **`All-views` (original paper default):** `evaluate.py` without `--novel-only` scores all target views (`[0, 1, 2]` on MP3D / Replica / Residential and 360Loc `V=1`; `[0, 1, 2, 3]` on 360Loc `V=2`), matching original CylinderSplat (ICLR 2026 Tables 1–3) and PanSplat's default 360Loc protocol.
- **Strict `--novel-only`:** restricts scoring to held-out views (`[1]` for MP3D `V=2`, `[0, 2]` for `V=1`, `[1, 2]` for 360Loc `V=2`), matching PanSplat's MP3D protocol. `scripts/reproduce_plus.sh` enables `--novel-only` by default (pass `--all-views` to score all target views).
- **Metrics & scene keys:** `wspsnr` is latitude-weighted WS-PSNR (paper PSNR), `ssim` is skimage SSIM, `lpips` is VGG LPIPS, and `pcc` correlates rendered depth with Depth Anywhere (`*_da` entries on 360Loc). Scene keys: `m3d_1.0` = M3D 2.0 m, `m3d_0.75` = 1.5 m, `m3d_0.5` = 1.0 m, `replica_0.5` = Replica, `residential_0.15` = Residential.

## Checkpoints

All four CylinderSplat+ `512×1024` checkpoints are hosted on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) under `checkpoints/cylindersplat_plus/<name>/model.safetensors` (`89.6 MB` each, self-contained for evaluation; checksums in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS)):

| `<name>` | Setting | Step | Config (`configs/OmniScene/cylindersplat_plus/`) | Eval `--dataset` | Download |
|---|---|---|---|---|---|
| `mp3d_double_512x1024` | MP3D, `V=2` | 22500 | `cylindersplat_plus_mp3d_double_512x1024.py` | `plus_mp3d_double_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_double_512x1024/model.safetensors) |
| `mp3d_single_512x1024` | MP3D, `V=1` | 15012 | `cylindersplat_plus_mp3d_single_512x1024.py` | `plus_mp3d_single_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_single_512x1024/model.safetensors) |
| `loc360_double_512x1024` | 360Loc, `V=2` | 13008 | `cylindersplat_plus_loc360_double_512x1024.py` | `loc360_double_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_double_512x1024/model.safetensors) |
| `loc360_single_512x1024` | 360Loc, `V=1` | 17344 | `cylindersplat_plus_loc360_single_512x1024.py` | `loc360_single_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_single_512x1024/model.safetensors) |

**Backbone initialisation (`pansplat_last.ckpt`):** training from scratch initialises the ResNet backbone from [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) via `CYLINDERSPLAT_PANSPLAT_CKPT` (not needed for CylinderSplat+ evaluation).

## Data

1. **Evaluation-only quickstart:** skip directly to `scripts/reproduce_plus.sh` under [Evaluation](#evaluation) — it automatically downloads, verifies, and extracts the evaluation archives (`eval/{pano_grf_evalsets,360Loc_atrium}_{images,depth}.tar`) from Hugging Face into `hf_data/`.
2. **Full training data:** download *PanoGRF Data* (`pano_grf_lr.tar`) and *360Loc Data* per PanSplat's [Data Preparation](https://github.com/chengzhag/PanSplat?tab=readme-ov-file#-data-preparation), then extract the UniK3D and Depth Anywhere archives from [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) into each dataset root:

   | Archive | Contents | Needed for |
   |---|---|---|
   | [`eval/pano_grf_evalsets_depth.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/eval/pano_grf_evalsets_depth.tar) (2.2 GB) | MP3D test/val: `depth_anywhere.png`, `depth_metric.npy`, `depth_conf.npy` | MP3D eval & val |
   | [`eval/360Loc_atrium_depth.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/eval/360Loc_atrium_depth.tar) (11.4 GB) | 360Loc `atrium`: `depth_metric/`, `depthanywhere/` | 360Loc eval |
   | [`train/pano_grf_train_unik3d.part00.tar.xz`](https://huggingface.co/datasets/eacsai/CylinderSplat/tree/main/train) … `part09` (146 GB) | MP3D train: `depth_metric.npy`, `depth_conf.npy` | MP3D training |
   | [`train/pano_grf_train_depth_anywhere.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/pano_grf_train_depth_anywhere.tar) (3.4 GB) | MP3D train: `depth_anywhere.png` | MP3D training |
   | [`train/360Loc_train_unik3d.tar.xz`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/360Loc_train_unik3d.tar.xz) (17 GB) | `concourse`, `hall`, `piatrium`: `depth_metric/` | 360Loc training |
   | [`train/360Loc_train_depth_anywhere.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/360Loc_train_depth_anywhere.tar) (0.5 GB) | `concourse`, `hall`, `piatrium`: `depthanywhere/` | Optional |

   ```bash
   cd /path/to/pano_grf && tar -xf pano_grf_evalsets_depth.tar && tar -xf pano_grf_train_depth_anywhere.tar
   for f in pano_grf_train_unik3d.part*.tar.xz; do xz -T0 -dc "$f" | tar -x; done
   cd /path/to/360Loc   && tar -xf 360Loc_atrium_depth.tar && xz -T0 -dc 360Loc_train_unik3d.tar.xz | tar -x
   ```

3. **Environment variables** (read via [`data/paths.py`](data/paths.py); use absolute paths):

   | Variable | Purpose |
   |---|---|
   | `CYLINDERSPLAT_PANO_GRF` | PanoGRF root (`png_render_*` folders) for all MP3D / Replica / Residential entries |
   | `CYLINDERSPLAT_360LOC` | 360Loc root (`atrium`, `concourse`, `hall`, `piatrium`) for all 360Loc entries |
   | `CYLINDERSPLAT_PANSPLAT_CKPT` | Path to `pansplat_last.ckpt` for training from scratch (unused by CylinderSplat+ eval) |
   | `CYLINDERSPLAT_NUM_WORKERS` | Optional `train.py` worker override (**must be `<= 1` for 360Loc** `IterableDataset`) |
   | `CYLINDERSPLAT_RUNS_ROOT` | Optional output root for `train.py` / `evaluate.py` (default: `workdirs/`) |

<details><summary>Directory layouts &amp; generating UniK3D depth priors</summary>

```text
# PanoGRF (3 views/tuple: V=2 takes [0, 2], V=1 takes [1])
<pano_grf>/png_render_{train,val}_1024x512_seq_len_3_m3d_dist_0.5/<scene>/<view>/
<pano_grf>/png_render_test_1024x512_seq_len_3_<name>_dist_<d>/<scene>/<view>/
        # m3d_dist_{0.1,0.25,0.5,0.75,1.0}, residential_dist_0.15, replica_dist_0.5
        rgb.png, rot.txt, tran.txt, depth_anywhere.png, depth_metric.npy, depth_conf.npy

# 360Loc (train: concourse, hall, piatrium; test: atrium)
<360Loc>/<location>/{mapping,query_360}/<sequence with "360">/
        camera_pose.json, image/<frame>.jpg, depth_metric/<frame>_{depth,conf}.npy, depthanywhere/<frame>_depth_anywhere.png
```

[`tools/prepare_unik3d_depth.py`](tools/prepare_unik3d_depth.py) regenerates the UniK3D ViT-L depth priors (requires a separate Python ≥ 3.11 / PyTorch ≥ 2.4 environment):

```bash
python3.11 -m venv ~/venvs/unik3d
git clone https://github.com/lpiccinelli-eth/UniK3D ../UniK3D
~/venvs/unik3d/bin/pip install -e ../UniK3D --extra-index-url https://download.pytorch.org/whl/cu121
U=~/venvs/unik3d/bin/python
$U tools/prepare_unik3d_depth.py --dataset mp3d   --data-root /path/to/pano_grf --out-root /path/to/pano_grf_depth
$U tools/prepare_unik3d_depth.py --dataset loc360 --data-root /path/to/360Loc   --out-root /path/to/360Loc_depth
rsync -a /path/to/pano_grf_depth/ /path/to/pano_grf/
```

</details>

## Evaluation

### One-command reproduction

`scripts/reproduce_plus.sh` downloads the requested `512×1024` checkpoint(s) and eval data, verifies SHA-256 against `SHA256SUMS`, runs `evaluate.py --novel-only --strict-load`, and prints reproduced vs. reference metrics:

```bash
# Single-GPU strict --novel-only evaluation
bash scripts/reproduce_plus.sh --model mp3d_double_512x1024
bash scripts/reproduce_plus.sh --model mp3d_single_512x1024
bash scripts/reproduce_plus.sh --model loc360_double_512x1024

# 3-GPU parallel run (append ,loc360_single_512x1024 for all four; HF_ENDPOINT is optional)
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce_plus.sh \
    --model mp3d_double_512x1024,mp3d_single_512x1024,loc360_double_512x1024 --gpus 0,1,2

# Evaluate all target views instead of strict --novel-only
bash scripts/reproduce_plus.sh --model mp3d_double_512x1024 --all-views
```

### Manual single-GPU `evaluate.py`

`evaluate.py` writes logs, the dumped config, and `metrics.json` to `--out-dir` (`--strict-load` is default; omit `--novel-only` to evaluate `All-views`, and add `--save-vis` / `--save-ply` for PNG / PLY exports):

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf CYLINDERSPLAT_360LOC=/path/to/360Loc
CK=hf_data/checkpoints/cylindersplat_plus
P=configs/OmniScene/cylindersplat_plus

# MP3D / Replica / Residential (512x1024, n=71)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset plus_mp3d_double_512 \
    --py-config $P/cylindersplat_plus_mp3d_double_512x1024.py --ckpt $CK/mp3d_double_512x1024 \
    --strict-load --novel-only --out-dir workdirs/eval_plus/mp3d_double_512x1024_novel
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset plus_mp3d_single_512 \
    --py-config $P/cylindersplat_plus_mp3d_single_512x1024.py --ckpt $CK/mp3d_single_512x1024 \
    --strict-load --novel-only --out-dir workdirs/eval_plus/mp3d_single_512x1024_novel

# 360Loc atrium (512x1024, n=500, Depth Anywhere PCC)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset loc360_double_512_da \
    --py-config $P/cylindersplat_plus_loc360_double_512x1024.py --ckpt $CK/loc360_double_512x1024 \
    --strict-load --novel-only --out-dir workdirs/eval_plus/loc360_double_512x1024_novel
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset loc360_single_512_da \
    --py-config $P/cylindersplat_plus_loc360_single_512x1024.py --ckpt $CK/loc360_single_512x1024 \
    --strict-load --novel-only --out-dir workdirs/eval_plus/loc360_single_512x1024_novel
```

## Training

CylinderSplat+ trains in a single stage from scratch (`resume_from = False`) on 4 GPUs with [`configs/accelerate/accel_4proc.yaml`](configs/accelerate/accel_4proc.yaml) (`--gpu_ids` selects GPUs). Learning rate follows `lr = 1.7678e-4 · √B_global` (OneCycle); `CYLINDERSPLAT_PANSPLAT_CKPT` initialises the ResNet backbone:

| `--entry` | `--py-config` (`configs/OmniScene/cylindersplat_plus/`) | `coarse_hw` | Epochs | bs / GPU (`B_global`) | `lr` | Steps |
|---|---|---|---|---|---|---|
| `plus_mp3d_double_512` | `cylindersplat_plus_mp3d_double_512x1024.py` | `(128, 256)` | 18 | 4 (16) | `7.071e-4` | 22500 |
| `plus_mp3d_single_512` | `cylindersplat_plus_mp3d_single_512x1024.py` | `(128, 256)` | 18 | 6 (24) | `8.660e-4` | 15012 |
| `plus_loc360_double_512` | `cylindersplat_plus_loc360_double_512x1024.py` | `(128, 256)` | 16 | 4 (16) | `7.071e-4` | 13008 |
| `plus_loc360_single_512` | `cylindersplat_plus_loc360_single_512x1024.py` | `(64, 128)` | 16 | 3 (12) | `6.124e-4` | 17344 |

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
P=configs/OmniScene/cylindersplat_plus
L="accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py"   # add --gpu_ids 0,1,2,3 as needed
# MP3D / Replica / Residential (512x1024)
$L --entry plus_mp3d_double_512 --py-config $P/cylindersplat_plus_mp3d_double_512x1024.py --run-id plus_mp3d_double_512 --save-final
$L --entry plus_mp3d_single_512 --py-config $P/cylindersplat_plus_mp3d_single_512x1024.py --run-id plus_mp3d_single_512 --save-final
# 360Loc (512x1024; Dataset360Loc requires CYLINDERSPLAT_NUM_WORKERS <= 1)
export CYLINDERSPLAT_NUM_WORKERS=1
$L --entry plus_loc360_double_512 --py-config $P/cylindersplat_plus_loc360_double_512x1024.py --run-id plus_loc360_double_512 --save-final
$L --entry plus_loc360_single_512 --py-config $P/cylindersplat_plus_loc360_single_512x1024.py --run-id plus_loc360_single_512 --save-final
```

`--save-final` writes `checkpoint-<steps>/model.safetensors`, matching the released `512×1024` checkpoints.

## Baselines

See [`baselines/README.md`](baselines/README.md) for the complete, license-compliant `512×1024` baseline reproduction and qualitative comparison guide:

| Baseline | Upstream Repo & License | Weights & Protocol (`512×1024`) |
|---|---|---|
| **Omni-Scene\*** | [`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene) (MIT) · adapted in [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) (`panoramic-baseline`) | Retrained MIT `512×1024` weights on HF [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) (`omniscene_mp3d_512x1024`, `omniscene_loc360_512x1024`) |
| **Splatter360** | [`thucz/splatter360`](https://github.com/thucz/splatter360) (no license file — upstream only, no code or weights mirrored) | Official upstream `hm3d.ckpt` evaluated zero-shot on MP3D ([protocol & per-bucket numbers](baselines/README.md#splatter360-protocol); no 360Loc loader upstream) |
| **PanSplat** | [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) (MIT, unmodified upstream) | Official `512×1024` checkpoints (`nvpl49ge` MP3D, `ls933m5x` 360Loc) linked directly upstream ([guide](baselines/README.md#3-pansplat-mit)) |

<details><summary>Original ICLR 2026 CylinderSplat (legacy code &amp; checkpoint)</summary>

All original ICLR 2026 CylinderSplat configs (`configs/OmniScene/`), entry rows ([`configs/entries.py`](configs/entries.py), [`configs/eval_entries.py`](configs/eval_entries.py)), and `scripts/reproduce.sh` remain untouched for backward compatibility. The original `512×1024` checkpoint (`mp3d_stage4_joint_512x1024`, step 21000) is hosted on Hugging Face ([`model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage4_joint_512x1024/model.safetensors)):

```bash
# One-command reproduction
bash scripts/reproduce.sh --only mp3d_stage4_joint_512x1024 --gpus 0

# Manual single-GPU evaluation
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset mp3d_double_512_full \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_512x1024.py \
    --ckpt hf_data/checkpoints/mp3d_stage4_joint_512x1024 --out-dir workdirs/eval_stage4
```

</details>

## Repository Layout

| Path | Contents |
|---|---|
| `train.py`, `configs/entries.py` | Training entry point, dataset/schedule rows, and weight-transfer rules |
| `evaluate.py`, `configs/eval_entries.py` | Evaluation entry point and benchmark rows |
| `configs/OmniScene/` | Model configs (`cylindersplat_plus/` for CylinderSplat+; `release/` for original ICLR 2026 recipes) |
| `configs/accelerate/` | Accelerate multi-GPU launch configs (`accel_4proc.yaml`, etc.) |
| `model/`, `data/`, `builder/`, `tools/` | Models, dataloaders (`data/paths.py`), registry, metrics, and UniK3D depth-prior tool |
| `scripts/reproduce_plus.sh`, `scripts/reproduce.sh` | One-command download, SHA-256 verification, and evaluation scripts |
| `baselines/README.md` | Reproduction guide for Omni-Scene\*, Splatter360, and PanSplat at `512×1024` |
| `pano_gaussian/`, `simple-knn/`, `tests/` | CUDA extensions (`glm` submodule) and CPU tests (`CUDA_VISIBLE_DEVICES= python -m pytest tests/`) |

## Citation

```bibtex
@inproceedings{wang2026cylindersplat,
  title     = {CylinderSplat: 3D Gaussian Splatting with Cylindrical Triplanes for Panoramic Novel View Synthesis},
  author    = {Wang, Qiwei and Ze, Xianghui and Yu, Jingyi and Shi, Yujiao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```

## Acknowledgements

This code builds on Omni-Scene (MIT license in [`LICENSE`](LICENSE)), the 3D Gaussian Splatting rasteriser of Inria GRAPHDECO (`pano_gaussian/`, see [`pano_gaussian/LICENSE.md`](pano_gaussian/LICENSE.md); `simple-knn/`), PanSplat, TPVFormer, UniMatch, MVSplat, taming-transformers (LPIPS), and UniK3D. We thank their authors.
