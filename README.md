# CylinderSplat

<h3 align="center">[ICLR 2026] 3D Gaussian Splatting with Cylindrical Triplanes for Panoramic Novel View Synthesis</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2603.05882">Paper (arXiv 2603.05882)</a> ·
  <a href="https://huggingface.co/datasets/eacsai/CylinderSplat">Checkpoints (HF)</a> ·
  <a href="docs/CYLINDERSPLAT.md">CylinderSplat Guide</a> ·
  <a href="docs/CYLINDERSPLAT_PLUS.md">CylinderSplat+ Guide</a> ·
  <a href="baselines/README.md">Baselines Guide</a>
</p>

<a id="cylindersplat-plus"></a>
**CylinderSplat** (ICLR 2026) is a feed-forward 3D Gaussian Splatting framework that turns one or two input equirectangular panoramas into 3D Gaussians and renders novel panoramas directly with an equirectangular rasteriser, combining per-pixel Gaussians (ResNet + multi-view attention with a UniK3D depth prior) and a cylindrical tri-plane volume branch.

**CylinderSplat+** (`OmniGaussianCylTriPlane`) upgrades this pipeline into a unified, single-stage **`512×1024`** architecture supporting both single-view (`V=1`) and two-view (`V=2`) inputs across indoor (MP3D / Replica / Residential) and outdoor/real-world (360Loc) scenes with **zero ground-truth depth supervision**. It pairs a 100 m contracted cylindrical thin-shell tri-plane (`ρ ∈ [0.5, 100.0]` m, fine thin-shell refinement, two-tier foreground/background Gaussians) with a sparse, ray-angle vMF-gated pixel residual branch (`β ∈ [10, 250]`), trained end-to-end via log-space UniK3D self-calibration and confidence-weighted depth regularisation.

## Installation

Tested with Python 3.10, PyTorch 2.1.0, and CUDA 11.8 (`nvcc` required for CUDA extensions); follows [`requirements.txt`](requirements.txt) (pass `--no-build-isolation` so extensions build against the installed PyTorch; works identically with `uv venv -p 3.10` + `uv pip install`):

```bash
git clone --recursive https://github.com/wangqww/CylinderSplat.git && cd CylinderSplat
git submodule update --init --recursive      # glm, required by pano_gaussian
pip install "setuptools<70" wheel ninja
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install psutil mmengine==0.10.7
git clone --branch v2.1.0 --depth 1 https://github.com/open-mmlab/mmcv.git ../mmcv
(cd ../mmcv && MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install --no-build-isolation -e . -v)
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8"
pip install -r requirements.txt
pip install --no-build-isolation ./pano_gaussian ./simple-knn
```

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

All metrics are at **`512×1024`** (`WS-PSNR↑ / SSIM↑ / LPIPS↓` unless noted), ordered to match the ICLR 2026 paper (`M3D 2.0 m` → `1.5 m` → `1.0 m` → `Replica / Res`). `Avg (n=51)` is the sample-weighted average over the five displayed splits (`10` each for M3D `2.0 / 1.5 / 1.0 m`, `18` for Replica, `3` for Residential; `evaluate.py` also reports a `71`-sample total including two shorter baselines `m3d_0.1` and `m3d_0.25`).

**Table 1 — Two-view MP3D / Replica / Residential (`V=2`, `512×1024`, `WS-PSNR↑ / SSIM↑ / LPIPS↓`):**

**Table 1a — `All-views` `[0, 1, 2]` (ICLR 2026 paper protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Avg (n=51) |
|---|---|---|---|---|---|
| Omni-Scene\* | 21.92 / 0.788 / 0.318 | 23.82 / 0.816 / 0.280 | 26.24 / 0.862 / 0.226 | 23.57 / 24.81 | 23.89 / 0.855 / 0.243 |
| Splatter360\* (MP3D-trained; [protocol](baselines/README.md#splatter360-protocol)) | 21.93 / 0.789 / 0.310 | 23.23 / 0.820 / 0.276 | 24.11 / 0.851 / 0.242 | 23.96 / 22.22 | 23.35 / 0.844 / 0.261 |
| CylinderSplat (ICLR 2026 Paper Table 1) | 23.76 / 0.835 / 0.175 | 25.91 / 0.873 / 0.128 | 28.89 / 0.937 / 0.081 | 30.29 / 28.25 | 27.76 / 0.905 / 0.105 |
| **CylinderSplat+** | **27.78 / 0.871 / 0.165** | **31.71 / 0.926 / 0.104** | **36.08 / 0.970 / 0.045** | **37.71 / 37.00** | **34.23 / 0.946 / 0.078** |

**Table 1b — Strict `--novel-only` `[1]` (PanSplat protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res (WS) | Avg (n=51) |
|---|---|---|---|---|---|
| Omni-Scene\* | 18.86 / 0.692 / 0.406 | 21.06 / 0.742 / 0.335 | 24.22 / 0.814 / 0.251 | 21.85 / 24.41 | 21.72 / 0.803 / 0.282 |
| Splatter360\* (MP3D-trained; [protocol](baselines/README.md#splatter360-protocol)) | 17.63 / 0.638 / 0.443 | 18.88 / 0.689 / 0.379 | 20.38 / 0.773 / 0.299 | 19.99 / 18.52 | 19.30 / 0.747 / 0.340 |
| PanSplat (Paper Table 1) | 20.56 / 0.777 / 0.265 | 24.09 / 0.849 / **0.181** | **28.83 / 0.935 / 0.091** | **30.78** / 30.97 | 27.09 / 0.896 / 0.140 |
| CylinderSplat (ICLR 2026) | 19.37 / 0.687 / 0.397 | 21.91 / 0.743 / 0.287 | 26.20 / 0.864 / 0.152 | 27.88 / 26.36 | 24.62 / 0.825 / 0.217 |
| **CylinderSplat+** | **21.97 / 0.791 / 0.259** | **24.78 / 0.853 / 0.181** | 28.71 / 0.926 / 0.098 | 30.60 / **32.13** | **27.49 / 0.898 / 0.137** |

*(PanSplat quotes CVPR 2025 Table 1; our evaluation of official `nvpl49ge` matches every split within ≤ 0.02 dB, see [`baselines/README.md`](baselines/README.md#3-pansplat-mit).)*

**Table 2 — Single-view MP3D / Replica / Residential (`V=1`, `512×1024`, `WS-PSNR↑`):**

**Table 2a — `All-views` `[0, 1, 2]` (ICLR 2026 paper protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res | Avg (n=51) (WS / SSIM / LPIPS) |
|---|---|---|---|---|---|
| Omni-Scene\* (Paper Table 2) | 22.52 | 23.50 | 25.22 | 24.91 / 26.97 | 24.35 / 0.794 / 0.177 |
| Splatter360\* (Paper Table 2) | 21.81 | 22.40 | 24.15 | 24.36 / 29.73 | 23.75 / 0.739 / 0.305 |
| CylinderSplat (ICLR 2026 Paper Table 2) | 23.75 | 25.13 | 27.01 | 26.14 / 27.87 | 25.75 / **0.871 / 0.124** |
| **CylinderSplat+** | **26.60** | **27.89** | **29.68** | **30.44 / 32.65** | **29.17** / 0.867 / 0.152 |

**Table 2b — Strict `--novel-only` `[0, 2]` (PanSplat protocol):**

| Method | M3D 2.0 m | M3D 1.5 m | M3D 1.0 m | Replica / Res | Avg (n=51) (WS / SSIM / LPIPS) |
|---|---|---|---|---|---|
| PanSplat\* (Paper Table 2) | **19.72** | 20.84 | 22.43 | 23.32 / 26.59 | 22.15 / 0.725 / 0.241 |
| **CylinderSplat+** | 18.97 | **20.90** | **23.60** | **24.69 / 28.38** | **22.83 / 0.802 / 0.224** |

**Table 3 — 360Loc (`atrium`, `n=500`, `512×1024`):**

**Table 3a — `All-views` (`[0, 1, 2, 3]` for `V=2`; `[0, 1, 2]` for `V=1`):**

| Method | WS-PSNR↑ | SSIM↑ | LPIPS↓ | PCC_DA↑ |
|---|---|---|---|---|
| Omni-Scene\* (`V=2`) | 23.58 | 0.736 | 0.276 | 0.847 |
| Splatter360\* (360Loc-trained, `V=2`) | 25.21 | 0.820 | 0.190 | 0.250\* |
| PanSplat (official `ls933m5x`, `V=2`) | 28.14 | 0.860 | 0.127 | 0.394\* |
| CylinderSplat (ICLR 2026 Paper Table 3, `V=2`) | 28.35 | 0.896 | **0.095** | **0.884** |
| **CylinderSplat+** (`V=2`) | **28.41** | **0.899** | 0.105 | 0.831 |
| **CylinderSplat+** (`V=1`) | 26.11 | 0.799 | 0.169 | 0.815 |

**Table 3b — Strict `--novel-only` (`[1, 2]` for `V=2`; `[0, 2]` for `V=1`):**

| Method | WS-PSNR↑ | SSIM↑ | LPIPS↓ | PCC_DA↑ |
|---|---|---|---|---|
| Omni-Scene\* (`V=2`) | 21.67 | 0.665 | 0.330 | **0.847** |
| Splatter360\* (360Loc-trained, `V=2`) | 23.74 | 0.777 | 0.217 | 0.239\* |
| PanSplat (official `ls933m5x`, `V=2`) | 23.56 | 0.780 | 0.189 | 0.411\* |
| **CylinderSplat+** (`V=2`) | **23.78** | **0.822** | **0.173** | 0.831 |
| **CylinderSplat+** (`V=1`) | 20.40 | 0.702 | 0.247 | 0.808 |

\* PanSplat and Splatter360\* 360Loc `PCC_DA` values use different depth conventions and are not directly comparable with CylinderSplat / CylinderSplat+ / Omni-Scene\* (excluded from `PCC_DA` bolding); compare WS-PSNR / SSIM / LPIPS only.

<a id="eval-protocol-note"></a>
### Evaluation Protocol

- **`All-views` (original paper default):** `evaluate.py` without `--novel-only` scores all target views (`[0, 1, 2]` on MP3D / Replica / Residential and 360Loc `V=1`; `[0, 1, 2, 3]` on 360Loc `V=2`), matching original CylinderSplat (ICLR 2026 Tables 1–3) and PanSplat's default 360Loc protocol.
- **Strict `--novel-only`:** restricts scoring to held-out views (`[1]` for MP3D `V=2`, `[0, 2]` for `V=1`, `[1, 2]` for 360Loc `V=2`), matching PanSplat's MP3D protocol. `scripts/reproduce_plus.sh` enables `--novel-only` by default (pass `--all-views` to score all target views).
- **Metrics & scene keys:** `wspsnr` is latitude-weighted WS-PSNR (paper PSNR), `ssim` is skimage SSIM, `lpips` is VGG LPIPS, and `pcc` correlates rendered depth with Depth Anywhere (`*_da` entries on 360Loc). Scene keys: `m3d_1.0` = M3D 2.0 m, `m3d_0.75` = 1.5 m, `m3d_0.5` = 1.0 m, `replica_0.5` = Replica, `residential_0.15` = Residential.

<a id="checkpoints"></a>
## Documentation & Quick Start

| Guide | Scope |
|---|---|
| [**Original CylinderSplat (ICLR 2026)**](docs/CYLINDERSPLAT.md) | Released checkpoints, 4-stage progressive training, and evaluation (`scripts/reproduce.sh`, `evaluate.py`) |
| [**CylinderSplat+ (`512×1024`)**](docs/CYLINDERSPLAT_PLUS.md) | All four `512×1024` checkpoints, single-stage training from scratch, and evaluation (`scripts/reproduce_plus.sh`, `evaluate.py`) |
| [**Baselines (`512×1024`)**](baselines/README.md) | Omni-Scene\* (MIT, [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline)), Splatter360\* ([`eacsai/splatter360`](https://github.com/eacsai/splatter360/tree/panoramic-baseline) `panoramic-baseline` branch, adapted from [`thucz/splatter360`](https://github.com/thucz/splatter360); fine-tuned `512×1024` weights on HF [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) & adaptation branch hosted with permission from the Splatter-360 authors — [guide](baselines/README.md#splatter360-protocol)), and PanSplat (`nvpl49ge`, `ls933m5x`, MIT upstream) |

```bash
# One-command 512x1024 evaluation (auto-downloads & SHA-256 verifies checkpoints + eval data)
bash scripts/reproduce_plus.sh --model mp3d_double_512x1024           # CylinderSplat+ (--novel-only; add --all-views for All-views)
bash scripts/reproduce.sh --only mp3d_stage4_joint_512x1024 --gpus 0  # Original CylinderSplat (ICLR 2026)
```

CylinderSplat, CylinderSplat+, MIT Omni-Scene\*, and author-approved Splatter360\* checkpoints — plus the ResNet backbone initialisation [`pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) (`CYLINDERSPLAT_PANSPLAT_CKPT`, for training from scratch) — are hosted on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) with checksums in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

For faster / lower-VRAM reproduction, **`256×512`** checkpoints, training/evaluation commands, and reference results are also documented in [`docs/CYLINDERSPLAT.md`](docs/CYLINDERSPLAT.md), [`docs/CYLINDERSPLAT_PLUS.md`](docs/CYLINDERSPLAT_PLUS.md), and [`baselines/README.md`](baselines/README.md).

## Data

1. **Evaluation-only quickstart:** run `scripts/reproduce_plus.sh` or `scripts/reproduce.sh` above — they automatically download, verify, and extract the evaluation archives (`eval/{pano_grf_evalsets,360Loc_atrium}_{images,depth}.tar`) from Hugging Face into `hf_data/`.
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

## Repository Layout

| Path | Contents |
|---|---|
| `docs/CYLINDERSPLAT.md` | Training & evaluation guide for original CylinderSplat (ICLR 2026) |
| `docs/CYLINDERSPLAT_PLUS.md` | Training & evaluation guide for CylinderSplat+ (`512×1024`) |
| `baselines/README.md` | Reproduction & protocol guide for Omni-Scene\*, Splatter360\*, and PanSplat (`512×1024`) |
| `train.py`, `evaluate.py`, `configs/` | Entry points, dataset/schedule rows (`entries.py`, `eval_entries.py`), model & Accelerate configs |
| `model/`, `data/`, `builder/`, `tools/` | Models, dataloaders (`data/paths.py`), registry, metrics, and UniK3D depth-prior tool |
| `scripts/reproduce_plus.sh`, `scripts/reproduce.sh` | One-command download, SHA-256 verification, and evaluation scripts |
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
