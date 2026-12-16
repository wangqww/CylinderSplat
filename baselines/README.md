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
| **Omni-Scene\*** | [`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene) (MIT) | [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene) (panoramic fork) | Our retrained MIT `160×320` weights on HF `eacsai/CylinderSplat` (`MP3D`, `360Loc`) | Two-view (`V=2`), `160×320` |
| **Splatter360** | [`thucz/splatter360`](https://github.com/thucz/splatter360) (No license file) | Upstream repo only (not mirrored) | Official upstream `hm3d.ckpt` (`512×1024`, zero-shot on MP3D) | Fixed 4-view input (`context_indices=[0, 1, 1, 2]`, see note below) |
| **PanSplat** | [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) (MIT) | Upstream repo (`512×1024`) + [`eacsai/PanSplat`](https://github.com/eacsai/PanSplat) (`256×512` configs) | Official `512×1024` (`nvpl49ge`, `ls933m5x`) + our retrained MIT `256×512` MP3D on HF `eacsai/CylinderSplat` | Upstream MP3D `[1]` (novel-only) vs. all-views `[0, 1, 2]` |

---

## 1. Omni-Scene\* (MIT)

**Upstream credit.** Omni-Scene was developed by Dongxu Wei, Zhiqi Li, and Peidong Liu ([`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene), MIT License). Because the original repository targets multi-camera perspective driving scenes (nuScenes), **Omni-Scene\*** denotes our panoramic adaptation trained at `160×320` equirectangular resolution.

**Panoramic adaptation fork.** Our MIT-licensed panoramic fork is publicly available at [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene). It adapts Omni-Scene's Cartesian volume + pixel branches to equirectangular panoramas using the panoramic Gaussian rasteriser (`configs/OmniScene/omni_gs_160x320_mp3d.py`, `configs/OmniScene/omni_gs_160x320_360Loc.py`, `evaluate_mp3d_double.py`, and `evaluate_360Loc_double.py`).

**Released MIT checkpoints on Hugging Face (`eacsai/CylinderSplat`).**

| Checkpoint path in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) | Dataset & Resolution | Step | Size |
|---|---|---|---|
| [`checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors) | MP3D / Replica / Residential (`V=2`, `160×320`) | 27000 | 371 MB |
| [`checkpoints/baselines/omniscene_loc360_160x320/model.safetensors`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/omniscene_loc360_160x320/model.safetensors) | 360Loc (`V=2`, `160×320`, fine-tuned from MP3D) | 21000 | 371 MB |

Checksums are listed in [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

**Download & evaluation.**

```bash
# 1. Download our retrained MIT Omni-Scene* checkpoints from eacsai/CylinderSplat
#    (prefix with HF_ENDPOINT=https://hf-mirror.com if needed)
python - <<'EOF'
from huggingface_hub import hf_hub_download
for path in (
    "checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_160x320/model.safetensors",
):
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

# 2. Clone the panoramic Omni-Scene* fork and point the MP3D / 360Loc loader roots to your local data
git clone https://github.com/eacsai/Omni-Scene.git
cd Omni-Scene

# 3. Evaluate (place model.safetensors inside <workdir>/checkpoint-<step>/)
python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --output-dir /path/to/omniscene_mp3d_160x320 \
    --load-from checkpoint-27000

python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --output-dir /path/to/omniscene_loc360_160x320 \
    --load-from checkpoint-21000
```

---

## 2. Splatter360 (Upstream Only — No License File)

**Upstream credit & license notice.** Splatter-360 was introduced by Zheng Chen et al. (*Splatter-360: Generalizable 360° Gaussian Splatting for Wide-baseline Panoramic Images*, [arXiv:2412.06250](https://arxiv.org/abs/2412.06250), [`thucz/splatter360`](https://github.com/thucz/splatter360)). Because the upstream repository does **not** include a `LICENSE` file, we do **not** redistribute or mirror any Splatter360 code or checkpoints.

**Official code & weights.**

1. Clone the upstream repository directly: [`https://github.com/thucz/splatter360`](https://github.com/thucz/splatter360) and install its environment following its README.
2. Download the authors' official `512×1024` HM3D checkpoint (`hm3d.ckpt`, 100k steps) from the [official pretrained model link](https://drive.google.com/file/d/1v3JVll12F9ReQ71bWLnz_ca9Xd2wEnhD/view?usp=drive_link) listed in the upstream README and place it at `checkpoints/hm3d.ckpt`.

**Exact zero-shot MP3D evaluation setup.**

- The released `hm3d.ckpt` was trained on 4-view HM3D sequences (`num_views=4`) at `512×1024` using `model.encoder.shim_patch_size=8`, `model.encoder.downscale_factor=8`, and `model.encoder.depth_sampling_type="log_depth"`.
- PanoGRF test sequences (`png_render_test_1024x512_seq_len_3_<name>_dist_<d>`, spanning `m3d` distances `{0.1, 0.25, 0.5, 0.75, 1.0}`, `residential 0.15`, and `replica 0.5`) contain only 3 views (`[0, 1, 2]`).
- In our original zero-shot PanoGRF evaluation of `hm3d.ckpt`, we constructed a custom MP3D dataset adapter matching the 7 PanoGRF test splits (`image_shape: [512, 1024]`, `make_baseline_1: false`, `baseline_scale_bounds: false`, `near: 0.45`, `far: 10.0`, cubemap projection via `Equirec2Cube(512, 1024, 256)` for the monocular depth branch) with:
  - `context_indices = [0, 1, 1, 2]` (duplicating view `1` to satisfy the 4-view encoder input)
  - `target_indices = [0, 1, 2]`
- **Protocol caveat for strict novel-view comparisons:** Because `context_indices = [0, 1, 1, 2]` includes view `1` in the context set, that setup is **not** a strict novel-view-only benchmark on view `1`. If you benchmark Splatter360 under strict `--novel-only` two-view evaluation from `[0, 2] -> [1]`, form the 4-view context by duplicating only context views (e.g., `context_indices = [0, 0, 2, 2]`) and evaluate strictly on `target_indices = [1]`.

---

## 3. PanSplat (MIT)

**Upstream credit.** PanSplat was developed by Cheng Zhang, Haofei Xu, Qianyi Wu, Camilo Cruz Gambardella, Dinh Phung, and Jianfei Cai (CVPR 2025, [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat), MIT License).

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
| [`checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt) | Retrained `256×512` MP3D PanSplat baseline (`V=2`) | 100k | 357 MB |
| [`checkpoints/pansplat_backbone/pansplat_last.ckpt`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) | Retrained `256×512` MP3D PanSplat run used to initialise CylinderSplat / CylinderSplat+ backbones | 100k | 357 MB |

Our MIT fork [`eacsai/PanSplat`](https://github.com/eacsai/PanSplat) additionally provides lower-resolution configs (`pansplat-256.yaml`, `pansplat-256-360loc.yaml`, `pansplat-160.yaml`) for convenience.

### Exact Target-View Protocol (`[1]` vs. `[0, 1, 2]`)

Paying attention to the target-view set is essential for fair quantitative comparisons:

| Benchmark | Context Views | Strict Novel-Only Targets (`--novel-only`) | All-Views Targets (Original CylinderSplat default / `--all-views`) |
|---|---|---|---|
| **MP3D / Replica / Residential (`V=2`)** | `[0, 2]` | **`[1]`** (upstream PanSplat `src/dataset/dataset_mp3d.py` default) | **`[0, 1, 2]`** (averages 2 context views + 1 novel view) |
| **360Loc `atrium` (`V=2`, 500 samples)** | `[0, 3]` | **`[1, 2]`** (2 interior novel frames only) | **`[0, 1, 2, 3]`** (all 4 consecutive frames) |

- **Strict novel-view comparison (recommended):** run upstream PanSplat as-is (`target_indices = [1]` on MP3D; interior frames `[1, 2]` on 360Loc) and evaluate CylinderSplat / CylinderSplat+ with **`evaluate.py --novel-only`** (default in `scripts/reproduce_plus.sh`).
- **All-views comparison:** to match original CylinderSplat Table 1/2 (which scores `[0, 1, 2]` on MP3D and `[0, 1, 2, 3]` on 360Loc), change `target_indices` in PanSplat's dataset loader to include the context views (`[0, 1, 2]` on MP3D; `[0, 1, 2, 3]` on 360Loc), or pass `--all-views` to `scripts/reproduce_plus.sh`.

**Running PanSplat evaluation & rendering qualitative comparisons.**

```bash
git clone https://github.com/chengzhag/PanSplat.git
cd PanSplat

# MP3D 512x1024 (official nvpl49ge, strict novel-only target [1])
python -m src.main +experiment=pansplat-512 \
    ++model.weights_path=logs/nvpl49ge/checkpoints/last.ckpt \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# 360Loc 512x1024 (official ls933m5x)
python -m src.main +experiment=pansplat-512-360loc \
    ++model.weights_path=logs/ls933m5x/checkpoints/last.ckpt \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled

# MP3D 256x512 (our retrained MIT checkpoint from eacsai/CylinderSplat)
python -m src.main +experiment=pansplat-256 \
    ++model.weights_path=/path/to/checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt \
    mode=test test.compute_scores=true test.save_image=true wandb.mode=disabled
```

To generate side-by-side qualitative panoramas from CylinderSplat / CylinderSplat+ on the same test splits, pass `--save-vis` to `evaluate.py` (writes rendered and ground-truth PNGs to `--out-dir`).
