# CylinderSplat

<h3 align="center">[ICLR 2026] 3D Gaussian Splatting with Cylindrical Triplanes for Panoramic Novel View Synthesis</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2603.05882">Paper (arXiv 2603.05882)</a> ·
  <a href="https://github.com/wangqww/CylinderSplat">Code</a>
</p>

CylinderSplat is a feed-forward model that turns one or a few input panoramas into 3D Gaussians and renders new
panoramas directly with an equirectangular rasteriser. It has two branches:

- the **pixel branch** predicts per-pixel Gaussians from a ResNet + multi-view attention backbone and a UniK3D
  depth prior;
- the **volume branch** builds a cylindrical triplane around each input camera, refines it with triplane attention
  and decodes Gaussians that fill regions the inputs do not see.

`train.py` and `evaluate.py` are the only entry points. Each run selects a row of
[`configs/entries.py`](configs/entries.py) (training) or [`configs/eval_entries.py`](configs/eval_entries.py)
(evaluation) and a model config from [`configs/OmniScene/`](configs/OmniScene).

> **New in this repository:** [**CylinderSplat+**](#cylindersplat-plus) (unified 100 m cylindrical thin-shell tri-plane +
> sparse view-gated pixel residual branch, zero GT depth supervision, 8 checkpoints for `V=1`/`V=2` at `256×512` and
> `512×1024`), an explicit [**Evaluation Protocol Note**](#eval-protocol-note), and a
> [**Baseline Reproduction Guide**](baselines/README.md) for **Omni-Scene\***, **Splatter360**, and **PanSplat**. All
> original CylinderSplat code, checkpoints, and `scripts/reproduce.sh` remain unchanged.

---

## Installation

The models were trained with Python 3.10, CUDA 11.8 and PyTorch 2.1.0. Building the CUDA extensions needs the
CUDA 11.8 toolkit (`nvcc`). Follow this order, which is the one in the header of
[`requirements.txt`](requirements.txt):

```bash
git clone --recursive https://github.com/wangqww/CylinderSplat.git
cd CylinderSplat
git submodule update --init --recursive      # glm, needed to build pano_gaussian

# inside a fresh Python 3.10 environment (conda, venv or uv)
# 0. build tools (torch 2.1 needs setuptools < 70 to compile extensions)
pip install "setuptools<70" wheel ninja

# 1. PyTorch 2.1.0 + CUDA 11.8
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 2. mmcv 2.1.0 with CUDA ops, built from source
pip install psutil mmengine==0.10.7
git clone --branch v2.1.0 --depth 1 https://github.com/open-mmlab/mmcv.git ../mmcv
(cd ../mmcv && MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install --no-build-isolation -e . -v)

# 3. pytorch3d 0.7.8, built from source
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8"

# 4. pinned Python dependencies
pip install -r requirements.txt

# 5. local CUDA extensions: panorama Gaussian rasteriser and simple-knn
pip install --no-build-isolation ./pano_gaussian ./simple-knn
```

Steps 2, 3 and 5 compile against the torch installed in step 1, so they pass `--no-build-isolation`. Without it,
pip builds in an isolated environment that has no torch: pytorch3d, `pano_gaussian` and `simple-knn` then fail with
`No module named 'torch'`, and mmcv may install without its CUDA ops (`No module named 'mmcv._ext'`).
**With uv**, create the environment with `uv venv -p 3.10` and run every step with `uv pip install` and the same
flags. `pytest` (for `tests/`) is listed as optional at the end of `requirements.txt`.

**Docker.** [`docker/Dockerfile`](docker/Dockerfile) runs the same steps on
`pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel`. The image has the dependencies and the two extensions but not the
code, so mount the repository:

```bash
git submodule update --init --recursive      # before the build: the image compiles pano_gaussian
docker build -f docker/Dockerfile -t cylindersplat .
docker run --gpus all --ipc=host -it -v "$PWD":/workspace -v /path/to/data:/path/to/data cylindersplat
```

---

## Reproduce the released results

One command downloads the five checkpoints and the evaluation data (about 20 GB, and as much again once
extracted) from the Hugging Face dataset [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat),
checks their SHA-256, evaluates every checkpoint and prints the metrics next to those this code gives on an
RTX 4090:

```bash
bash scripts/reproduce.sh --gpus 0,1,2                                  # evaluations spread over the GPUs
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce.sh --gpus 0    # through the hf-mirror.com mirror
```

Downloads go to `hf_data/` (`--data-dir`) and results to `workdirs/reproduce/<name>/` (`--out-dir`);
`--only NAME,...` evaluates some of the checkpoints. A second run skips what is already done. On one RTX 4090
the five evaluations take about 20 minutes (14 on three GPUs), most of it the 360Loc test set.

---

## Checkpoints

The checkpoints are on Hugging Face, `checkpoints/<name>/model.safetensors` of
[`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat), and on OneDrive
([`dev_release_20261004`](https://1drv.ms/f/c/86d953bfc66eb903/IgCCry9vB7yVTbRvR5QKMIhPAWsS880HvFfSe8ABdaKQKZY)).
Each `<name>` directory is what `evaluate.py --ckpt` and `train.py --resume-from` take.

| `<name>` | model | how it was trained (configs in `configs/OmniScene/`) | checkpoint | download |
|---|---|---|---|---|
| `mp3d_stage1_pixel_256x512` | pixel branch, 256×512 | stage 1, `release/stage1_pixel_256_b4.py` | step 24000 (best on the validation split) | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage1_pixel_256x512/model.safetensors) · [OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQA6TUmSBMNRQp6WLuO2BCD3AaNtZGyFP_jYO_Rhlw0wEL4) |
| `mp3d_stage2_volume_256x512` | volume branch, 256×512 | stage 2 from stage 1, `release/stage2_volume_256_b4.py` | step 24000 (best on the validation split) | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage2_volume_256x512/model.safetensors) · [OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQBYPWqJO81rS7U3N0vzZfOaAZzo2wOmxVn4cQGfMgtt9LA) |
| `mp3d_stage3_joint_256x512` | joint model, 256×512 | stage 3 from stage 2, `release/stage3_all_256.py` | step 78000 (best on the validation split) | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage3_joint_256x512/model.safetensors) · [OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQDhstJnrudiQLWJ4RVIianaAbsqTMbhatRobwcAxVh2kqk) |
| `mp3d_stage4_joint_512x1024` | joint model, 512×1024 | stage 4 from stage 3, `omni_gs_160x320_mp3d_cylinder_all_512x1024.py` (run stopped at step 44000 of 50000) | step 21000 | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/mp3d_stage4_joint_512x1024/model.safetensors) · [OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQBpTaG90iA0S7v0ZOJXg2OkARgXpk5pPwCFZ-lo_9P1DPQ) |
| `loc360_finetune_256x512` | 360Loc model, 256×512 | fine-tuned from stage 3, `release/loc360_finetune_256.py` | the final weights (step 21670) | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/loc360_finetune_256x512/model.safetensors) · [OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQAddPv-EkKyQKNV66dYBCueAd5z6pSQyS9rXZSSZbb8VEw) |

SHA-256 of every file: [`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS).

**The pixel model** (`OmniGaussianCylinderPixel`, stage 1) initialises its backbone from the PanSplat checkpoint
`pansplat_last.ckpt` (the author's PanSplat run at 256×512; SHA-256
`05b893817f9605d228db20221fbf7b983b35ef9f0473b255afd8409b58782cd1`) whenever it is built, also for evaluation:
[HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/pansplat_backbone/pansplat_last.ckpt) ·
[OneDrive](https://1drv.ms/u/c/86d953bfc66eb903/IQC8bZhj4FWPRJt9U5c0KrmlAR9-KBSQfIIXZWrYh8cOR7c?e=dPhQCt).
Point `CYLINDERSPLAT_PANSPLAT_CKPT` at it (or set `backbone_ckpt=` in `model = dict(...)` of the pixel configs).

---

## Data

1. **Images and poses.** Download them as described in PanSplat's
   [Data Preparation](https://github.com/chengzhag/PanSplat?tab=readme-ov-file#-data-preparation): *PanoGRF Data*
   (`pano_grf_lr.tar`: the Matterport3D, Replica and Residential renders) and *360Loc Data* (the official 360Loc
   release).
2. **Derived depth.** The loaders also read a UniK3D depth prior and the Depth Anywhere depth that serves as the
   PCC reference; neither comes with those downloads. The Hugging Face dataset
   [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) holds the author's files
   (SHA-256 in its `SHA256SUMS`). Extract each archive inside its dataset root:

   | archive | contents | needed for |
   |---|---|---|
   | [`eval/pano_grf_evalsets_depth.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/eval/pano_grf_evalsets_depth.tar) (2.2 GB) | test and val sets: `depth_anywhere.png`, `depth_metric.npy`, `depth_conf.npy` per view | evaluation, checkpoint selection |
   | [`eval/360Loc_atrium_depth.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/eval/360Loc_atrium_depth.tar) (11.4 GB) | atrium (the test scene): `depth_metric/`, `depthanywhere/` | 360Loc evaluation |
   | [`train/pano_grf_train_unik3d.part00.tar.xz`](https://huggingface.co/datasets/eacsai/CylinderSplat/tree/main/train) … `part09` (146 GB) | train set: `depth_metric.npy`, `depth_conf.npy` per view, 2000 scenes per part | MP3D training |
   | [`train/pano_grf_train_depth_anywhere.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/pano_grf_train_depth_anywhere.tar) (3.4 GB) | train set: `depth_anywhere.png` per view | MP3D training |
   | [`train/360Loc_train_unik3d.tar.xz`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/360Loc_train_unik3d.tar.xz) (17 GB) | concourse, hall, piatrium: `depth_metric/` | 360Loc training |
   | [`train/360Loc_train_depth_anywhere.tar`](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/train/360Loc_train_depth_anywhere.tar) (0.5 GB) | concourse, hall, piatrium: `depthanywhere/` | not read by training (completeness) |

   The images and poses of the evaluation sets are there as well (`eval/pano_grf_evalsets_images.tar`,
   `eval/360Loc_atrium_images.tar`), so evaluation needs nothing else; this is what `scripts/reproduce.sh` uses.
   The four `.tar` depth archives are also in the `depth/` subfolder of the OneDrive folder.

   ```bash
   cd /path/to/pano_grf && tar -xf pano_grf_evalsets_depth.tar && tar -xf pano_grf_train_depth_anywhere.tar
   for f in pano_grf_train_unik3d.part*.tar.xz; do xz -T0 -dc "$f" | tar -x; done
   cd /path/to/360Loc   && tar -xf 360Loc_atrium_depth.tar && xz -T0 -dc 360Loc_train_unik3d.tar.xz | tar -x
   ```
3. **Point the loaders at your copies** with environment variables holding absolute paths (the defaults in
   [`data/paths.py`](data/paths.py) are the author's machine, so always set both):

   | variable | read by (through [`data/paths.py`](data/paths.py)) | used by |
   |---|---|---|
   | `CYLINDERSPLAT_PANO_GRF` | `data/mp3d_dataloader_{double_256,single_256,double_512,single_512}.py` | every `mp3d_*` / `plus_mp3d_*` training entry and evaluation `--dataset` |
   | `CYLINDERSPLAT_360LOC` | `data/loc360_dataloader_double_all_512.py`; the other 360Loc loaders (`loc360_dataloader_{512,da,single_256,single_512}.py`) import its `Dataset360Loc` and so inherit this root | every `loc360_*` / `plus_loc360_*` entry and `--dataset`, including the `*_da` ones |
   | `CYLINDERSPLAT_PANSPLAT_CKPT` | pixel-branch / ResNet backbone initialisation | training from scratch (CylinderSplat+ needs it only for training, not for evaluation) |
   | `CYLINDERSPLAT_NUM_WORKERS` | `train.py` DataLoader workers (default: the entry's value, 32 for the MP3D rows) | optional; **360Loc rows require `<= 1`** (`Dataset360Loc` is an `IterableDataset`), `1` is their default |
   | `CYLINDERSPLAT_RUNS_ROOT` | `train.py` / `evaluate.py` output root (default `workdirs/`) | optional |

   The Kansas City root is `root_dir` in `load_VIGOR_data` (`data/vigor_dataloader_double.py`) and in the
   `kansas_double_160` row of `configs/entries.py`; edit both to your copy of the data.

**Layouts.** Matterport3D / Replica / Residential (PanoGRF renders, three views per sequence; the two-view loaders
take views [0, 2] as inputs, the single-view loader view [1]):

```
<pano_grf>/png_render_{train,val}_1024x512_seq_len_3_m3d_dist_0.5/<scene>/<view>/
<pano_grf>/png_render_test_1024x512_seq_len_3_<name>_dist_<d>/<scene>/<view>/
        name_dist_d in: m3d_dist_{0.1,0.25,0.5,0.75,1.0}, residential_dist_0.15, replica_dist_0.5
<view>/ rgb.png             panorama
        rot.txt, tran.txt   camera rotation / translation
        depth.png           GT depth in mm (m3d sets)
        depth_anywhere.png  Depth Anywhere depth (the PCC reference)
        depth_metric.npy    UniK3D metric distance  } the depth prior
        depth_conf.npy      UniK3D confidence       }
```

360Loc (`train`: concourse, hall, piatrium; `val`: atrium, the test scene):

```
<360Loc>/<location>/{mapping,query_360}/<sequence with "360" in its name>/
        camera_pose.json                                   {frame file name: 4x4 camera-to-world pose}
        image/<frame>.jpg
        depth_metric/<frame>_depth.npy, <frame>_conf.npy   the UniK3D prior
        depthanywhere/<frame>_depth_anywhere.png           Depth Anywhere depth (the PCC reference)
```

Kansas City street-view panoramas (paper App. F; called `VIGOR` in the code) need
`Kansas/{train_list.txt,test_list_om.txt}` and, per road, `Ground/`, `Satellite/`, `GrdInSat_dist_dir_month_new/`
and `depth_metric/`.

**Depth prior.** [`tools/prepare_unik3d_depth.py`](tools/prepare_unik3d_depth.py) generates the UniK3D prior
(ViT-L, resolution level 9, 1024×512 spherical camera) that the released files were made with. It writes a mirrored
tree under `--out-root` that you merge into your data copy (`--in-place` writes next to the images instead). UniK3D
needs Python ≥ 3.11, torch ≥ 2.4 and numpy ≥ 2, so give it its own environment and run the tool from the
repository root with that environment's Python:

```bash
python3.11 -m venv ~/venvs/unik3d            # or: uv venv -p 3.11 ~/venvs/unik3d
git clone https://github.com/lpiccinelli-eth/UniK3D ../UniK3D
~/venvs/unik3d/bin/pip install -e ../UniK3D --extra-index-url https://download.pytorch.org/whl/cu121

U=~/venvs/unik3d/bin/python
$U tools/prepare_unik3d_depth.py --dataset mp3d   --data-root /path/pano_grf --out-root /path/pano_grf_depth
$U tools/prepare_unik3d_depth.py --dataset loc360 --data-root /path/360Loc   --out-root /path/360Loc_depth
rsync -a /path/pano_grf_depth/ /path/pano_grf/      # merge into your copy
```

Other options: `--stages` (MP3D splits, default `train val test`), `--batch-size`, `--skip-existing`, `--unik3d`
(hub id or local directory of the weights).

---

## Training

`train.py --entry <row>` selects a row of [`configs/entries.py`](configs/entries.py). The row fixes the loader, the
scheduler, the forward call, validation and the number of processes (a launch with another process count stops).

| `--entry` | data | processes | configs |
|---|---|---|---|
| `mp3d_double_256` | MP3D two-view, 256×512 | 3 | `omni_gs_160x320_mp3d_cylinder_{pixel,volume,all}_256.py`, `release/stage{1,2,3}_*.py` |
| `mp3d_double_512_ddp3`, `mp3d_double_512_ddp4` | MP3D two-view, 512×1024 (stage 4) | 3 / 4 | `omni_gs_160x320_mp3d_cylinder_all_512x1024.py` |
| `mp3d_single_256` | MP3D single view, 256×512 | 3 | `omni_gs_160x320_mp3d_cylinder_{pixel,all}_256_single.py` |
| `loc360_all_256` | 360Loc, 256×512 | 3 | `omni_gs_160x320_360Loc_cylinder_all_256.py`, `release/loc360_finetune_256.py` |
| `mp3d_double_512` | MP3D two-view, 512×1024, the `all_512` architecture | 1 | `omni_gs_160x320_mp3d_cylinder_{pixel,all}_512.py` |
| `kansas_double_160` | Kansas City, 160×320 | 1 | `omni_gs_160x320_VIGOR_cylinder_*.py` |

Launch with the matching config in [`configs/accelerate/`](configs/accelerate) (`accel_3proc.yaml` or
`accel_1proc.yaml`; pass `--gpu_ids` and, for 4 processes, `--num_processes 4`). Options:

- `--run-id NAME` writes the run to `$CYLINDERSPLAT_RUNS_ROOT/NAME` (default `workdirs/NAME` in the repository),
  `--work-dir DIR` to `DIR`;
- `--resume-from CKPT` starts from the weights in `CKPT` (optimizer and scheduler start fresh); `--transfer NAME`
  names the parameters the checkpoint may miss or add (default `exact`; any other difference stops the load);
  `--no-resume` ignores the config's `resume_from`;
- `--switch NAME=VALUE` sets one of the switches below; `--save-final` also saves the final weights as
  `checkpoint-<steps>`; `--max-steps N` stops after N steps.

**Switches** (off by default; set in a config with `switches = dict(...)` or with `--switch`):

| switch | effect |
|---|---|
| `ddp_forward` | forward through the DDP wrapper, so gradients are synchronised across processes (adds `find_unused_parameters=True`); without it each process trains its own replica and only rank 0 is saved |
| `loc360_interleave` | 360Loc: the training stream mixes all sequences instead of one sequence after another |
| `depth_valid_mask` | 360Loc model: the depth loss skips prior depths outside (0.45, 50) m |

### MP3D two-view (stages 1–4)

Stage 1 trains the pixel branch, stage 2 the volume branch with the pixel branch frozen, stage 3 both jointly, all
at 256×512; stage 4 continues the joint model at 512×1024. These are the commands of the released checkpoints:

```bash
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs
RUNS=$CYLINDERSPLAT_RUNS_ROOT
R=configs/OmniScene/release
L3="accelerate launch --config-file configs/accelerate/accel_3proc.yaml train.py"

# stage 1: pixel branch (set CYLINDERSPLAT_PANSPLAT_CKPT first, see Checkpoints)
$L3 --entry mp3d_double_256 --py-config $R/stage1_pixel_256_b4.py --run-id s1 --switch ddp_forward=true
# stage 2: volume branch, from the selected stage-1 checkpoint
$L3 --entry mp3d_double_256 --py-config $R/stage2_volume_256_b4.py --run-id s2 --switch ddp_forward=true \
    --resume-from $RUNS/s1/checkpoint-24000 --transfer stage1_to_stage2
# stage 3: joint, from the selected stage-2 checkpoint
$L3 --entry mp3d_double_256 --py-config $R/stage3_all_256.py --run-id s3 --switch ddp_forward=true \
    --resume-from $RUNS/s2/checkpoint-24000 --transfer stage2_to_stage3
# stage 4: joint at 512x1024 on 4 GPUs (batch 1 needs about 26 GB per GPU)
accelerate launch --config-file configs/accelerate/accel_3proc.yaml --num_processes 4 --gpu_ids 0,1,2,3 train.py \
    --entry mp3d_double_512_ddp4 --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_512x1024.py \
    --run-id s4 --resume-from $RUNS/s3/checkpoint-78000 --transfer stage3_to_stage4_512 --switch ddp_forward=true
```

Choose the checkpoint of each stage by evaluating every saved checkpoint on the validation split
(`mp3d_double_256_val`; stage 4: `mp3d_double_512_full_val`) and continue from the best WS-PSNR; the step numbers
above are those of the released runs. The learning rates (4e-4 for stages 1–2, 2e-4 for stages 3–4) were chosen by
short probes on the validation split. On 3 × RTX 4090, stages 1, 2 and 3 take about 5, 7.5 and 20 hours.

### 360Loc fine-tune

From the selected stage-3 checkpoint; 360Loc has no validation split (its `val` stage is the test scene), so the
final weights are the result:

```bash
$L3 --entry loc360_all_256 --py-config $R/loc360_finetune_256.py --run-id loc360 --save-final \
    --resume-from $RUNS/s3/checkpoint-78000 --transfer mp3d_all_256_to_loc360_pan2 \
    --switch ddp_forward=true --switch loc360_interleave=true --switch depth_valid_mask=true
```

### Single view

The single-view configs build the pixel model (or the joint model) with `num_frames=1`, fine-tuned from the
two-view weights (no weight shape depends on the number of views):

```bash
$L3 --entry mp3d_single_256 --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_pixel_256_single.py \
    --run-id single --resume-from $RUNS/s1/checkpoint-24000 --transfer double_pixel_to_single_pixel
```

### Kansas City

The Kansas City models (paper App. F) train at 160×320 on one process:

```bash
accelerate launch --config-file configs/accelerate/accel_1proc.yaml train.py \
    --entry kansas_double_160 --py-config configs/OmniScene/omni_gs_160x320_VIGOR_cylinder_all.py --run-id kansas
```

`omni_gs_160x320_VIGOR_cylinder_pixel_unifuse.py` (the pixel model with a UniFuse depth prior) reads its depth
network from `checkpoints/` relative to the working directory.

---

## Evaluation

```bash
D=$PWD/hf_data               # where scripts/reproduce.sh puts the files (absolute paths)
export CYLINDERSPLAT_PANO_GRF=$D/pano_grf CYLINDERSPLAT_360LOC=$D/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=$D/checkpoints/pansplat_backbone/pansplat_last.ckpt
C=$D/checkpoints
O=configs/OmniScene
python evaluate.py --dataset mp3d_double_256      --py-config $O/omni_gs_160x320_mp3d_cylinder_all_256.py      --ckpt $C/mp3d_stage3_joint_256x512  --out-dir runs/eval_stage3
python evaluate.py --dataset mp3d_double_512_full --py-config $O/omni_gs_160x320_mp3d_cylinder_all_512x1024.py --ckpt $C/mp3d_stage4_joint_512x1024 --out-dir runs/eval_stage4
python evaluate.py --dataset loc360_double_256_da --py-config $O/omni_gs_160x320_360Loc_cylinder_all_256.py    --ckpt $C/loc360_finetune_256x512    --out-dir runs/eval_loc360
python evaluate.py --dataset mp3d_double_256      --py-config $O/omni_gs_160x320_mp3d_cylinder_pixel_256.py    --ckpt $C/mp3d_stage1_pixel_256x512  --out-dir runs/eval_stage1
python evaluate.py --dataset mp3d_double_256      --py-config $O/omni_gs_160x320_mp3d_cylinder_volume_256.py   --ckpt $C/mp3d_stage2_volume_256x512 --out-dir runs/eval_stage2
```

`evaluate.py` runs on one GPU (`CUDA_VISIBLE_DEVICES`) and writes a log, the dumped config and `metrics.json` to
`--out-dir`. The checkpoint must match the model exactly; `--allow-extra PATTERN` skips named extra tensors and
`--allow-partial` loads with a name-and-shape filter.

All 19 `--dataset` rows of [`configs/eval_entries.py`](configs/eval_entries.py) (context → scored views; `--novel-only`
scores the views in bold):

| `--dataset` | data | context → targets (**novel**) |
|---|---|---|
| `mp3d_double_256` / `mp3d_double_256_val` | MP3D, Replica, Residential test sets / MP3D validation split, 256×512 | `[0,2]` → `[0,1,2]` (**`[1]`**) |
| `mp3d_double_512_full` / `mp3d_double_512_full_val` | the same at 512×1024 | `[0,2]` → `[0,1,2]` (**`[1]`**) |
| `mp3d_double_512` | 512×1024, reduced metric set | `[0,2]` → `[0,1,2]` (**`[1]`**) |
| `mp3d_single_256` | single view, 256×512 | `[1]` → `[0,1,2]` (**`[0,2]`**) |
| `loc360_double_256_da` | 360Loc atrium, 256×512; PCC against Depth Anywhere | `[0,3]` → `[0,1,2,3]` (**`[1,2]`**) |
| `loc360_double_256` | the same, PCC against the UniK3D prior | `[0,3]` → `[0,1,2,3]` (**`[1,2]`**) |
| `vigor_double` | Kansas City | `[0,2]` → `[0,1,2]` (**`[1]`**) |
| `plus_mp3d_double_256` / `plus_mp3d_double_512` | **CylinderSplat+** MP3D two-view, 256×512 / 512×1024 (`fix_opengl_pose=True`, sample-weighted totals) | `[0,2]` → `[0,1,2]` (**`[1]`**) |
| `plus_mp3d_single_256` / `plus_mp3d_single_512` | **CylinderSplat+** MP3D single-view, 256×512 / 512×1024 | `[1]` → `[0,1,2]` (**`[0,2]`**) |
| `loc360_double_512_da` (`loc360_double_512`) | **CylinderSplat+** 360Loc two-view 512×1024; PCC against Depth Anywhere (UniK3D prior) | `[0,3]` → `[0,1,2,3]` (**`[1,2]`**) |
| `loc360_single_256_da` (`loc360_single_256`) | **CylinderSplat+** 360Loc single-view 256×512; PCC against Depth Anywhere (UniK3D prior) | `[1]` → `[0,1,2]` (**`[0,2]`**) |
| `loc360_single_512_da` (`loc360_single_512`) | **CylinderSplat+** 360Loc single-view 512×1024; PCC against Depth Anywhere (UniK3D prior) | `[1]` → `[0,1,2]` (**`[0,2]`**) |

CylinderSplat+ 360Loc two-view 256×512 is evaluated with `loc360_double_256_da` (the original-model row; the eval row
has the same split and views). The paper tables use the `*_da` rows throughout.

**Protocol.** Each sample is the mean over its targets and each scene the mean over its samples. `--novel-only` scores only the views that are not inputs. The
360Loc rows follow PanSplat: 500 samples, inputs three frames (about 1.4 m) apart, totals only.

**Metrics.** `wspsnr` is the PSNR of the paper (latitude-weighted WS-PSNR); `psnr` is plain PSNR of clipped images;
`ssim` (skimage) and `lpips` (VGG); `pcc` is the correlation of the rendered depth with the Depth Anywhere depth;
`abs silog rmse delta1-3` compare the rendered depth with the GT `depth.png` without scale alignment (m3d sets only);
`depthsim` measures seam continuity. Scene keys and paper columns: `m3d_1.0` = M3D 2.0 m, `m3d_0.75` = 1.5 m,
`m3d_0.5` = 1.0 m, `replica_0.5` = Replica, `residential_0.15` = Residential.

Other flags: `--save-vis` / `--save-ply` (PNG / PLY per sample), `--align-depth` (adds median-aligned depth
metrics), `--fast-ssim` (adds a GPU SSIM column).

<a id="eval-protocol-note"></a>
### Evaluation Protocol Note (`[0, 1, 2]` vs. `--novel-only`)

The original CylinderSplat paper (ICLR 2026, Tables 1 and 2) evaluated `evaluate.py` using its default all-target-views
setting:

- **MP3D / Replica / Residential (`V=2`):** context views `[0, 2]`, scored over **all three views `[0, 1, 2]`** (both
  input views and the novel middle view). For single-view (`V=1`), context view `[1]` is scored over `[0, 1, 2]` unless
  `--novel-only` restricts scoring to `[0, 2]`.
- **360Loc (`atrium`, `n=500`, `V=2`):** context views `[0, 3]`, scored over **all four frames `[0, 1, 2, 3]`** unless
  `--novel-only` restricts scoring to the two interior novel views `[1, 2]`.

By contrast, upstream **PanSplat** (`chengzhag/PanSplat`) uses different default target sets on the two benchmarks:
on **MP3D** (`src/dataset/dataset_mp3d.py`), it evaluates strictly on the held-out novel view **`target_indices = [1]`**
(matching `--novel-only`), whereas on **360Loc** (`src/dataset/view_sampler/view_sampler_bounded.py`), it defaults to
all four frames **`[0, 1, 2, 3]`** (matching `--all-views`, `n=500`; see [`baselines/README.md`](baselines/README.md#3-pansplat-mit)
for the 1-line edit to restrict 360Loc to interior novel views `[1, 2]`). Because reconstructing input views is
substantially easier than synthesising unseen views, **all-views and novel-only metrics are not directly comparable**.
For strict novel-view comparisons, pass **`--novel-only`** to `evaluate.py` (enabled by default in
`scripts/reproduce_plus.sh`). Both `--novel-only` and `All-views` numbers are reported for CylinderSplat+ below.

---

<a id="cylindersplat-plus"></a>
## CylinderSplat+

**CylinderSplat+** (`OmniGaussianCylTriPlane`) is a unified, single-stage upgrade to CylinderSplat that supports both
single-view (`V=1`) and multi-view (`V=2`, and in general `V ≥ 1`) panoramic novel-view synthesis at `256×512` and
`512×1024` across indoor (MP3D / Replica / Residential) and outdoor/real-world (360Loc) scenes:

- **Unified 100 m cylindrical thin-shell tri-plane:** builds a single midpoint-aligned contracted cylindrical tri-plane
  spanning `ρ ∈ [0.5, 100.0]` m (`r0 = z0 = 2.5` m) with circular-azimuth 2D U-Nets and cross-plane attention (no 3D
  U-Net), followed by a fine thin-shell refinement stage (`R_fine = 12`) and two-tier volume Gaussians (foreground SH
  degree 2 + background DC shell).
- **Sparse view-gated pixel residual branch:** adds a lightweight 9-cue pixel-residual branch gated by a bounded
  continuous 3D ray-angle von Mises–Fisher (vMF) weight (`β ∈ [10, 250]`), injecting crisp input-view detail without
  overriding novel-view geometry.
- **Zero ground-truth depth supervision:** trained end-to-end without GT depth (`load_gt_depth_train=False`) using
  41-point log-space UniK3D self-calibration (`s ∈ [0.40, 1.80]`, `d_max = 60` m), confidence-weighted deadzone depth
  regularisation (`unik3d_v2`), and deadzone structural PCC supervision.
- **Self-contained evaluation:** every checkpoint is a single `89.6 MB` `model.safetensors` (488 tensors, loaded with
  `--strict-load`) and requires **no** `pansplat_last.ckpt` at evaluation time (only needed when training from scratch
  via `CYLINDERSPLAT_PANSPLAT_CKPT`).

### Reproduce CylinderSplat+ results

One command downloads the selected checkpoint(s) and any missing evaluation archives from Hugging Face
[`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat), verifies SHA-256 against `SHA256SUMS`,
runs `evaluate.py --novel-only --strict-load`, and prints a reproduced-vs-reference summary table:

```bash
# Default: MP3D two-view 256x512 under strict --novel-only
bash scripts/reproduce_plus.sh --model mp3d_double_256x512

# Evaluate all 8 checkpoints across 4 GPUs (or use --model mp3d / --model loc360)
HF_ENDPOINT=https://hf-mirror.com bash scripts/reproduce_plus.sh --model all --gpus 0,1,2,3

# Optional: evaluate all target views instead of strict --novel-only
bash scripts/reproduce_plus.sh --model mp3d_double_256x512 --all-views
```

Options: `--model` (`mp3d_double_256x512`, `mp3d_single_256x512`, `mp3d_double_512x1024`, `mp3d_single_512x1024`,
`loc360_double_256x512`, `loc360_single_256x512`, `loc360_double_512x1024`, `loc360_single_512x1024`, comma-separated
lists, or `mp3d` / `loc360` / `all`), `--all-views`, `--gpus`, `--data-dir` (default `hf_data/`, shared with
`scripts/reproduce.sh`), `--ckpt-dir`, and `--out-dir` (default `workdirs/reproduce_plus/`).

### CylinderSplat+ checkpoints

All eight checkpoints live under `checkpoints/cylindersplat_plus/<name>/model.safetensors` (`89.6 MB` each, MIT license)
in [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) with checksums in
[`SHA256SUMS`](https://huggingface.co/datasets/eacsai/CylinderSplat/blob/main/SHA256SUMS):

| `<name>` | dataset / views / res | step | config (`configs/OmniScene/cylindersplat_plus/`) | eval `--dataset` | download |
|---|---|---|---|---|---|
| `mp3d_double_256x512` | MP3D, `V=2`, 256×512 (18 ep, see [provenance](#plus-256-provenance)) | 22500 | `cylindersplat_plus_mp3d_double_256x512.py` | `plus_mp3d_double_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_double_256x512/model.safetensors) |
| `mp3d_single_256x512` | MP3D, `V=1`, 256×512 (16 of 18 ep, see [provenance](#plus-256-provenance)) | 8896 | `cylindersplat_plus_mp3d_single_256x512.py` | `plus_mp3d_single_256` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_single_256x512/model.safetensors) |
| `mp3d_double_512x1024` | MP3D, `V=2`, 512×1024 (`coarse_hw=(128, 256)`, 18 ep) | 22500 | `cylindersplat_plus_mp3d_double_512x1024.py` | `plus_mp3d_double_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_double_512x1024/model.safetensors) |
| `mp3d_single_512x1024` | MP3D, `V=1`, 512×1024 (`coarse_hw=(128, 256)`, 18 ep) | 15012 | `cylindersplat_plus_mp3d_single_512x1024.py` | `plus_mp3d_single_512` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/mp3d_single_512x1024/model.safetensors) |
| `loc360_double_256x512` | 360Loc, `V=2`, 256×512 | 7440 | `cylindersplat_plus_loc360_double_256x512.py` | `loc360_double_256_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_double_256x512/model.safetensors) |
| `loc360_single_256x512` | 360Loc, `V=1`, 256×512 | 6516 | `cylindersplat_plus_loc360_single_256x512.py` | `loc360_single_256_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_single_256x512/model.safetensors) |
| `loc360_double_512x1024` | 360Loc, `V=2`, 512×1024 (`coarse_hw=(128, 256)`, 16 ep) | 13008 | `cylindersplat_plus_loc360_double_512x1024.py` | `loc360_double_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_double_512x1024/model.safetensors) |
| `loc360_single_512x1024` | 360Loc, `V=1`, 512×1024 (default `coarse_hw=(64, 128)`, 16 ep) | 17344 | `cylindersplat_plus_loc360_single_512x1024.py` | `loc360_single_512_da` | [HF](https://huggingface.co/datasets/eacsai/CylinderSplat/resolve/main/checkpoints/cylindersplat_plus/loc360_single_512x1024/model.safetensors) |

<a id="plus-vs-baselines"></a>
### CylinderSplat+ vs. Baselines (`--novel-only` and `All-views`)

All metrics below are reported as `WS-PSNR↑ / SSIM↑ / LPIPS↓` unless otherwise noted (`Total` averages all `n=71`
PanoGRF test tuples across `m3d` `{0.1, 0.25, 0.5, 0.75, 1.0}`, `Replica`, and `Residential`).

**1. Two-view MP3D / Replica / Residential — strict `--novel-only` (middle view `[1]`, same protocol as PanSplat):**

| Method (`V=2`, strict `--novel-only` `[1]`) | M3D 1.0 m | M3D 1.5 m | M3D 2.0 m | Replica / Res (WS) | Total `n=71` (WS / SSIM / LPIPS) |
|---|---|---|---|---|---|
| Omni-Scene\* `160×320` ([HF](https://huggingface.co/datasets/eacsai/CylinderSplat)) | 23.62 / 0.786 / 0.158 | 20.59 / 0.694 / 0.231 | 18.58 / 0.621 / 0.304 | 24.10 / 25.89 | 23.42 / 0.794 / 0.170 |
| Omni-Scene\* `256×512` ([HF](https://huggingface.co/datasets/eacsai/CylinderSplat)) | 24.19 / 0.801 / 0.174 | 20.95 / 0.713 / 0.263 | 18.91 / 0.653 / 0.333 | 24.73 / 25.50 | 23.92 / 0.808 / 0.188 |
| Omni-Scene\* `512×1024` ([HF](https://huggingface.co/datasets/eacsai/CylinderSplat)) | 24.22 / 0.814 / 0.251 | 21.06 / 0.742 / 0.335 | 18.86 / 0.692 / 0.406 | 21.85 / 24.41 | 22.84 / 0.819 / 0.267 |
| Splatter360 official `hm3d.ckpt` `512×1024` (zero-shot, HM3D-trained; [protocol](baselines/README.md#splatter360-protocol)) | 27.22 / 0.887 / 0.147 | 23.83 / 0.822 / 0.225 | 21.27 / 0.758 / 0.296 | 29.34 / 30.83 | 27.77 / 0.891 / 0.153 |
| CylinderSplat v1 `512×1024` (Issue #3 eval) | 26.20 | 21.91 | 19.37 | — | — |
| PanSplat `256×512` (retrained, our eval) | 28.35 / 0.918 / 0.083 | 24.15 / 0.833 / 0.147 | 21.39 / 0.759 / 0.210 | 30.19 / 30.82 | 28.18 / 0.901 / 0.103 |
| PanSplat (Paper Table 1, quoted) | 28.83 / 0.935 / 0.091 | 24.09 / 0.849 / 0.181 | 20.56 / 0.777 / 0.265 | 30.78 / 30.97 | — |
| **CylinderSplat+ `256×512` (0-GT)** | **29.09 / 0.930 / 0.070** | **24.88 / 0.847 / 0.146** | **22.06 / 0.769 / 0.221** | **31.17 / 32.30** | **29.40 / 0.914 / 0.090** |
| **CylinderSplat+ `512×1024` (0-GT)** | 28.71 / 0.926 / 0.098 | **24.78 / 0.853 / 0.181** | **21.97 / 0.791 / 0.260** | 30.60 / **32.13** | **28.83 / 0.915 / 0.115** |

*(Under `All-views` `[0, 1, 2]`, `Total n=71` WS-PSNR / SSIM / LPIPS is: Omni-Scene\* `160×320` `24.47 / 0.831 / 0.147`,
Omni-Scene\* `256×512` `25.11 / 0.844 / 0.162`, Omni-Scene\* `512×1024` `24.44 / 0.859 / 0.238`,
Splatter360 official `hm3d.ckpt` `512×1024` zero-shot `29.30 / 0.922 / 0.123`, PanSplat `256×512` `27.41 / 0.899 / 0.113`, **CylinderSplat+ `256×512` `34.86 / 0.960 / 0.050`**, **CylinderSplat+
`512×1024` `35.32 / 0.957 / 0.064`**.)*

**2. Single-view MP3D / Replica / Residential (`V=1`, Paper Table 2 comparison, WS-PSNR↑):**

| Method & Protocol | M3D 1.0 m | M3D 1.5 m | M3D 2.0 m | Replica / Res | Total `n=71` (WS / SSIM / LPIPS) |
|---|---|---|---|---|---|
| PanSplat\* (Paper Table 2, `--novel-only`) | 22.43 | 20.84 | **19.72** | 23.32 / 26.59 | — |
| **CylinderSplat+ `256×512` (`--novel-only` `[0,2]`)** | **23.89** | 20.88 | 18.97 | **25.48 / 29.55** | **24.84 / 0.825 / 0.153** |
| **CylinderSplat+ `512×1024` (`--novel-only` `[0,2]`)** | 23.60 | **20.90** | 18.97 | 24.69 / 28.38 | 24.30 / 0.831 / 0.189 |
| CylinderSplat v1 (Paper Table 2, `All-3` `[0,1,2]`) | 27.01 | 25.13 | 23.75 | 26.14 / 27.87 | — |
| **CylinderSplat+ `256×512` (`All-3` `[0,1,2]`)** | **30.19** | **28.18** | **26.91** | **31.32 / 34.08** | **30.84 / 0.883 / 0.103** |
| **CylinderSplat+ `512×1024` (`All-3` `[0,1,2]`)** | 29.68 | 27.89 | 26.60 | 30.44 / 32.65 | 30.15 / 0.886 / 0.128 |

**3. 360Loc (`atrium`, `n=500` identical quadruplets, `WS-PSNR / SSIM / LPIPS / PCC_DA`):**

| Method & Views | `--novel-only` (`[1, 2]` for `V=2`; `[0, 2]` for `V=1`) | `All-views` (`[0, 1, 2, 3]` for `V=2`; `[0, 1, 2]` for `V=1`) |
|---|---|---|
| Omni-Scene\* `160×320` (`V=2`) | 21.94 / 0.701 / 0.226 / 0.842 | 22.87 / 0.745 / 0.182 / 0.841 |
| Omni-Scene\* `256×512` (`V=2`) | 22.71 / 0.708 / 0.219 / 0.847 | 24.26 / 0.761 / 0.166 / 0.846 |
| Omni-Scene\* `512×1024` (`V=2`) | 21.67 / 0.665 / 0.330 / 0.847 | 23.58 / 0.736 / 0.276 / 0.847 |
| PanSplat official `ls933m5x` `512×1024` (`V=2`) | 23.56 / 0.780 / 0.189 / 0.411 | 28.14 / 0.860 / 0.127 / 0.394 |
| **CylinderSplat+ `256×512` (`V=2`, 0-GT)** | **24.39 / 0.833 / 0.152 / 0.831** | **28.64 / 0.904 / 0.092 / 0.831** |
| **CylinderSplat+ `512×1024` (`V=2`, 0-GT)** | **23.78 / 0.822 / 0.173 / 0.831** | **28.41 / 0.899 / 0.105 / 0.831** |
| **CylinderSplat+ `256×512` (`V=1`, 0-GT)** | 20.98 / 0.730 / 0.221 / 0.815 | 26.20 / 0.816 / 0.151 / 0.822 |
| **CylinderSplat+ `512×1024` (`V=1`, 0-GT)** | 20.40 / 0.702 / 0.247 / 0.808 | 26.11 / 0.799 / 0.169 / 0.815 |

PanSplat's `PCC_DA` (0.411 / 0.394) is not comparable with the other rows (true radial depth with a nadir flip). There is no PanSplat
`256×512` row because no such weight is released for 360Loc, and no Splatter360 row because upstream has no 360Loc loader
(see the [512×1024 cross-method summary](#cross-method-512)).

<a id="cross-method-512"></a>
### 512×1024 cross-method summary

Every number below is `WS-PSNR↑ / SSIM↑ / LPIPS↓` (`Total`, sample-weighted) at **512×1024**, from the same
protocols as Tables 1–3 above. `Novel` is strict `--novel-only`; `All` scores every target view.

**MP3D / Replica / Residential, two-view (`V=2`, context `[0, 2]`, `n=71`; `Novel` = `[1]`, `All` = `[0, 1, 2]`):**

| Method (`512×1024`) | training data | `Novel` `[1]` | `All` `[0, 1, 2]` |
|---|---|---|---|
| Omni-Scene\* (our retrained MIT weights, `panoramic-baseline` branch) | MP3D | 22.84 / 0.819 / 0.267 | 24.44 / 0.859 / 0.238 |
| Splatter360 official `hm3d.ckpt` (**zero-shot**, unmodified upstream weights, [protocol](baselines/README.md#splatter360-protocol)) | HM3D | 27.77 / 0.891 / 0.153 | 29.30 / 0.922 / 0.123 |
| PanSplat official `nvpl49ge` | MP3D | *not re-benchmarked here*; see the PanSplat paper (quoted in Table 1) | — |
| **CylinderSplat+ Option A** `mp3d_double_512x1024` (`coarse_hw=(128, 256)`, 18 ep) | MP3D | **28.83 / 0.915 / 0.115** | **35.32 / 0.957 / 0.064** |

**MP3D / Replica / Residential, single-view (`V=1`, context `[1]`, `n=71`; `Novel` = `[0, 2]`, `All` = `[0, 1, 2]`):**
CylinderSplat+ Option A `mp3d_single_512x1024` (`coarse_hw=(128, 256)`, 18 ep): `Novel` **24.30 / 0.831 / 0.189**,
`All` **30.15 / 0.886 / 0.128**. There is no single-view 512×1024 weight for Omni-Scene\*, Splatter360 or PanSplat.

**360Loc `atrium`, two-view (`V=2`, context `[0, 3]`, `n=500`; `Novel` = `[1, 2]`, `All` = `[0, 1, 2, 3]`, + `PCC_DA`):**

| Method (`512×1024`) | `Novel` `[1, 2]` | `All` `[0, 1, 2, 3]` |
|---|---|---|
| Omni-Scene\* (trained directly on 360Loc) | 21.67 / 0.665 / 0.330 / 0.847 | 23.58 / 0.736 / 0.276 / 0.847 |
| PanSplat official `ls933m5x` (360Loc-trained) | 23.56 / 0.780 / 0.189 / 0.411 | 28.14 / 0.860 / 0.127 / 0.394 |
| **CylinderSplat+ Option A** `loc360_double_512x1024` (`coarse_hw=(128, 256)`, 16 ep) | **23.78 / 0.822 / 0.173 / 0.831** | **28.41 / 0.899 / 0.105 / 0.831** |

Notes on the 512×1024 comparison:

- **Splatter360** numbers come from the authors' **unmodified upstream** `hm3d.ckpt` run zero-shot on our MP3D test
  tuples. We do not mirror Splatter360 code or weights (upstream has no license file; see
  [`baselines/README.md`](baselines/README.md#splatter360-protocol) for the exact protocol and
  per-bucket numbers, and clone [`thucz/splatter360`](https://github.com/thucz/splatter360) yourself). Upstream has no
  360Loc loader, so **no Splatter360 360Loc number is claimed**; our earlier retrained Splatter360 checkpoints are not
  released and not cited.
- **PanSplat** `ls933m5x` is the official 360Loc-trained 512×1024 model. Its `PCC_DA` (0.411 / 0.394) is **not
  comparable** with the 0.83–0.85 of the other rows: it is computed on true radial depth, where a nadir sign flip
  lowers the value. Compare its WS-PSNR / SSIM / LPIPS only. PanSplat MP3D `512×1024` (`nvpl49ge`) is not
  re-benchmarked here, and there is **no released PanSplat `256×512` weight for 360Loc**, so Table 3 has no such row.
- The Splatter360 and PanSplat rows use the authors' official weights (not retrained by us); Omni-Scene\* and
  CylinderSplat+ were trained by us on MP3D / 360Loc. All rows score the same samples and views per column header.

### Training CylinderSplat+

CylinderSplat+ models train in a **single stage from scratch** (no warm start; `resume_from = False` in every config) on
**4 GPUs** with [`configs/accelerate/accel_4proc.yaml`](configs/accelerate/accel_4proc.yaml) (`--gpu_ids` selects the
GPUs). `CYLINDERSPLAT_PANSPLAT_CKPT` initialises the ResNet backbone from `pansplat_last.ckpt` (see
[Checkpoints](#checkpoints)); data roots are the variables of [Data](#data). Learning rate follows
`lr = 1.7678e-4 · √B_global` (one-cycle schedule); `steps = epochs × ⌈samples per epoch / B_global⌉`.

All eight recipes (`--py-config` files are in `configs/OmniScene/cylindersplat_plus/`, prefix `cylindersplat_plus_`):

| `--entry` | `--py-config` | `coarse_hw` | ep | bs / GPU | `B_global` | lr | steps | `CYLINDERSPLAT_NUM_WORKERS` |
|---|---|---|---|---|---|---|---|---|
| `plus_mp3d_double_256` | `mp3d_double_256x512.py` | default `(64, 128)` | 18 | 7 | 28 | 9.354e-4 | 12870 | entry default (32) |
| `plus_mp3d_single_256` | `mp3d_single_256x512.py` | default `(64, 128)` | 18 | 9 | 36 | 1.061e-3 | 10008 | entry default (32) |
| `plus_mp3d_double_512` | `mp3d_double_512x1024.py` | **Option A `(128, 256)`** | 18 | 4 | 16 | 7.071e-4 | 22500 | entry default (32) |
| `plus_mp3d_single_512` | `mp3d_single_512x1024.py` | **Option A `(128, 256)`** | 18 | 6 | 24 | 8.660e-4 | 15012 | entry default (32) |
| `plus_loc360_double_256` | `loc360_double_256x512.py` | default `(64, 128)` | 16 | 7 | 28 | 9.354e-4 | 7440 | `1` |
| `plus_loc360_single_256` | `loc360_single_256x512.py` | default `(64, 128)` | 18 | 9 | 36 | 1.061e-3 | 6516 | `1` |
| `plus_loc360_double_512` | `loc360_double_512x1024.py` | **Option A `(128, 256)`** | 16 | 4 | 16 | 7.071e-4 | 13008 | `1` |
| `plus_loc360_single_512` | `loc360_single_512x1024.py` | default `(64, 128)` (**not** Option A) | 16 | 3 | 12 | 6.124e-4 | 17344 | `1` |

`coarse_hw` is the coarse ray grid of the cylindrical tri-plane (`model/vol_hero/cyl_triplane_net.py`; `None` means
`(64, 128)`). The three 512×1024 models of the paper tables (`mp3d_double_512x1024`, `mp3d_single_512x1024`,
`loc360_double_512x1024`) use **Option A**, `coarse_hw=(128, 256)` (set in their configs); `loc360_single_512x1024`
keeps the default `(64, 128)`, and its released checkpoint was trained that way. An epoch has 13 000 360Loc samples
(13 sequences × 1000) and about 20 000 MP3D samples. The 360Loc entries use an `IterableDataset`, so
`CYLINDERSPLAT_NUM_WORKERS` must be `≤ 1` (the default is `1`); the commands below set it explicitly.

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf
export CYLINDERSPLAT_360LOC=/path/to/360Loc
export CYLINDERSPLAT_PANSPLAT_CKPT=/path/to/pansplat_last.ckpt
export CYLINDERSPLAT_RUNS_ROOT=/path/to/runs            # checkpoints land in $CYLINDERSPLAT_RUNS_ROOT/<run-id>/checkpoint-<step>
P=configs/OmniScene/cylindersplat_plus
L="accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py"   # add --gpu_ids 0,1,2,3 to pick GPUs

# MP3D / Replica / Residential
$L --entry plus_mp3d_double_256 --py-config $P/cylindersplat_plus_mp3d_double_256x512.py   --run-id plus_mp3d_double_256 --save-final
$L --entry plus_mp3d_single_256 --py-config $P/cylindersplat_plus_mp3d_single_256x512.py   --run-id plus_mp3d_single_256 --save-final
$L --entry plus_mp3d_double_512 --py-config $P/cylindersplat_plus_mp3d_double_512x1024.py  --run-id plus_mp3d_double_512 --save-final
$L --entry plus_mp3d_single_512 --py-config $P/cylindersplat_plus_mp3d_single_512x1024.py  --run-id plus_mp3d_single_512 --save-final

# 360Loc (CYLINDERSPLAT_NUM_WORKERS must be <= 1)
export CYLINDERSPLAT_NUM_WORKERS=1
$L --entry plus_loc360_double_256 --py-config $P/cylindersplat_plus_loc360_double_256x512.py  --run-id plus_loc360_double_256 --save-final
$L --entry plus_loc360_single_256 --py-config $P/cylindersplat_plus_loc360_single_256x512.py  --run-id plus_loc360_single_256 --save-final
$L --entry plus_loc360_double_512 --py-config $P/cylindersplat_plus_loc360_double_512x1024.py --run-id plus_loc360_double_512 --save-final
$L --entry plus_loc360_single_512 --py-config $P/cylindersplat_plus_loc360_single_512x1024.py --run-id plus_loc360_single_512 --save-final
```

`--save-final` also writes the last weights as `checkpoint-<steps>` (`<steps>` = the last column above); every config also
saves periodic checkpoints every `save_freq` steps. Each `checkpoint-<step>/model.safetensors` is what
`evaluate.py --ckpt` takes.

<a id="plus-256-provenance"></a>
**Provenance of the two released 256×512 MP3D checkpoints.** The shipped configs above are the batch-size-scaled
recipes (`lr ∝ √B_global`, same epochs, same schedule shape). Two released checkpoints come from the same recipe at
a different scale or stopping point, so they differ from a literal run of the shipped config in the following way:

| released checkpoint | what it is | how to obtain it from the shipped recipe |
|---|---|---|
| `mp3d_double_256x512` (`checkpoint-22500`) | the full **18-epoch** run at `bs=4/GPU`, `B_global=16`, `lr=7.071e-4`, 22500 steps (`1250` steps/epoch × 18) | the shipped config is the `bs=7`, `B_global=28`, `lr=9.354e-4`, **12870-step** (18 ep) version; to reproduce the release exactly, set `batch_size_train=4`, `lr=7.071e-4`, `max_train_steps=22500` (recipe below) |
| `mp3d_single_256x512` (`checkpoint-8896`) | an intermediate checkpoint of the shipped `bs=9`, `B_global=36`, `lr=1.061e-3`, **10008-step** (18 ep) run: step 8896 = epoch 16 of 18 (`556` steps/epoch), written by the shipped `save_freq = 1112` | train with the shipped config unchanged and evaluate `checkpoint-8896` (the run continues to `checkpoint-10008`) |

The 256×512 `loc360_*` checkpoints (7440 / 6516 steps) and the four 512×1024 checkpoints (22500 / 15012 / 13008 / 17344 steps)
are the final checkpoints of their shipped configs, unchanged. Recipe for the exact `mp3d_double_256x512` release
(the sed edits a copy and leaves the shipped config untouched; `_base_` paths are relative, so keep the copy in the same
directory):

```bash
C=configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512
cp $C.py ${C}_b16.py
sed -i -e 's/^lr = .*/lr = 7.071e-4/' -e 's/^max_train_steps = .*/max_train_steps = 22500/' \
       -e 's/batch_size_train=7,/batch_size_train=4,/' ${C}_b16.py
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train.py --entry plus_mp3d_double_256 \
    --py-config ${C}_b16.py --run-id plus_mp3d_double_256_b16 --save-final
```

Training the shipped 12870-step config instead gives the same architecture with a different optimiser trajectory:
a valid CylinderSplat+ `256×512` model, but not bit-identical to the released 22500-step weight.

### Evaluate the eight CylinderSplat+ models (single GPU)

`evaluate.py` runs on one GPU and loads **strictly** (`--strict-load` is the default). `--novel-only` is the strict
novel-view protocol of the tables above; drop it for `All-views`. No `pansplat_last.ckpt` is needed at evaluation
time. Checkpoints are `checkpoints/cylindersplat_plus/<name>/model.safetensors` of
[`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) (or your own `checkpoint-<step>`), and
`scripts/reproduce_plus.sh` runs exactly these commands:

```bash
export CYLINDERSPLAT_PANO_GRF=/path/to/pano_grf CYLINDERSPLAT_360LOC=/path/to/360Loc
CK=hf_data/checkpoints/cylindersplat_plus          # <name> directories, see "CylinderSplat+ checkpoints"
P=configs/OmniScene/cylindersplat_plus

# one model, strict novel-only, then all views
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset plus_mp3d_double_512 \
    --py-config $P/cylindersplat_plus_mp3d_double_512x1024.py --ckpt $CK/mp3d_double_512x1024 \
    --strict-load --novel-only --out-dir runs/eval_plus/mp3d_double_512x1024_novel
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset plus_mp3d_double_512 \
    --py-config $P/cylindersplat_plus_mp3d_double_512x1024.py --ckpt $CK/mp3d_double_512x1024 \
    --strict-load --out-dir runs/eval_plus/mp3d_double_512x1024_all

# all eight, both protocols (name | --dataset | config)
while IFS='|' read -r name dataset cfg; do
  for mode in novel all; do
    flags="--strict-load"; [ $mode = novel ] && flags="--strict-load --novel-only"
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset $dataset --py-config $P/$cfg --ckpt $CK/$name \
        $flags --out-dir runs/eval_plus/${name}_$mode
  done
done <<'EOF'
mp3d_double_256x512|plus_mp3d_double_256|cylindersplat_plus_mp3d_double_256x512.py
mp3d_single_256x512|plus_mp3d_single_256|cylindersplat_plus_mp3d_single_256x512.py
mp3d_double_512x1024|plus_mp3d_double_512|cylindersplat_plus_mp3d_double_512x1024.py
mp3d_single_512x1024|plus_mp3d_single_512|cylindersplat_plus_mp3d_single_512x1024.py
loc360_double_256x512|loc360_double_256_da|cylindersplat_plus_loc360_double_256x512.py
loc360_single_256x512|loc360_single_256_da|cylindersplat_plus_loc360_single_256x512.py
loc360_double_512x1024|loc360_double_512_da|cylindersplat_plus_loc360_double_512x1024.py
loc360_single_512x1024|loc360_single_512_da|cylindersplat_plus_loc360_single_512x1024.py
EOF
```

Each run writes `metrics.json` (with the `strict` load report: 488 / 488 tensors, 0 unused / missing) to `--out-dir`.
The 360Loc runs score `n=500` samples and take much longer than the `n=71` MP3D runs.

---

## Baseline Reproduction (`Omni-Scene*`, `Splatter360`, `PanSplat`)

See [**`baselines/README.md`**](baselines/README.md) for the complete, license-compliant reproduction and qualitative
comparison guide covering all three baselines:

| Baseline | Upstream Repo & License | Weights & Hosting | Key Setup Detail |
|---|---|---|---|
| **Omni-Scene\*** | [`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene) (MIT; adapted in [`eacsai/Omni-Scene`](https://github.com/eacsai/Omni-Scene/tree/panoramic-baseline) `panoramic-baseline`) | Our retrained MIT `160×320`, `256×512` & `512×1024` MP3D & 360Loc weights on HF [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat) (`checkpoints/baselines/omniscene_*`) | Panoramic `160×320` / `256×512` / `512×1024` adaptation (`V=2`, supports `--novel-only` and `--save-vis`) |
| **Splatter360** | [`thucz/splatter360`](https://github.com/thucz/splatter360) (no license file — **no code or weights mirrored**) | Official upstream 2-view `hm3d.ckpt` (`512×1024`) linked directly from the upstream README; reported **zero-shot** on MP3D (Novel `27.77` / All `29.30`, `n=71`) | Evaluation protocol and per-bucket numbers in [`baselines/README.md`](baselines/README.md#splatter360-protocol); upstream has no 360Loc loader (no 360Loc number); our earlier retrained `Splatter360*` checkpoints are not released |
| **PanSplat** | [`chengzhag/PanSplat`](https://github.com/chengzhag/PanSplat) (MIT, unmodified upstream) | Official `512×1024` (`nvpl49ge` MP3D, `ls933m5x` 360Loc) linked upstream, not re-hosted (we evaluated `ls933m5x`; `nvpl49ge` is not re-benchmarked) + our MIT `256×512` MP3D weight on HF (`checkpoints/baselines/pansplat_mp3d_256x512/last.ckpt`, `993/993`); no `256×512` 360Loc weight exists | Upstream defaults: MP3D novel-only `[1]` (`--novel-only`); 360Loc All-4 `[0, 1, 2, 3]` (`--all-views`, 1-line edit for `[1, 2]`) |

---

## Repository layout

| path | contents |
|---|---|
| `train.py`, `configs/entries.py` | training entry point, its rows and the weight-transfer lists |
| `evaluate.py`, `configs/eval_entries.py` | evaluation entry point and its rows |
| `configs/OmniScene/` | model configs; `release/` holds the recipes of the released checkpoints; `cylindersplat_plus/` holds the 8 CylinderSplat+ configs |
| `configs/accelerate/` | launch configs for 1, 2, 3 and 4 processes |
| `model/`, `data/`, `builder/` | models, loaders, model registry |
| `tools/` | switches, checkpoint loading rules, metrics, the depth-prior tool |
| `scripts/reproduce.sh` | download, check and evaluate the released checkpoints |
| `scripts/reproduce_plus.sh` | download, check and evaluate the 8 CylinderSplat+ checkpoints |
| `baselines/README.md` | license-compliant reproduction & comparison guide for Omni-Scene\*, Splatter360 and PanSplat |
| `pano_gaussian/`, `simple-knn/` | CUDA extensions (glm is a submodule) |
| `tests/` | CPU tests: `CUDA_VISIBLE_DEVICES= python -m pytest tests/` |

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

This code builds on Omni-Scene (the code base; MIT license in [`LICENSE`](LICENSE)), the 3D Gaussian Splatting
rasteriser of Inria GRAPHDECO (`pano_gaussian/`, see its `LICENSE.md`; `simple-knn/`), PanSplat, TPVFormer, UniMatch,
MVSplat, taming-transformers (LPIPS) and UniK3D. We thank their authors.
