#!/usr/bin/env bash
# Reproduce the evaluation of the eight CylinderSplat+ checkpoints with one command:
#
#   bash scripts/reproduce_plus.sh [--model NAME[,NAME...] | mp3d | loc360 | all]
#                                  [--all-views] [--gpus 0,1,2,3]
#                                  [--data-dir DIR] [--ckpt-dir DIR] [--out-dir DIR]
#
# Defaults:
#   --model mp3d_double_256x512   (strict --novel-only evaluation with --strict-load)
#   --data-dir <repo>/hf_data     (shared with scripts/reproduce.sh; skips already-extracted eval data)
#   --ckpt-dir <data-dir>/checkpoints/cylindersplat_plus
#   --out-dir  <repo>/workdirs/reproduce_plus
#   --gpus     ${CUDA_VISIBLE_DEVICES:-0}
#
# 1. downloads missing CylinderSplat+ checkpoints (89.6 MB each) and evaluation archives from the
#    Hugging Face dataset eacsai/CylinderSplat (set HF_ENDPOINT=https://hf-mirror.com to use a mirror);
# 2. verifies every downloaded file against SHA256SUMS;
# 3. extracts needed evaluation archives into DATA_DIR/pano_grf and DATA_DIR/360Loc;
# 4. runs evaluate.py --novel-only --strict-load (or without --novel-only when --all-views is set)
#    across --gpus in parallel and prints a reproduced-vs-reference metrics table.
#
# CylinderSplat+ checkpoints are self-contained for evaluation (no pansplat_last.ckpt required).
# Re-running skips already-completed checkpoints whose OUT_DIR/<mode>/<name>/metrics.json exists.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HF_REPO=eacsai/CylinderSplat
DATA_DIR=$REPO/hf_data
CKPT_DIR=
OUT_DIR=$REPO/workdirs/reproduce_plus
GPUS=${CUDA_VISIBLE_DEVICES:-0}
MODEL=mp3d_double_256x512
ALL_VIEWS=0
PYTHON=${PYTHON:-python}

# name | evaluate.py --dataset | config in configs/OmniScene/cylindersplat_plus
# Ordered longest-first (360Loc n=500 before MP3D n=71) for balanced multi-GPU runs.
ALL_JOBS=(
  "loc360_double_512x1024|loc360_double_512_da|cylindersplat_plus_loc360_double_512x1024.py"
  "loc360_single_512x1024|loc360_single_512_da|cylindersplat_plus_loc360_single_512x1024.py"
  "loc360_double_256x512|loc360_double_256_da|cylindersplat_plus_loc360_double_256x512.py"
  "loc360_single_256x512|loc360_single_256_da|cylindersplat_plus_loc360_single_256x512.py"
  "mp3d_double_512x1024|plus_mp3d_double_512|cylindersplat_plus_mp3d_double_512x1024.py"
  "mp3d_single_512x1024|plus_mp3d_single_512|cylindersplat_plus_mp3d_single_512x1024.py"
  "mp3d_double_256x512|plus_mp3d_double_256|cylindersplat_plus_mp3d_double_256x512.py"
  "mp3d_single_256x512|plus_mp3d_single_256|cylindersplat_plus_mp3d_single_256x512.py"
)

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/reproduce_plus.sh [options]

Options:
  --model NAME      Checkpoint name(s), comma-separated, or group alias (default: mp3d_double_256x512)
                    Models: mp3d_double_256x512, mp3d_single_256x512,
                            mp3d_double_512x1024, mp3d_single_512x1024,
                            loc360_double_256x512, loc360_single_256x512,
                            loc360_double_512x1024, loc360_single_512x1024
                    Groups: mp3d, loc360, all
  --all-views       Evaluate all target views instead of strict --novel-only (default: novel-only)
  --gpus LIST       Comma-separated GPU indices (default: ${CUDA_VISIBLE_DEVICES:-0})
  --data-dir DIR    Directory for HF downloads and extracted eval sets (default: <repo>/hf_data)
  --ckpt-dir DIR    Directory containing <name>/model.safetensors
                    (default: <data-dir>/checkpoints/cylindersplat_plus)
  --out-dir DIR     Output root for logs and metrics.json (default: <repo>/workdirs/reproduce_plus)
  -h, --help        Show this help message

Environment:
  HF_ENDPOINT       Optional Hugging Face mirror (e.g. https://hf-mirror.com)
  PYTHON            Python executable (default: python)
USAGE
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case $1 in
    --model)
      [ $# -ge 2 ] || { echo "--model requires an argument" >&2; usage 2; }
      MODEL=$2; shift 2 ;;
    --all-views)
      ALL_VIEWS=1; shift ;;
    --gpus)
      [ $# -ge 2 ] || { echo "--gpus requires an argument" >&2; usage 2; }
      GPUS=$2; shift 2 ;;
    --data-dir)
      [ $# -ge 2 ] || { echo "--data-dir requires an argument" >&2; usage 2; }
      DATA_DIR=$2; shift 2 ;;
    --ckpt-dir)
      [ $# -ge 2 ] || { echo "--ckpt-dir requires an argument" >&2; usage 2; }
      CKPT_DIR=$2; shift 2 ;;
    --out-dir)
      [ $# -ge 2 ] || { echo "--out-dir requires an argument" >&2; usage 2; }
      OUT_DIR=$2; shift 2 ;;
    -h|--help)
      usage 0 ;;
    *)
      echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

# Resolve requested model list (supporting individual names, comma lists, mp3d, loc360, all)
WANTED_NAMES=()
IFS=, read -ra TOKENS <<< "$MODEL"
for tok in "${TOKENS[@]}"; do
  case "$tok" in
    all)
      for job in "${ALL_JOBS[@]}"; do WANTED_NAMES+=("${job%%|*}"); done ;;
    mp3d)
      for job in "${ALL_JOBS[@]}"; do
        name=${job%%|*}
        [[ $name == mp3d_* ]] && WANTED_NAMES+=("$name")
      done ;;
    loc360)
      for job in "${ALL_JOBS[@]}"; do
        name=${job%%|*}
        [[ $name == loc360_* ]] && WANTED_NAMES+=("$name")
      done ;;
    mp3d_double_256x512|mp3d_single_256x512|mp3d_double_512x1024|mp3d_single_512x1024|\
    loc360_double_256x512|loc360_single_256x512|loc360_double_512x1024|loc360_single_512x1024)
      WANTED_NAMES+=("$tok") ;;
    *)
      echo "unknown --model value: '$tok'" >&2
      echo "valid models: mp3d_double_256x512 mp3d_single_256x512 mp3d_double_512x1024 mp3d_single_512x1024 loc360_double_256x512 loc360_single_256x512 loc360_double_512x1024 loc360_single_512x1024 (or groups: mp3d loc360 all)" >&2
      exit 2 ;;
  esac
done

SELECTED=()
NEED_MP3D=0
NEED_LOC360=0
for job in "${ALL_JOBS[@]}"; do
  name=${job%%|*}
  matched=0
  for w in "${WANTED_NAMES[@]}"; do
    if [ "$w" = "$name" ]; then matched=1; break; fi
  done
  if [ "$matched" = 1 ]; then
    SELECTED+=("$job")
    case $name in loc360_*) NEED_LOC360=1 ;; *) NEED_MP3D=1 ;; esac
  fi
done
if [ ${#SELECTED[@]} -eq 0 ]; then
  echo "no checkpoints selected for --model $MODEL" >&2
  exit 2
fi

mkdir -p "$DATA_DIR" "$OUT_DIR"
DATA_DIR=$(cd "$DATA_DIR" && pwd)
OUT_DIR=$(cd "$OUT_DIR" && pwd)
CUSTOM_CKPT_DIR=0
if [ -n "$CKPT_DIR" ]; then
  CUSTOM_CKPT_DIR=1
  mkdir -p "$CKPT_DIR"
  CKPT_DIR=$(cd "$CKPT_DIR" && pwd)
else
  CKPT_DIR=$DATA_DIR/checkpoints/cylindersplat_plus
fi

# Determine which eval archives and checkpoints are missing and need HF download
ARCHIVES=()
if [ $NEED_MP3D = 1 ]; then
  if [ ! -f "$DATA_DIR/pano_grf/.extracted_pano_grf_evalsets_images.tar" ] && {
    [ ! -d "$DATA_DIR/pano_grf/png_render_test_1024x512_seq_len_3_m3d_dist_1.0" ] ||
    [ ! -d "$DATA_DIR/pano_grf/png_render_test_1024x512_seq_len_3_replica_dist_0.5" ] ||
    [ ! -d "$DATA_DIR/pano_grf/png_render_test_1024x512_seq_len_3_residential_dist_0.15" ];
  }; then
    ARCHIVES+=(eval/pano_grf_evalsets_images.tar)
  fi
  if [ ! -f "$DATA_DIR/pano_grf/.extracted_pano_grf_evalsets_depth.tar" ] && {
    ! find "$DATA_DIR/pano_grf/png_render_test_1024x512_seq_len_3_m3d_dist_0.5" -maxdepth 3 -name 'depth_metric.npy' -print -quit 2>/dev/null | grep -q . ||
    ! find "$DATA_DIR/pano_grf/png_render_test_1024x512_seq_len_3_m3d_dist_0.5" -maxdepth 3 -name 'depth_anywhere.png' -print -quit 2>/dev/null | grep -q .;
  }; then
    ARCHIVES+=(eval/pano_grf_evalsets_depth.tar)
  fi
fi
if [ $NEED_LOC360 = 1 ]; then
  if [ ! -f "$DATA_DIR/360Loc/.extracted_360Loc_atrium_images.tar" ] &&
     ! find "$DATA_DIR/360Loc/atrium" -maxdepth 4 -name 'camera_pose.json' -print -quit 2>/dev/null | grep -q .; then
    ARCHIVES+=(eval/360Loc_atrium_images.tar)
  fi
  if [ ! -f "$DATA_DIR/360Loc/.extracted_360Loc_atrium_depth.tar" ] && {
    ! find "$DATA_DIR/360Loc/atrium" -maxdepth 4 -type d -name 'depth_metric' -print -quit 2>/dev/null | grep -q . ||
    ! find "$DATA_DIR/360Loc/atrium" -maxdepth 4 -type d -name 'depthanywhere' -print -quit 2>/dev/null | grep -q .;
  }; then
    ARCHIVES+=(eval/360Loc_atrium_depth.tar)
  fi
fi

FILES=("${ARCHIVES[@]}")
SYNC_CKPTS=()
for job in "${SELECTED[@]}"; do
  name=${job%%|*}
  if [ "$CUSTOM_CKPT_DIR" = 1 ] && [ -f "$CKPT_DIR/$name/model.safetensors" ]; then
    echo "   using existing checkpoint in --ckpt-dir: $CKPT_DIR/$name/model.safetensors"
    continue
  fi
  FILES+=("checkpoints/cylindersplat_plus/$name/model.safetensors")
  if [ "$CUSTOM_CKPT_DIR" = 1 ]; then
    SYNC_CKPTS+=("$name")
  fi
done

if [ ${#FILES[@]} -gt 0 ]; then
  echo "== 1/4 download from ${HF_ENDPOINT:-https://huggingface.co} ($HF_REPO) into $DATA_DIR"
  "$PYTHON" - "$HF_REPO" "$DATA_DIR" SHA256SUMS "${FILES[@]}" <<'EOF'
import os
import sys
import time

# The default 10 s timeouts and single attempt are fragile on slow or flaky links (connections to the storage
# host can fail for minutes at a time); each retry resumes the partial file.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

repo, local_dir, *files = sys.argv[1:]
for name in files:
    print(f"   {name}", flush=True)
    for attempt in range(1, 21):
        try:
            hf_hub_download(repo, name, repo_type="dataset", local_dir=local_dir)
            break
        except (EntryNotFoundError, RepositoryNotFoundError):
            raise
        except Exception as e:
            if attempt == 20:
                raise
            wait = min(30 * attempt, 300)
            print(f"   attempt {attempt} failed ({type(e).__name__}); retrying in {wait} s", flush=True)
            time.sleep(wait)
EOF

  echo "== 2/4 check SHA-256"
  (
    cd "$DATA_DIR"
    for f in "${FILES[@]}"; do
      line=$(awk -v p="./$f" -v q="$f" '$2 == p || $2 == q' SHA256SUMS | head -n 1)
      [ -n "$line" ] || { echo "$f is not listed in SHA256SUMS" >&2; exit 1; }
      stamp=".sha256_ok/$f"
      if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$line" ] && [ ! "$f" -nt "$stamp" ]; then continue; fi
      echo "$line" | sha256sum -c --quiet || { echo "checksum mismatch: $f (delete it and run again)" >&2; exit 1; }
      mkdir -p "$(dirname "$stamp")" && echo "$line" > "$stamp"
    done
  )

  for name in "${SYNC_CKPTS[@]}"; do
    mkdir -p "$CKPT_DIR/$name"
    cp -f "$DATA_DIR/checkpoints/cylindersplat_plus/$name/model.safetensors" "$CKPT_DIR/$name/model.safetensors"
  done
else
  echo "== 1/4 download: skipped (all selected checkpoints and eval data already present)"
  echo "== 2/4 check SHA-256: skipped (no HF downloads required)"
fi

echo "== 3/4 extract"
extract() {  # archive, destination root
  local stamp=$2/.extracted_$(basename "$1")
  [ -f "$stamp" ] && return 0
  echo "   $1 -> $2"
  mkdir -p "$2" && tar -xf "$DATA_DIR/$1" -C "$2" && touch "$stamp"
}
if [ ${#ARCHIVES[@]} -eq 0 ]; then
  echo "   eval data already extracted"
else
  for a in "${ARCHIVES[@]}"; do
    case $a in
      eval/pano_grf_*) extract "$a" "$DATA_DIR/pano_grf" ;;
      eval/360Loc_*)   extract "$a" "$DATA_DIR/360Loc" ;;
    esac
  done
fi

MODE=novel
EVAL_FLAGS=(--novel-only --strict-load)
if [ $ALL_VIEWS = 1 ]; then
  MODE=all_views
  EVAL_FLAGS=(--strict-load)
fi
MODE_OUT_DIR=$OUT_DIR/$MODE
mkdir -p "$MODE_OUT_DIR"

echo "== 4/4 evaluate ($MODE) on GPU(s) $GPUS; logs and metrics.json in $MODE_OUT_DIR/<name>/"
export CYLINDERSPLAT_PANO_GRF=$DATA_DIR/pano_grf
export CYLINDERSPLAT_360LOC=$DATA_DIR/360Loc
cd "$REPO"

run_job() {  # job, gpu
  local name dataset config
  IFS='|' read -r name dataset config <<< "$1"
  if [ -f "$MODE_OUT_DIR/$name/metrics.json" ]; then
    echo "   $name: done before"
    return 0
  fi
  echo "   $name: started on GPU $2 ($MODE)"
  mkdir -p "$MODE_OUT_DIR/$name"
  if CUDA_VISIBLE_DEVICES=$2 "$PYTHON" evaluate.py \
      --dataset "$dataset" \
      --py-config "configs/OmniScene/cylindersplat_plus/$config" \
      --ckpt "$CKPT_DIR/$name" \
      --out-dir "$MODE_OUT_DIR/$name" \
      "${EVAL_FLAGS[@]}" > "$MODE_OUT_DIR/$name/stdout.log" 2>&1; then
    echo "   $name: finished"
  else
    echo "   $name: FAILED, see $MODE_OUT_DIR/$name/stdout.log"
  fi
}

IFS=, read -ra GPU_LIST <<< "$GPUS"
for k in "${!GPU_LIST[@]}"; do
  (
    for ((j = k; j < ${#SELECTED[@]}; j += ${#GPU_LIST[@]})); do
      run_job "${SELECTED[j]}" "${GPU_LIST[k]}"
    done
  ) &
done
wait

"$PYTHON" - "$MODE_OUT_DIR" "$MODE" "${SELECTED[@]%%|*}" <<'EOF'
import json
import os
import sys

# Verified CylinderSplat+ reference metrics: (WS-PSNR, SSIM, LPIPS, PCC).
# For MP3D models, 'total' averages all 7 PanoGRF test buckets (n=71 scenes);
# for 360Loc models, 'total' is the 500-sample atrium test split with PCC against Depth Anywhere.
EXPECTED_NOVEL = {
    "mp3d_double_256x512": {
        "m3d_0.5": (29.0917, 0.9304, 0.0696, 0.9247),
        "m3d_0.75": (24.8782, 0.8466, 0.1463, 0.8883),
        "m3d_1.0": (22.0576, 0.7694, 0.2215, 0.8314),
        "replica_0.5": (31.1714, 0.9605, 0.0536, 0.8952),
        "residential_0.15": (32.3020, 0.9322, 0.1010, 0.7885),
        "total": (29.4016, 0.9144, 0.0900, 0.8977),
    },
    "mp3d_double_512x1024": {
        "m3d_0.5": (28.7124, 0.9259, 0.0980, 0.9250),
        "m3d_0.75": (24.7843, 0.8531, 0.1812, 0.8963),
        "m3d_1.0": (21.9716, 0.7908, 0.2595, 0.8368),
        "replica_0.5": (30.5956, 0.9626, 0.0673, 0.8789),
        "residential_0.15": (32.1291, 0.9207, 0.1306, 0.7641),
        "total": (28.8348, 0.9152, 0.1152, 0.8941),
    },
    "mp3d_single_256x512": {
        "m3d_0.5": (23.8886, 0.8030, 0.1539, 0.8585),
        "m3d_0.75": (20.8785, 0.7079, 0.2598, 0.8055),
        "m3d_1.0": (18.9667, 0.6265, 0.3309, 0.7894),
        "replica_0.5": (25.4840, 0.8949, 0.0986, 0.8546),
        "residential_0.15": (29.5499, 0.8967, 0.1109, 0.7522),
        "total": (24.8362, 0.8254, 0.1528, 0.8528),
    },
    "mp3d_single_512x1024": {
        "m3d_0.5": (23.5967, 0.8041, 0.2061, 0.8611),
        "m3d_0.75": (20.9006, 0.7358, 0.3007, 0.8023),
        "m3d_1.0": (18.9744, 0.6820, 0.3671, 0.7921),
        "replica_0.5": (24.6851, 0.8931, 0.1225, 0.8668),
        "residential_0.15": (28.3845, 0.8695, 0.1645, 0.7916),
        "total": (24.3007, 0.8312, 0.1889, 0.8576),
    },
    "loc360_double_256x512": {
        "total": (24.3868, 0.8325, 0.1515, 0.8311),
    },
    "loc360_single_256x512": {
        "total": (20.9786, 0.7297, 0.2208, 0.8154),
    },
    "loc360_double_512x1024": {
        "total": (23.7803, 0.8217, 0.1727, 0.8311),
    },
    "loc360_single_512x1024": {
        "total": (20.3959, 0.7025, 0.2473, 0.8076),
    },
}

EXPECTED_ALL = {
    "mp3d_double_256x512": {
        "m3d_0.5": (35.1081, 0.9690, 0.0348, 0.9017),
        "m3d_0.75": (31.5913, 0.9276, 0.0849, 0.8438),
        "m3d_1.0": (28.9754, 0.8931, 0.1285, 0.8077),
        "replica_0.5": (36.3978, 0.9816, 0.0310, 0.8910),
        "residential_0.15": (35.6533, 0.9674, 0.0535, 0.7877),
        "total": (34.8629, 0.9601, 0.0504, 0.8818),
    },
    "mp3d_double_512x1024": {
        "m3d_0.5": (36.0760, 0.9696, 0.0454, 0.9000),
        "m3d_0.75": (31.7135, 0.9263, 0.1038, 0.8660),
        "m3d_1.0": (27.7849, 0.8713, 0.1654, 0.7256),
        "replica_0.5": (37.7140, 0.9839, 0.0350, 0.8789),
        "residential_0.15": (37.0003, 0.9621, 0.0690, 0.7642),
        "total": (35.3190, 0.9566, 0.0642, 0.8685),
    },
    "mp3d_single_256x512": {
        "m3d_0.5": (30.1864, 0.8675, 0.1037, 0.8835),
        "m3d_0.75": (28.1797, 0.8041, 0.1743, 0.8506),
        "m3d_1.0": (26.9051, 0.7499, 0.2218, 0.8375),
        "replica_0.5": (31.3170, 0.9292, 0.0672, 0.8730),
        "residential_0.15": (34.0815, 0.9295, 0.0758, 0.7527),
        "total": (30.8403, 0.8825, 0.1032, 0.8757),
    },
    "mp3d_single_512x1024": {
        "m3d_0.5": (29.6825, 0.8681, 0.1398, 0.8844),
        "m3d_0.75": (27.8850, 0.8225, 0.2029, 0.8475),
        "m3d_1.0": (26.6009, 0.7867, 0.2471, 0.8381),
        "replica_0.5": (30.4450, 0.9280, 0.0839, 0.8828),
        "residential_0.15": (32.6492, 0.9084, 0.1152, 0.7901),
        "total": (30.1516, 0.8861, 0.1284, 0.8791),
    },
    "loc360_double_256x512": {
        "total": (28.6350, 0.9042, 0.0916, 0.8308),
    },
    "loc360_single_256x512": {
        "total": (26.1957, 0.8162, 0.1514, 0.8219),
    },
    "loc360_double_512x1024": {
        "total": (28.4087, 0.8989, 0.1045, 0.8307),
    },
    "loc360_single_512x1024": {
        "total": (26.1124, 0.7987, 0.1687, 0.8148),
    },
}

LABELS = {
    "m3d_0.5": "M3D 1.0 m",
    "m3d_0.75": "M3D 1.5 m",
    "m3d_1.0": "M3D 2.0 m",
    "replica_0.5": "Replica",
    "residential_0.15": "Residential",
    "total": "Total",
}

out_dir, mode, *names = sys.argv[1:]
expected_table = EXPECTED_ALL if mode == "all_views" else EXPECTED_NOVEL
mode_label = "all-views" if mode == "all_views" else "novel-only"

print(f"\nCylinderSplat+ reproduction summary ({mode_label}):")
print(
    f"{'model':24s} {'split':11s} {'WS-PSNR':>8s} {'SSIM':>7s} {'LPIPS':>7s} {'PCC':>7s}"
    f"  {'ref WS-PSNR (diff)':>19s} {'ref SSIM':>8s} {'ref LPIPS':>9s} {'ref PCC':>7s}"
)
print("-" * 117)

missing = 0
for name in names:
    path = os.path.join(out_dir, name, "metrics.json")
    if not os.path.isfile(path):
        print(f"{name:24s} no metrics.json (see {os.path.join(out_dir, name, 'stdout.log')})")
        missing += 1
        continue
    with open(path) as f:
        record = json.load(f)
    for key, exp in expected_table[name].items():
        if key == "total":
            m = record["total"]["metrics"]
            label = "360Loc" if name.startswith("loc360_") else LABELS[key]
        else:
            m = record["scenes"][key]["metrics"]
            label = LABELS[key]
        diff = m["wspsnr"] - exp[0]
        if abs(diff) < 5e-4:
            diff = 0.0
        print(
            f"{name:24s} {label:11s} {m['wspsnr']:8.3f} {m['ssim']:7.4f} {m['lpips']:7.4f} {m['pcc']:7.4f}"
            f"  {exp[0]:8.3f} ({diff:+7.3f}) {exp[1]:8.4f} {exp[2]:9.4f} {exp[3]:7.4f}"
        )
sys.exit(1 if missing else 0)
EOF
