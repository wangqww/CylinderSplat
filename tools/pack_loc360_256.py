#!/usr/bin/env python3
"""Lossless pre-resized 360Loc dataset packer and bit-identity verifier.

Builds a compact, fast-I/O 360Loc tree (default 256x512; also supports arbitrary --height/--width
such as 512x1024) across the exact 18 `*360*` sequences consumed by Dataset360Loc
(13 train sequences under concourse/hall/piatrium + 5 eval sequences under atrium):

  - image/<stem>.png:               PIL LANCZOS resize to (width, height), saved as lossless PNG
  - depth_metric/<stem>_depth.npy:  float32 (1, height, width) via torch nearest-neighbor resize
                                    (copied verbatim when already float32 (1, height, width))
  - camera_pose.json:               copied verbatim for all 18 sequences
  - atrium ONLY:
      depthanywhere/<stem>_depth_anywhere.png: copied verbatim
      depth_metric/<stem>_conf.npy:            float32 (1, height, width) nearest resize
                                               (copied verbatim when already (1, height, width))

Omitted intentionally: train depth_metric/*_conf.npy, train depthanywhere/, LiDAR depth/*.png,
non-360 folders, and AppleDouble (`._*`) sidecar files.

IMPORTANT:
  Because train `depth_metric/*_conf.npy` files are omitted from the packed tree, training with
  `Dataset360Loc(stage="train")` against a packed directory REQUIRES `skip_unused_depths=True`
  (set `dataset_params.skip_unused_depths = True` in config; otherwise `stage="train"` with
  `skip_unused_depths=False` will raise `FileNotFoundError`). Evaluation (`stage="val"`, both
  `loc360_double_256` and `loc360_double_256_da`) is 100% self-contained and bit-identical.

All writes use same-directory atomic temp files + `os.replace` (zero `/tmp` usage).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.loc360_dataloader_double_all_512 import Dataset360Loc, _resolve_image_path  # noqa: E402
from data.paths import LOC360_ROOT  # noqa: E402
from model.utils.ops import get_panorama_ray_directions  # noqa: E402

TRAIN_LOCATIONS = ("concourse", "hall", "piatrium")
VAL_LOCATIONS = ("atrium",)
SEQ_FOLDERS = ("mapping", "query_360")


def discover_sequences(root: Path, locations: Sequence[str]) -> List[Path]:
    """Return sorted `*360*` sequence directories under `root/<loc>/{mapping,query_360}`."""
    found: List[Path] = []
    for loc in locations:
        for folder in SEQ_FOLDERS:
            parent = root / loc / folder
            if not parent.is_dir():
                continue
            seqs = sorted(p for p in parent.glob("*360*") if p.is_dir())
            found.extend(seqs)
    return found


def _tmp_path_for(dst: Path) -> Path:
    return dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"


def _atomic_copy(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return dst.stat().st_size


def _atomic_save_png(img: Image.Image, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        img.save(tmp, format="PNG")
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return dst.stat().st_size


def _atomic_save_npy(arr: np.ndarray, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        with open(tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return dst.stat().st_size


def _pack_npy_nearest(src_npy: Path, dst_npy: Path, height: int, width: int) -> int:
    arr = np.load(src_npy, allow_pickle=False)
    if arr.dtype == np.float32 and arr.ndim == 3 and arr.shape == (1, height, width):
        return _atomic_copy(src_npy, dst_npy)
    t = torch.tensor(arr, dtype=torch.float32)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if tuple(t.shape[-2:]) != (height, width):
        t = F.interpolate(t.unsqueeze(0), size=(height, width), mode="nearest").squeeze(0)
    out = np.ascontiguousarray(t.numpy(), dtype=np.float32)
    return _atomic_save_npy(out, dst_npy)


def _pack_frame(
    src_seq: Path,
    dst_seq: Path,
    frame: str,
    height: int,
    width: int,
    is_val: bool,
) -> Tuple[int, int]:
    """Pack one frame's RGB PNG, depth_metric npy, and (for atrium) conf npy + depthanywhere PNG."""
    stem = Path(frame).stem
    written_files = 0
    written_bytes = 0

    src_img = _resolve_image_path(src_seq / "image" / frame)
    with Image.open(src_img) as pil_img:
        if pil_img.mode != "RGB":
            raise ValueError(f"{src_img}: expected RGB image, got mode {pil_img.mode!r}")
        resized = pil_img.resize([width, height], Image.LANCZOS)
        written_bytes += _atomic_save_png(resized, dst_seq / "image" / f"{stem}.png")
        written_files += 1

    src_depth = src_seq / "depth_metric" / f"{stem}_depth.npy"
    written_bytes += _pack_npy_nearest(src_depth, dst_seq / "depth_metric" / f"{stem}_depth.npy", height, width)
    written_files += 1

    if is_val:
        src_conf = src_seq / "depth_metric" / f"{stem}_conf.npy"
        written_bytes += _pack_npy_nearest(src_conf, dst_seq / "depth_metric" / f"{stem}_conf.npy", height, width)
        written_files += 1

        src_da = src_seq / "depthanywhere" / f"{stem}_depth_anywhere.png"
        written_bytes += _atomic_copy(src_da, dst_seq / "depthanywhere" / f"{stem}_depth_anywhere.png")
        written_files += 1

    return written_files, written_bytes


def pack_dataset(
    src: Path,
    dst: Path,
    height: int = 256,
    width: int = 512,
    workers: int = 16,
    quiet: bool = False,
) -> Dict[str, int]:
    """Pack all `*360*` sequences from `src` into `dst` at `(height, width)`."""
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    if src == dst:
        raise ValueError(f"--dst must differ from --src ({src})")
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    train_seqs = discover_sequences(src, TRAIN_LOCATIONS)
    val_seqs = discover_sequences(src, VAL_LOCATIONS)
    all_seqs = [(s, False) for s in train_seqs] + [(s, True) for s in val_seqs]
    if not all_seqs:
        raise FileNotFoundError(f"No *360* sequences found under {src}")

    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total_frames = 0
    total_files = 0
    total_bytes = 0

    for seq_idx, (src_seq, is_val) in enumerate(all_seqs, start=1):
        rel = src_seq.relative_to(src)
        dst_seq = dst / rel
        pose_src = src_seq / "camera_pose.json"
        with open(pose_src) as f:
            poses = json.load(f)
        frames = list(poses.keys())
        seq_bytes = _atomic_copy(pose_src, dst_seq / "camera_pose.json")
        seq_files = 1

        seq_t0 = time.perf_counter()
        if workers == 1:
            results = [_pack_frame(src_seq, dst_seq, fr, height, width, is_val) for fr in frames]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_pack_frame, src_seq, dst_seq, fr, height, width, is_val) for fr in frames
                ]
                results = [fut.result() for fut in futures]

        for nf, nb in results:
            seq_files += nf
            seq_bytes += nb
        total_frames += len(frames)
        total_files += seq_files
        total_bytes += seq_bytes

        if not quiet:
            split_tag = "val" if is_val else "train"
            dt = time.perf_counter() - seq_t0
            print(
                f"[{seq_idx:2d}/{len(all_seqs)}] ({split_tag:5s}) {rel}: "
                f"{len(frames):4d} frames, {seq_bytes / (1024 * 1024):7.2f} MiB ({dt:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if not quiet:
        print(
            f"Packed {len(all_seqs)} sequences ({len(train_seqs)} train, {len(val_seqs)} val), "
            f"{total_frames} frames, {total_files} files, {total_bytes / (1024 ** 3):.3f} GiB "
            f"into {dst} in {elapsed:.1f}s.",
            flush=True,
        )
    return {
        "train_sequences": len(train_seqs),
        "val_sequences": len(val_seqs),
        "frames": total_frames,
        "files": total_files,
        "bytes": total_bytes,
    }


def _assert_bit_identical(a: torch.Tensor, b: torch.Tensor, label: str) -> float:
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f"{label}: shape/dtype mismatch: src=({a.shape}, {a.dtype}) vs dst=({b.shape}, {b.dtype})")
    both_nan = torch.isnan(a) & torch.isnan(b)
    if not torch.all((a == b) | both_nan):
        finite = torch.isfinite(a) & torch.isfinite(b)
        max_diff = float((a[finite] - b[finite]).abs().max().item()) if finite.any() else float("inf")
        raise AssertionError(f"{label}: non-zero diff detected (max|diff|={max_diff})")
    finite = torch.isfinite(a) & torch.isfinite(b)
    if not finite.any():
        return 0.0
    return float((a[finite] - b[finite]).abs().max().item())


def _configure_dataset(ds: Dataset360Loc, sequences: List[Path], height: int, width: int, times_per_scene: int):
    ds.data = list(sequences)
    ds.height = height
    ds.width = width
    ds.direction = get_panorama_ray_directions(height, width)
    ds.times_per_scene = times_per_scene
    return ds


def verify_pack(
    src: Path,
    dst: Path,
    height: int = 256,
    width: int = 512,
    num_samples: int = 20,
    seed: int = 12345,
    quiet: bool = False,
) -> Dict[str, float]:
    """Verify bit-identity (max|diff| == 0.0) between `--src` and `--dst` via Dataset360Loc."""
    if num_samples <= 0:
        return {"train_checked": 0, "val_checked": 0, "max_rgb_diff": 0.0, "max_depth_diff": 0.0}

    src = Path(src).resolve()
    dst = Path(dst).resolve()
    train_src = discover_sequences(src, TRAIN_LOCATIONS)
    train_dst = discover_sequences(dst, TRAIN_LOCATIONS)
    val_src = discover_sequences(src, VAL_LOCATIONS)
    val_dst = discover_sequences(dst, VAL_LOCATIONS)

    if [p.relative_to(src) for p in train_src] != [p.relative_to(dst) for p in train_dst]:
        raise AssertionError("Train sequence list mismatch between src and dst")
    if [p.relative_to(src) for p in val_src] != [p.relative_to(dst) for p in val_dst]:
        raise AssertionError("Val (atrium) sequence list mismatch between src and dst")

    if train_src and val_src:
        n_train = max(1, num_samples // 2)
        n_val = max(1, num_samples - n_train)
    elif train_src:
        n_train, n_val = num_samples, 0
    elif val_src:
        n_train, n_val = 0, num_samples
    else:
        raise AssertionError(f"No *360* sequences to verify under {src}")

    max_rgb_diff = 0.0
    max_depth_diff = 0.0
    max_da_diff = 0.0
    max_conf_diff = 0.0
    train_checked = 0
    val_checked = 0

    if n_train > 0:
        times_tr = max(1, math.ceil(n_train / len(train_src)))
        ds_src = _configure_dataset(
            Dataset360Loc(stage="train", interleave=True, skip_unused_depths=True),
            train_src,
            height,
            width,
            times_tr,
        )
        ds_dst = _configure_dataset(
            Dataset360Loc(stage="train", interleave=True, skip_unused_depths=True),
            train_dst,
            height,
            width,
            times_tr,
        )
        torch.manual_seed(seed)
        src_samples = list(itertools.islice(ds_src, n_train))
        torch.manual_seed(seed)
        dst_samples = list(itertools.islice(ds_dst, n_train))
        if len(src_samples) != len(dst_samples) or len(src_samples) == 0:
            raise AssertionError(f"Train sample count mismatch: {len(src_samples)} vs {len(dst_samples)}")

        for idx, (s_src, s_dst) in enumerate(zip(src_samples, dst_samples)):
            max_rgb_diff = max(
                max_rgb_diff,
                _assert_bit_identical(s_src["inputs"]["rgb"], s_dst["inputs"]["rgb"], f"train[{idx}].inputs.rgb"),
                _assert_bit_identical(s_src["outputs"]["rgb"], s_dst["outputs"]["rgb"], f"train[{idx}].outputs.rgb"),
            )
            max_depth_diff = max(
                max_depth_diff,
                _assert_bit_identical(
                    s_src["inputs_pix"]["depth_m"], s_dst["inputs_pix"]["depth_m"], f"train[{idx}].inputs_pix.depth_m"
                ),
            )
            _assert_bit_identical(s_src["inputs_pix"]["c2w"], s_dst["inputs_pix"]["c2w"], f"train[{idx}].ctx.c2w")
            _assert_bit_identical(s_src["outputs"]["c2w"], s_dst["outputs"]["c2w"], f"train[{idx}].tgt.c2w")
            for k_path, tensor in (
                ("outputs.depth", s_dst["outputs"]["depth"]),
                ("outputs.depth_m", s_dst["outputs"]["depth_m"]),
                ("outputs.conf_m", s_dst["outputs"]["conf_m"]),
            ):
                if tuple(tensor.shape[-3:]) != (1, 1, 1) or not torch.all(tensor == 0):
                    raise AssertionError(f"train[{idx}].{k_path}: expected zero (n,1,1,1) placeholder, got {tensor.shape}")
            dst_cm = s_dst["inputs_pix"]["conf_m"]
            dst_cmv = s_dst["inputs_pix"]["conf_m_valid"]
            exp_cm_shape = tuple(s_dst["inputs_pix"]["depth_m"].shape)
            exp_cmv_shape = (exp_cm_shape[0], 1, 1, 1)
            if tuple(dst_cm.shape) != exp_cm_shape:
                raise AssertionError(f"train[{idx}].inputs_pix.conf_m: expected shape {exp_cm_shape}, got {tuple(dst_cm.shape)}")
            if dst_cmv.dtype != torch.bool or tuple(dst_cmv.shape) != exp_cmv_shape:
                raise AssertionError(
                    f"train[{idx}].inputs_pix.conf_m_valid: expected bool {exp_cmv_shape}, got {dst_cmv.dtype} {tuple(dst_cmv.shape)}"
                )
            src_cm = s_src["inputs_pix"]["conf_m"]
            src_cmv = s_src["inputs_pix"]["conf_m_valid"]
            for vi in range(exp_cm_shape[0]):
                if bool(dst_cmv[vi].item()):
                    if bool(src_cmv[vi].item()):
                        max_conf_diff = max(
                            max_conf_diff,
                            _assert_bit_identical(src_cm[vi], dst_cm[vi], f"train[{idx}].inputs_pix.conf_m[{vi}]"),
                        )
                elif not torch.all(dst_cm[vi] == 0):
                    raise AssertionError(f"train[{idx}].inputs_pix.conf_m[{vi}]: expected zeros when conf_m_valid=False")
            train_checked += 1

    if n_val > 0:
        times_val = max(2, math.ceil(n_val / len(val_src)))
        # Exact Dataset360Loc configuration used by data/loc360_dataloader_da.py (loc360_double_256_da).
        ds_src = _configure_dataset(
            Dataset360Loc(stage="val", pcc_reference="depth_anywhere"),
            val_src,
            height,
            width,
            times_val,
        )
        ds_dst = _configure_dataset(
            Dataset360Loc(stage="val", pcc_reference="depth_anywhere"),
            val_dst,
            height,
            width,
            times_val,
        )
        src_samples = list(itertools.islice(ds_src, n_val))
        dst_samples = list(itertools.islice(ds_dst, n_val))
        if len(src_samples) != len(dst_samples) or len(src_samples) == 0:
            raise AssertionError(f"Val sample count mismatch: {len(src_samples)} vs {len(dst_samples)}")

        for idx, (s_src, s_dst) in enumerate(zip(src_samples, dst_samples)):
            max_rgb_diff = max(
                max_rgb_diff,
                _assert_bit_identical(s_src["inputs"]["rgb"], s_dst["inputs"]["rgb"], f"val[{idx}].inputs.rgb"),
                _assert_bit_identical(s_src["outputs"]["rgb"], s_dst["outputs"]["rgb"], f"val[{idx}].outputs.rgb"),
            )
            max_da_diff = max(
                max_da_diff,
                _assert_bit_identical(
                    s_src["outputs"]["depth"], s_dst["outputs"]["depth"], f"val[{idx}].outputs.depth(da)"
                ),
            )
            max_depth_diff = max(
                max_depth_diff,
                _assert_bit_identical(
                    s_src["inputs_pix"]["depth_m"], s_dst["inputs_pix"]["depth_m"], f"val[{idx}].inputs_pix.depth_m"
                ),
                _assert_bit_identical(
                    s_src["outputs"]["depth_m"], s_dst["outputs"]["depth_m"], f"val[{idx}].outputs.depth_m"
                ),
            )
            max_conf_diff = max(
                max_conf_diff,
                _assert_bit_identical(
                    s_src["inputs_pix"]["conf_m"], s_dst["inputs_pix"]["conf_m"], f"val[{idx}].inputs_pix.conf_m"
                ),
                _assert_bit_identical(
                    s_src["outputs"]["conf_m"], s_dst["outputs"]["conf_m"], f"val[{idx}].outputs.conf_m"
                ),
            )
            _assert_bit_identical(s_src["inputs_pix"]["c2w"], s_dst["inputs_pix"]["c2w"], f"val[{idx}].ctx.c2w")
            _assert_bit_identical(s_src["outputs"]["c2w"], s_dst["outputs"]["c2w"], f"val[{idx}].tgt.c2w")
            val_checked += 1

    if not quiet:
        print(
            f"Verified {train_checked} train + {val_checked} atrium samples at {height}x{width}: "
            f"max|rgb|={max_rgb_diff:.1f}, max|depth_m|={max_depth_diff:.1f}, "
            f"max|da|={max_da_diff:.1f}, max|conf|={max_conf_diff:.1f} (PASS).",
            flush=True,
        )
    return {
        "train_checked": train_checked,
        "val_checked": val_checked,
        "max_rgb_diff": max_rgb_diff,
        "max_depth_diff": max_depth_diff,
        "max_da_diff": max_da_diff,
        "max_conf_diff": max_conf_diff,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Pack 360Loc *360* sequences to lossless pre-resized PNG + nearest depth_metric and verify 0.0 diff."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(os.environ.get("CYLINDERSPLAT_360LOC", str(LOC360_ROOT))),
        help="Source 360Loc root directory (default: $CYLINDERSPLAT_360LOC or data.paths.LOC360_ROOT).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Destination directory for packed 360Loc tree.",
    )
    parser.add_argument("--height", type=int, default=256, help="Output panorama height (default: 256).")
    parser.add_argument("--width", type=int, default=512, help="Output panorama width (default: 512).")
    parser.add_argument("--workers", type=int, default=16, help="Worker thread count (default: 16).")
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=20,
        help="Total train + atrium samples to verify for 0.0 diff after packing (0 to skip; default: 20).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pack_dataset(args.src, args.dst, height=args.height, width=args.width, workers=args.workers)
    if args.verify_samples > 0:
        verify_pack(args.src, args.dst, height=args.height, width=args.width, num_samples=args.verify_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
