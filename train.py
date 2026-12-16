"""CylinderSplat training entry point: one --entry per row of configs/entries.py.

    accelerate launch --config-file configs/accelerate/accel_3proc.yaml train.py \
        --entry mp3d_double_256 \
        --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_256.py \
        --run-id all256 --resume-from <volume_256>/checkpoint-36000 --transfer stage2_to_stage3

    accelerate launch --config-file configs/accelerate/accel_1proc.yaml train.py \
        --entry kansas_double_160 --py-config configs/OmniScene/omni_gs_160x320_VIGOR_cylinder_all.py --run-id kansas

    accelerate launch --config-file configs/accelerate/accel_3proc.yaml train.py \
        --entry mp3d_double_512_ddp3 --py-config configs/OmniScene/omni_gs_160x320_mp3d_cylinder_all_512x1024.py \
        --run-id all512x1024 --resume-from <stage-3 run>/checkpoint-N --transfer stage3_to_stage4_512 \
        --switch ddp_forward=true

A row (configs/entries.py) fixes the loader and its DataLoader keywords, the batch-size
keys, the scheduler, how the training forward and validation are called, the process
count and the setup order. The stage-4 rows (STAGE4_ENTRIES) train on the 512x1024
loader of mp3d_double_512 with the recipe of mp3d_double_256, on 3 or 4 processes.

Every output goes under the work dir (--work-dir, or <runs root>/<run-id>): checkpoint-N,
the `latest` link, logs, the dumped config, switches.json and validation images. The
process works in <work dir>/cwd, so relative writes by the models stay inside the run.
Resuming loads weights only, under the name contract of tools/resume.py (--transfer);
optimizer and scheduler start fresh. Opt-in switches: tools/switches.py (--switch).
"""

import argparse
import importlib
import importlib.util
import json
import logging
import math
import numbers
import os
import os.path as osp
import random
import re
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import mmengine
from mmengine import MMLogger
from mmengine.config import Config

from datetime import timedelta
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration, InitProcessGroupKwargs, DistributedDataParallelKwargs

from tools import switches as switch_registry
from tools.resume import load_weights_only, name_allowed, refuse_source_inside

import warnings

warnings.filterwarnings("ignore")

REPO_ROOT = osp.dirname(osp.abspath(__file__))
ENTRIES_FILE = osp.join(REPO_ROOT, "configs", "entries.py")
# --run-id NAME writes to <runs root>/NAME.
RUNS_ROOT = os.environ.get("CYLINDERSPLAT_RUNS_ROOT", osp.join(REPO_ROOT, "workdirs"))
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def load_entries(path=ENTRIES_FILE):
    # configs/ is not a package; load the table by path.
    spec = importlib.util.spec_from_file_location("cylindersplat_entries", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


entries = load_entries()
STAGE4_ENTRIES = entries.STAGE4_ENTRIES
ENTRIES = dict(entries.ENTRIES, **STAGE4_ENTRIES)
PLUS_ENTRIES = getattr(entries, "PLUS_ENTRIES", {})
ALL_ENTRIES = dict(ENTRIES, **PLUS_ENTRIES)
TRANSFERS = entries.TRANSFERS


def create_logger(log_file=None, is_main_process=False, log_level=logging.INFO):
    if not is_main_process:
        return None
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s  %(levelname)5s  %(message)s")
    console = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        file_handler = logging.FileHandler(filename=log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def default_run_dir(run_id):
    """<runs root>/<run_id>, absolute so that it does not move with the chdir into the scratch cwd."""
    if not _RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run id {run_id!r}: use letters, digits, '.', '_' or '-'")
    return osp.abspath(osp.expanduser(osp.join(RUNS_ROOT, run_id)))


def enter_scratch_cwd(work_dir):
    """Create <work_dir>/cwd and make it the process cwd, so relative writes by the models stay in the run.

    The repository root goes on sys.path first, so imports keep working after the chdir.
    """
    scratch = osp.join(work_dir, "cwd")
    os.makedirs(scratch, exist_ok=True)
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    os.chdir(scratch)


class _RankOffsetWorkerInitFn:
    """Picklable worker_init_fn wrapper offsetting worker RNG seeds by rank * 10007 under DDP."""

    def __init__(self, base_fn, rank: int):
        self.base_fn = base_fn
        self.rank = int(rank)

    def __call__(self, worker_id: int) -> None:
        if self.base_fn is not None:
            self.base_fn(worker_id)
        if self.rank != 0:
            worker_info = torch.utils.data.get_worker_info()
            base_seed = int(worker_info.seed) if worker_info is not None else int(torch.initial_seed())
            shifted = base_seed + self.rank * 10007
            seed32 = shifted % (2**32 - 1)
            random.seed(seed32)
            np.random.seed(seed32)
            torch.manual_seed(shifted)


def build_dataloader(entry, loader_module, stage, batch_size, dataset_extra=None, shuffle=False):
    """One stage's DataLoader: the row's dataset, with the stage's generator seed.

    dataset_extra adds dataset keywords (e.g. loc360_interleave, load_gt_depth, skip_unused_depths,
    skip_rays, fix_opengl_pose). shuffle enables DataLoader shuffling on map-style train loaders
    (switch train_shuffle).
    """
    spec = entry["loader"]
    stage_spec = spec["stages"].get(stage, spec["stages"]["other"])
    ds_kwargs = dict(spec["dataset_kwargs"][stage])
    if dataset_extra:
        ds_kwargs.update(dataset_extra)
    dataset = getattr(loader_module, spec["dataset_class"])(**ds_kwargs)
    num_workers_env = os.environ.get("CYLINDERSPLAT_NUM_WORKERS", "").strip()
    num_workers = int(num_workers_env) if num_workers_env else spec["num_workers"]
    if num_workers < 0:
        raise ValueError(f"CYLINDERSPLAT_NUM_WORKERS must be >= 0, got {num_workers}")
    if spec["dataset_class"] == "Dataset360Loc" and num_workers > 1:
        raise ValueError(
            f"Dataset360Loc requires num_workers <= 1 (got CYLINDERSPLAT_NUM_WORKERS={num_workers}); "
            "multiple workers fragment Dataset360Loc's IterableDataset stream and duplicate caches"
        )
    worker_init_fn = loader_module.worker_init_fn
    if (
        entry.get("plus_mode", False)
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        worker_init_fn = _RankOffsetWorkerInitFn(worker_init_fn, int(torch.distributed.get_rank()))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        generator=loader_module.get_generator(stage_spec["seed"]),
        worker_init_fn=worker_init_fn,
        persistent_workers=bool(stage_spec["persistent_workers"]) and num_workers > 0,
        shuffle=bool(shuffle),
    )


def _get_cfg_attr(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _resolve_train_skip_unused_depths(entry, dataset_config):
    """Read and validate optional dataset_params.skip_unused_depths (True allowed only on Dataset360Loc)."""
    raw = _get_cfg_attr(dataset_config, "skip_unused_depths", False)
    if raw is None:
        raw = False
    if not isinstance(raw, bool):
        raise ValueError(f"dataset_params.skip_unused_depths must be a bool, got {raw!r}")
    if raw and entry["loader"]["dataset_class"] != "Dataset360Loc":
        raise ValueError(
            f"dataset_params.skip_unused_depths=True needs Dataset360Loc, "
            f"not {entry['loader']['dataset_class']}"
        )
    return raw


def _resolve_train_skip_rays(entry, dataset_config):
    """Read and validate optional dataset_params.skip_rays (True allowed only on Dataset360Loc)."""
    raw = _get_cfg_attr(dataset_config, "skip_rays", False)
    if raw is None:
        raw = False
    if not isinstance(raw, bool):
        raise ValueError(f"dataset_params.skip_rays must be a bool, got {raw!r}")
    if raw and entry["loader"]["dataset_class"] != "Dataset360Loc":
        raise ValueError(
            f"dataset_params.skip_rays=True needs Dataset360Loc, "
            f"not {entry['loader']['dataset_class']}"
        )
    return raw


def _resolve_train_load_gt_depth(entry, dataset_config, load_gt_depth_train=None):
    """Read and validate optional MP3D train load_gt_depth flag (default True).

    Accepts top-level `cfg.load_gt_depth_train` and/or `dataset_params.load_gt_depth_train`
    (or `dataset_params.load_gt_depth`). `False` is allowed only on DatasetMP3D train splits.
    """
    candidates = []
    if load_gt_depth_train is not None:
        if not isinstance(load_gt_depth_train, bool):
            raise ValueError(f"cfg.load_gt_depth_train must be a bool, got {load_gt_depth_train!r}")
        candidates.append(("cfg.load_gt_depth_train", load_gt_depth_train))
    if dataset_config is not None:
        for key in ("load_gt_depth_train", "load_gt_depth"):
            raw = _get_cfg_attr(dataset_config, key, None)
            if raw is not None:
                if not isinstance(raw, bool):
                    raise ValueError(f"dataset_params.{key} must be a bool, got {raw!r}")
                candidates.append((f"dataset_params.{key}", raw))
    if not candidates:
        return True
    first_name, first_val = candidates[0]
    for name, val in candidates[1:]:
        if val != first_val:
            raise ValueError(f"conflicting load_gt_depth flags: {first_name}={first_val!r} vs {name}={val!r}")
    if not first_val and entry["loader"]["dataset_class"] != "DatasetMP3D":
        raise ValueError(
            f"load_gt_depth=False needs DatasetMP3D, not {entry['loader']['dataset_class']}"
        )
    return first_val


def _resolve_fix_opengl_pose(entry, dataset_config):
    """Read and validate optional dataset_params.fix_opengl_pose (None when omitted)."""
    raw = _get_cfg_attr(dataset_config, "fix_opengl_pose", None)
    if raw is None:
        return None
    if not isinstance(raw, bool):
        raise ValueError(f"dataset_params.fix_opengl_pose must be a bool, got {raw!r}")
    if raw and entry["loader"]["dataset_class"] != "DatasetMP3D":
        raise ValueError(
            f"dataset_params.fix_opengl_pose=True needs DatasetMP3D, "
            f"not {entry['loader']['dataset_class']}"
        )
    return raw


def build_loaders(
    entry,
    loader_module,
    dataset_config,
    interleave=False,
    train_shuffle=False,
    load_gt_depth_train=None,
):
    train_extra = {}
    val_extra = {}
    if interleave:
        train_extra["interleave"] = True
    if _resolve_train_skip_unused_depths(entry, dataset_config):
        train_extra["skip_unused_depths"] = True
    if _resolve_train_skip_rays(entry, dataset_config):
        train_extra["skip_rays"] = True
    if not _resolve_train_load_gt_depth(entry, dataset_config, load_gt_depth_train=load_gt_depth_train):
        train_extra["load_gt_depth"] = False
    fix_opengl_pose = _resolve_fix_opengl_pose(entry, dataset_config)
    if fix_opengl_pose is not None:
        train_extra["fix_opengl_pose"] = fix_opengl_pose
        val_extra["fix_opengl_pose"] = fix_opengl_pose

    train_dataloader = build_dataloader(
        entry,
        loader_module,
        "train",
        dataset_config[entry["batch_size"]["train"]],
        train_extra or None,
        shuffle=train_shuffle,
    )
    val_bs_key = entry["batch_size"]["val"]
    val_batch_size = _get_cfg_attr(dataset_config, val_bs_key, None)
    if val_batch_size is None:
        val_batch_size = dataset_config[entry["batch_size"]["train"]]
    val_dataloader = build_dataloader(entry, loader_module, "val", val_batch_size, val_extra or None)
    return train_dataloader, val_dataloader


def _resolve_onecycle_kwargs(cfg):
    """Read optional OneCycleLR overrides via getattr (safe for both mmengine Config and SimpleNamespace)."""
    raw_pct = getattr(cfg, "onecycle_pct_start", None)
    raw_div = getattr(cfg, "onecycle_div_factor", None)
    raw_fdiv = getattr(cfg, "onecycle_final_div_factor", None)

    for key, raw in (
        ("onecycle_pct_start", raw_pct),
        ("onecycle_div_factor", raw_div),
        ("onecycle_final_div_factor", raw_fdiv),
    ):
        if raw is not None and (isinstance(raw, bool) or not isinstance(raw, numbers.Real)):
            raise ValueError(f"{key} must be a finite number, got {raw!r}")

    pct_start = 0.01 if raw_pct is None else float(raw_pct)
    div_factor = 25.0 if raw_div is None else float(raw_div)
    final_div_factor = 10000.0 if raw_fdiv is None else float(raw_fdiv)

    if not math.isfinite(pct_start) or not (0.0 < pct_start < 1.0):
        raise ValueError(f"onecycle_pct_start must be finite and in (0, 1), got {raw_pct!r}")
    if not math.isfinite(div_factor) or div_factor <= 0.0:
        raise ValueError(f"onecycle_div_factor must be finite and > 0, got {raw_div!r}")
    if not math.isfinite(final_div_factor) or final_div_factor <= 0.0:
        raise ValueError(f"onecycle_final_div_factor must be finite and > 0, got {raw_fdiv!r}")

    return dict(
        pct_start=pct_start,
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )


def _check_onecycle_total_steps(total_steps, pct_start):
    """Fail fast on the PyTorch OneCycleLR boundary where step_size_up == 0 (ZeroDivisionError)."""
    if isinstance(total_steps, bool) or not isinstance(total_steps, numbers.Integral) or int(total_steps) <= 0:
        raise ValueError(f"OneCycleLR total_steps must be a positive integer, got {total_steps!r}")
    total_steps = int(total_steps)
    if float(pct_start * total_steps) == 1.0:
        raise ValueError(
            f"OneCycleLR invalid schedule: total_steps={total_steps} * onecycle_pct_start={pct_start} == 1.0 "
            "(PyTorch step_size_up == 0); increase total_steps or adjust onecycle_pct_start"
        )
    return total_steps


def _format_lr_group_name(group, idx):
    """Resolve human-readable LR log label for an optimizer param group."""
    raw = group.get("name")
    if not raw:
        return f"lr_g{idx}"
    name = str(raw)
    return name if name.startswith("lr_") else f"lr_{name}"


def build_onecycle_scheduler(optimizer, cfg, train_dataloader, max_num_epochs, per_group_max_lr=False):
    # PanSplat's OneCycle schedule over the whole run (with optional per-group max_lr and overrides).
    max_lr = [g["lr"] for g in optimizer.param_groups] if per_group_max_lr else cfg.lr
    oc_kw = _resolve_onecycle_kwargs(cfg)
    total_steps = _check_onecycle_total_steps(len(train_dataloader) * max_num_epochs + 100, oc_kw["pct_start"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=oc_kw["pct_start"],
        cycle_momentum=False,
        anneal_strategy="cos",
        div_factor=oc_kw["div_factor"],
        final_div_factor=oc_kw["final_div_factor"],
    )
    return scheduler


def build_warmup_cosine_scheduler(optimizer, cfg, accelerator):
    # Linear warm-up, then cosine decay to 0.1 * lr.
    warm_up = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        1 / (cfg.warmup_steps * accelerator.num_processes),
        1,
        total_iters=cfg.warmup_steps * accelerator.num_processes,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_train_steps * accelerator.num_processes, eta_min=cfg.lr * 0.1
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warm_up, scheduler], milestones=[cfg.warmup_steps * accelerator.num_processes]
    )
    return scheduler


def build_scheduler(entry, optimizer, cfg, accelerator, train_dataloader, max_num_epochs, per_group_max_lr=False):
    if entry["scheduler"] == "onecycle":
        return build_onecycle_scheduler(
            optimizer, cfg, train_dataloader, max_num_epochs, per_group_max_lr=per_group_max_lr
        )
    if entry["scheduler"] == "warmup_cosine":
        if per_group_max_lr:
            raise ValueError("per_group_max_lr is not supported with warmup_cosine scheduler")
        return build_warmup_cosine_scheduler(optimizer, cfg, accelerator)
    raise ValueError(f"unknown scheduler kind {entry['scheduler']!r}")


def seed_processes(cfg, accelerator):
    if cfg.seed is not None:
        set_seed(cfg.seed + accelerator.local_process_index)


def init_trackers(cfg, accelerator):
    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name="omni-gs",
            init_kwargs={
                "wandb": {"name": cfg.exp_name},
            },
        )


def build_model(cfg, accelerator):
    from builder import builder as model_builder

    return model_builder.build(cfg.model).to(accelerator.device)


def describe_entry(entry):
    if entry.get("stage4"):
        s4 = entry["stage4"]
        return f"runs stage 4 (the {s4['recipe_row']} recipe on the {s4['loader_row']} loader)"
    return f"trains on {entry['loader']['dataset_class']} from {entry['loader']['module']}"


def save_checkpoint(accelerator, work_dir, global_iter, logger):
    save_file_name = osp.join(osp.abspath(work_dir), f"checkpoint-{global_iter}")
    accelerator.save_state(save_file_name)
    mmengine.utils.symlink(save_file_name, osp.join(work_dir, "latest"))
    if logger is not None:
        logger.info("[TRAIN] Save latest state dict to {}.".format(save_file_name))


_VAL_DEPTH_METRIC_SUFFIXES = (
    "depth_absrel",
    "depth_delta1",
    "depth_delta2",
    "depth_delta3",
    "depth_rmse",
    "depth_silog",
)


def _is_val_depth_metric_key(key):
    return str(key).split("/")[-1] in _VAL_DEPTH_METRIC_SUFFIXES


def _infer_batch_size(batch):
    """Infer sample count B from a collated batch (nested dict/list/tuple or tensor)."""
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.ndim >= 1 else 1
    if isinstance(batch, dict):
        for container_key in ("outputs", "inputs_pix", "inputs"):
            sub = batch.get(container_key)
            if isinstance(sub, dict):
                for tensor_key in ("rgb", "c2w", "depth_gt", "depth"):
                    val = sub.get(tensor_key)
                    if isinstance(val, torch.Tensor) and val.ndim >= 1:
                        return int(val.shape[0])
        for val in batch.values():
            bs = _infer_batch_size(val)
            if bs is not None:
                return bs
        return None
    if isinstance(batch, (list, tuple)) and len(batch) > 0:
        if all(isinstance(x, str) for x in batch):
            return len(batch)
        for item in batch:
            bs = _infer_batch_size(item)
            if bs is not None:
                return bs
    return None


def _slice_batch(batch, n, orig_bs):
    """Recursively slice the first `n` real samples along dim 0 when trimming DDP tail padding."""
    if isinstance(batch, torch.Tensor):
        return batch[:n] if (batch.ndim >= 1 and batch.shape[0] == orig_bs) else batch
    if isinstance(batch, dict):
        return {k: _slice_batch(v, n, orig_bs) for k, v in batch.items()}
    if isinstance(batch, list):
        return batch[:n] if len(batch) == orig_bs else [_slice_batch(v, n, orig_bs) for v in batch]
    if isinstance(batch, tuple):
        return batch[:n] if len(batch) == orig_bs else tuple(_slice_batch(v, n, orig_bs) for v in batch)
    return batch


def _val_batch_real_size(val_dataloader, bs_i, accelerator):
    """Count non-padded samples in the current val batch on this rank."""
    if accelerator.num_processes <= 1 or not getattr(val_dataloader, "end_of_dataloader", False):
        return bs_i
    batch_sampler = getattr(val_dataloader, "batch_sampler", None)
    if not getattr(batch_sampler, "even_batches", False):
        return bs_i
    rem = getattr(val_dataloader, "remainder", -1)
    if rem < 0 and hasattr(val_dataloader, "gradient_state"):
        rem = getattr(val_dataloader.gradient_state, "remainder", -1)
    if rem <= 0:
        return bs_i
    start = accelerator.process_index * bs_i
    return max(0, min(bs_i, rem - start))


def _count_valid_depth_views(batch):
    """Count target views with >= 1 valid GT depth pixel in `batch['outputs']['mask_gt']`, or None."""
    if not isinstance(batch, dict):
        return None
    outputs = batch.get("outputs")
    if not isinstance(outputs, dict):
        return None
    mask_gt = outputs.get("mask_gt")
    if not isinstance(mask_gt, torch.Tensor) or mask_gt.ndim < 2:
        return None
    return int(mask_gt.detach().bool().flatten(-2).any(dim=-1).sum().item())


def _reduce_val_metrics(val_sums, val_counts, accelerator):
    """Reduce per-rank sample-weighted validation (sum, count) across all ranks cleanly."""
    local_keys = sorted(val_sums.keys())
    if accelerator.num_processes > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered_keys = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(gathered_keys, local_keys)
        all_keys = sorted({k for ks in gathered_keys for k in ks})
    else:
        all_keys = local_keys

    if not all_keys:
        return {}

    packed = torch.tensor(
        [
            [float(val_sums.get(k, 0.0)) for k in all_keys],
            [float(val_counts.get(k, 0.0)) for k in all_keys],
        ],
        dtype=torch.float64,
        device=accelerator.device,
    )
    if accelerator.num_processes > 1 and hasattr(accelerator, "reduce"):
        packed = accelerator.reduce(packed, reduction="sum")

    reduced = {}
    for idx, k in enumerate(all_keys):
        cnt = float(packed[1, idx].item())
        if cnt > 0.0:
            reduced[k] = float(packed[0, idx].item()) / cnt
    return reduced


def run_validation(my_model, val_dataloader, validation_mode, val_root, global_iter, accelerator):
    """Run sharded validation on all ranks and return exact global sample-weighted metric means."""
    val_sums = {}
    val_counts = {}
    my_model.eval()
    try:
        with torch.no_grad():
            for i_iter_val, batch_val in enumerate(val_dataloader):
                if batch_val is None:
                    break
                bs_i = _infer_batch_size(batch_val) or 1
                n_real = _val_batch_real_size(val_dataloader, bs_i, accelerator)
                if n_real <= 0:
                    continue
                if n_real < bs_i:
                    batch_val = _slice_batch(batch_val, n_real, bs_i)
                batch_tag = (
                    f"batch-{i_iter_val}"
                    if accelerator.process_index == 0
                    else f"rank-{accelerator.process_index}-batch-{i_iter_val}"
                )
                val_batch_save_dir = osp.join(val_root, f"step-{global_iter}/{batch_tag}")
                if validation_mode == "module":
                    log_val = my_model.module.validation_step(batch_val, val_batch_save_dir)
                else:
                    log_val = my_model.validation_step(batch_val, val_batch_save_dir)
                if not log_val:
                    continue
                valid_depth_views = _count_valid_depth_views(batch_val)
                for k, v in log_val.items():
                    fv = float(v.detach().item() if isinstance(v, torch.Tensor) else v)
                    if valid_depth_views is not None and _is_val_depth_metric_key(k):
                        w = float(valid_depth_views)
                    else:
                        w = float(n_real)
                    if w <= 0.0:
                        continue
                    val_sums[k] = val_sums.get(k, 0.0) + fv * w
                    val_counts[k] = val_counts.get(k, 0.0) + w
    finally:
        my_model.train()
    return _reduce_val_metrics(val_sums, val_counts, accelerator)


def check_row_switches(entry_name, entry, switch_values):
    if switch_values["loc360_interleave"] and entry["loader"]["dataset_class"] != "Dataset360Loc":
        raise SystemExit(
            f"--entry {entry_name}: loc360_interleave needs the 360Loc loader (Dataset360Loc), "
            f"not {entry['loader']['dataset_class']}"
        )
    if switch_values.get("train_shuffle", False) and entry["loader"]["iterable"]:
        raise SystemExit(
            f"--entry {entry_name}: train_shuffle is only for map-style datasets, "
            f"not iterable {entry['loader']['dataset_class']}"
        )
    if switch_values.get("pixel_branch_low_lr", False) and entry["scheduler"] == "warmup_cosine":
        raise SystemExit(
            f"--entry {entry_name}: pixel_branch_low_lr is not supported with scheduler 'warmup_cosine' "
            "(scalar eta_min conflicts with per-group lower LR; use an onecycle row)"
        )


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def report_profile(step_ms, accelerator, work_dir):
    """Wall time of the timed train steps (forward, backward, clip, optimizer and scheduler step)."""
    summary = dict(steps=len(step_ms), mean_ms=statistics.fmean(step_ms), median_ms=statistics.median(step_ms))
    if len(step_ms) > 1:
        summary.update(
            mean_ms_after_first=statistics.fmean(step_ms[1:]), median_ms_after_first=statistics.median(step_ms[1:])
        )
    rank = accelerator.process_index
    print(
        f"[profile] rank {rank}/{accelerator.num_processes}: "
        + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items())
    )
    with open(osp.join(work_dir, f"profile_steps_rank{rank}.json"), "w") as f:
        json.dump(dict(summary, step_ms=step_ms), f, indent=2)


def main(args, entry, loader_module):
    # load config
    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir
    if args.resume_from:
        cfg.resume_from = args.resume_from
    elif args.no_resume:
        cfg.resume_from = False
    if cfg.resume_from:
        cfg.resume_from = osp.abspath(cfg.resume_from)  # before the move into <work dir>/cwd
    # Switches go into cfg.model before the model is built; all at default = the released behaviour.
    switch_values = switch_registry.apply(cfg, args.switch)
    check_row_switches(args.entry, entry, switch_values)
    transfer = TRANSFERS[args.transfer]
    if cfg.resume_from:
        refuse_source_inside(cfg.resume_from, args.work_dir)

    MMLogger.get_instance("mmengine", log_level="WARNING")
    kwargs_handlers = [InitProcessGroupKwargs(timeout=timedelta(seconds=1800))]
    if switch_values["ddp_forward"]:
        # Forward through the DDP wrapper; parameters that do not reach the loss must not stall the all-reduce.
        kwargs_handlers.append(DistributedDataParallelKwargs(find_unused_parameters=True))
    accelerator_project_config = ProjectConfiguration(
        project_dir=cfg.work_dir, logging_dir=osp.join(cfg.work_dir, "logs")
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
        log_with=cfg.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=kwargs_handlers,
    )
    if accelerator.num_processes != entry["num_processes"]:
        raise SystemExit(
            f"--entry {args.entry} {describe_entry(entry)} with {entry['num_processes']} process(es); "
            f"this launch has {accelerator.num_processes}. "
            f"Use configs/accelerate/accel_{entry['num_processes']}proc.yaml."
        )

    enter_scratch_cwd(args.work_dir)
    if accelerator.is_main_process:
        with open(osp.join(args.work_dir, "switches.json"), "w") as f:
            json.dump(switch_values, f, indent=2, sort_keys=True)

    dataset_config = cfg.dataset_params
    max_num_epochs = cfg.max_epochs
    interleave = switch_values["loc360_interleave"]
    train_shuffle = switch_values.get("train_shuffle", False)
    load_gt_depth_train = getattr(cfg, "load_gt_depth_train", None)
    per_group_max_lr = switch_values.get("pixel_branch_low_lr", False)
    is_plus = bool(entry.get("plus_mode", False))
    loaders_first = entry["setup_order"] == "loaders_before_model"
    if loaders_first:
        # 256 rows, stage 4, and CylinderSplat+ rows: seed, loaders, trackers
        seed_processes(cfg, accelerator)
        train_dataloader, val_dataloader = build_loaders(
            entry,
            loader_module,
            dataset_config,
            interleave=interleave,
            train_shuffle=train_shuffle,
            load_gt_depth_train=load_gt_depth_train,
        )
        init_trackers(cfg, accelerator)
    else:
        # 160 / 512 rows: trackers, seed; the loaders are built after the scheduler
        init_trackers(cfg, accelerator)
        seed_processes(cfg, accelerator)
        train_dataloader = val_dataloader = None

    # configure logger
    if accelerator.is_main_process:
        cfg.dump(osp.join(args.work_dir, osp.basename(args.py_config)))

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = osp.join(args.work_dir, f"{timestamp}.log")
    logger = create_logger(log_file=log_file, is_main_process=accelerator.is_main_process)
    if logger is not None:
        logger.info(f"Config:\n{cfg.pretty_text}")
        logger.info(f"Entry: {args.entry} ({describe_entry(entry)}); switches: {switch_values}")

    # build model
    if (
        cfg.resume_from
        and not name_allowed("backbone.encoder.conv00.conv.weight", transfer["allowed_missing"])
        and isinstance(cfg.model, dict)
        and "pansplat_ckpt" in cfg.model
    ):
        cfg.model["pansplat_ckpt"] = None
    my_model = build_model(cfg, accelerator)
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    if logger is not None:
        logger.info(f"Number of params: {n_parameters}")

    optimizers = my_model.configure_optimizers(cfg.lr)
    optimizer = optimizers[0]
    scheduler = build_scheduler(
        entry,
        optimizer,
        cfg,
        accelerator,
        train_dataloader,
        max_num_epochs,
        per_group_max_lr=per_group_max_lr,
    )

    if not loaders_first:
        train_dataloader, val_dataloader = build_loaders(
            entry,
            loader_module,
            dataset_config,
            interleave=interleave,
            train_shuffle=train_shuffle,
            load_gt_depth_train=load_gt_depth_train,
        )

    path = cfg.resume_from
    if path:
        accelerator.print(f"Resuming from checkpoint {path} (weights only, transfer '{args.transfer}')")
        report = load_weights_only(my_model, path, transfer["allowed_missing"], transfer["allowed_extra"])
        accelerator.print(
            f"Model weights loaded successfully before prepare(): {len(report['matched'])} tensors, "
            f"{len(report['extra'])} allowed extra, {len(report['missing'])} allowed missing, "
            f"{len(report['aliased'])} tied."
        )

    my_model, optimizer, train_dataloader, val_dataloader, scheduler = accelerator.prepare(
        my_model, optimizer, train_dataloader, val_dataloader, scheduler
    )

    epoch = 0
    global_iter = 0
    last_saved_iter = None
    grad_norm = 0.0

    print("work dir: ", args.work_dir)

    # training
    print_freq = cfg.print_freq
    forward_mode = "ddp" if switch_values["ddp_forward"] else entry["train_forward"]
    validation_mode = entry["validation"]
    val_root = osp.join(args.work_dir, "validation")
    profile_ms = []
    stop = False
    max_steps = args.max_steps

    while epoch < max_num_epochs and not stop:
        my_model.train()
        if is_plus and hasattr(getattr(train_dataloader, "sampler", None), "set_epoch"):
            train_dataloader.sampler.set_epoch(epoch)
        data_time_s = time.time()
        time_s = time.time()
        for i_iter, batch in enumerate(train_dataloader):
            # forward + backward + optimize
            data_time_e = time.time()
            timing = len(profile_ms) < args.profile_steps
            if timing:
                _sync(accelerator.device)
                step_t0 = time.perf_counter()
            with accelerator.accumulate(my_model):
                optimizer.zero_grad()
                if forward_mode == "module":
                    # Bypasses the DDP wrapper: gradients are not synchronised across ranks.
                    loss, log, _, _, _, _, _, _, _ = my_model.module.forward(
                        batch, "train", iter=global_iter, iter_end=cfg.max_train_steps
                    )
                elif forward_mode == "plain":
                    loss, log, _, _, _, _, _, _, _ = my_model.forward(
                        batch, "train", iter=global_iter, iter_end=cfg.max_train_steps
                    )
                else:
                    # ddp_forward: through the wrapper, so DDP all-reduces the gradients.
                    loss, log, _, _, _, _, _, _, _ = my_model(
                        batch, "train", iter=global_iter, iter_end=cfg.max_train_steps
                    )

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(my_model.parameters(), cfg.grad_max_norm)
                optimizer.step()
                scheduler.step()
            if is_plus and accelerator.sync_gradients:
                global_iter += 1
            if timing:
                _sync(accelerator.device)
                profile_ms.append((time.perf_counter() - step_t0) * 1000.0)
                if len(profile_ms) == args.profile_steps:
                    report_profile(profile_ms, accelerator, args.work_dir)

            # Checks if the accelerator has performed an optimization step behind the scenes
            accelerator.wait_for_everyone()
            if is_plus:
                if accelerator.sync_gradients:
                    if accelerator.is_main_process and global_iter > 0 and global_iter % cfg.save_freq == 0:
                        save_checkpoint(accelerator, args.work_dir, global_iter, logger)
                        last_saved_iter = global_iter

                    if validation_mode is not None and global_iter > 0 and global_iter % cfg.val_freq == 0:
                        val_metrics = run_validation(
                            my_model,
                            val_dataloader,
                            validation_mode,
                            val_root,
                            global_iter,
                            accelerator,
                        )
                        if accelerator.is_main_process and val_metrics:
                            log.update(val_metrics)
                            if logger is not None:
                                val_str = ", ".join(f"{k}: {v:.4f}" for k, v in sorted(val_metrics.items()))
                                logger.info("[VAL] Step %d: %s" % (global_iter, val_str))
            else:
                if accelerator.sync_gradients and accelerator.is_main_process:
                    if global_iter > 0 and global_iter % cfg.save_freq == 0:
                        save_checkpoint(accelerator, args.work_dir, global_iter, logger)
                        last_saved_iter = global_iter

                    if validation_mode is not None and global_iter > 0 and global_iter % cfg.val_freq == 0:
                        my_model.eval()
                        with torch.no_grad():
                            for i_iter_val, batch_val in enumerate(val_dataloader):
                                val_batch_save_dir = osp.join(
                                    val_root, "step-{}/batch-{}".format(global_iter, i_iter_val)
                                )
                                if validation_mode == "module":
                                    log_val = my_model.module.validation_step(batch_val, val_batch_save_dir)
                                else:
                                    log_val = my_model.validation_step(batch_val, val_batch_save_dir)
                                log.update(log_val)
                        my_model.train()

            if forward_mode == "ddp":
                # The next DDP forward is a collective; hold every rank here until rank 0 is back from
                # its save / validation, or the others wait inside NCCL and time out after 1800 s.
                accelerator.wait_for_everyone()

            time_e = time.time()

            # print loss log regularly
            has_grouped_lr = per_group_max_lr and len(optimizer.param_groups) >= 2
            if has_grouped_lr:
                if len(optimizer.param_groups) == 2 and not any(g.get("name") for g in optimizer.param_groups):
                    grouped_lrs = [
                        ("lr_vol", optimizer.param_groups[0]["lr"]),
                        ("lr_pix", optimizer.param_groups[1]["lr"]),
                    ]
                else:
                    grouped_lrs = [
                        (_format_lr_group_name(g, idx), g["lr"])
                        for idx, g in enumerate(optimizer.param_groups)
                    ]
            should_log = (not is_plus) or accelerator.sync_gradients
            if should_log and global_iter % print_freq == 0 and accelerator.is_main_process:
                lr = optimizer.param_groups[0]["lr"]
                losses_str = ""
                for loss_k, loss_v in log.items():
                    losses_str += "%s: %.3f, " % (loss_k, loss_v)
                if has_grouped_lr:
                    lr_str = ", ".join("%s: %.7f" % (k, v) for k, v in grouped_lrs)
                else:
                    lr_str = "lr: %.7f" % lr
                if logger is not None:
                    logger.info(
                        "[TRAIN] Epoch %d Iter %5d/%d: Loss: %.3f, %s grad_norm: %.1f, %s, time: %.3f (%.3f)"
                        % (
                            epoch,
                            i_iter,
                            len(train_dataloader),
                            loss.item(),
                            losses_str,
                            grad_norm,
                            lr_str,
                            time_e - time_s,
                            data_time_e - data_time_s,
                        )
                    )

            if has_grouped_lr:
                for k, v in grouped_lrs:
                    log[f"train/{k}"] = v

            if not is_plus:
                global_iter += 1

            # dump loss log to tensorboard
            if should_log:
                accelerator.log(log, step=global_iter)

            data_time_s = time.time()
            time_s = time.time()

            if max_steps and global_iter >= max_steps:
                stop = True
                break

        epoch += 1

    if args.save_final and accelerator.is_main_process and last_saved_iter != global_iter:
        # Save final weights as checkpoint-<global_iter> if periodic saving has not already written it.
        # The other ranks wait below.
        save_checkpoint(accelerator, args.work_dir, global_iter, logger)

    accelerator.wait_for_everyone()
    accelerator.end_training()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CylinderSplat training; one --entry per row of configs/entries.py")
    parser.add_argument(
        "--entry",
        required=True,
        choices=sorted(ALL_ENTRIES),
        help="row of configs/entries.py (loader, scheduler, forward call, process count)",
    )
    parser.add_argument("--py-config", required=True)
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="run name; the work dir defaults to <runs root>/<run-id> (runs root: "
        "$CYLINDERSPLAT_RUNS_ROOT, else workdirs/ in the repository)",
    )
    parser.add_argument("--work-dir", type=str, default=None, help="every output of the run")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-from",
        type=str,
        default="",
        help="checkpoint dir or model.safetensors (read-only); overrides cfg.resume_from",
    )
    resume.add_argument(
        "--no-resume", action="store_true", help="ignore cfg.resume_from and start from the initialised weights"
    )
    parser.add_argument(
        "--transfer",
        default="exact",
        choices=sorted(TRANSFERS),
        help="names the resume checkpoint may miss or add (configs/entries.py TRANSFERS)",
    )
    parser.add_argument(
        "--switch",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="opt-in switch (tools/switches.py), repeatable; overrides the config",
    )
    parser.add_argument(
        "--profile-steps", type=int, default=0, help="time the first N train steps with torch.cuda.synchronize; 0 = off"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="stop after N train steps (short check or timing runs); 0 = full schedule",
    )
    parser.add_argument(
        "--save-final", action="store_true", help="after the last step, save the final weights as checkpoint-<steps>"
    )
    args = parser.parse_args(argv)
    if not args.work_dir:
        if not args.run_id:
            parser.error("give --run-id or --work-dir")
        try:
            args.work_dir = default_run_dir(args.run_id)
        except ValueError as e:
            parser.error(str(e))
    # Absolute before the process moves into <work dir>/cwd.
    args.work_dir = osp.abspath(args.work_dir)
    args.py_config = osp.abspath(args.py_config)
    if args.resume_from:
        args.resume_from = osp.abspath(args.resume_from)
    return args


if __name__ == "__main__":
    # Training settings
    args = parse_args()
    entry = ALL_ENTRIES[args.entry]

    # Process-wide OpenCV options, inherited by the loader workers.
    import cv2

    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    loader_module = importlib.import_module(entry["loader"]["module"])

    SEED = 42
    torch.manual_seed(SEED)

    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    main(args, entry, loader_module)
