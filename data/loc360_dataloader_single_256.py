"""360Loc single-view panorama loader at 256x512 (context=[idx], target=[idx-2, idx, idx+2]).

Subclasses ``Dataset360Loc`` from ``data.loc360_dataloader_double_all_512`` while keeping the
class name ``Dataset360Loc`` (with alias ``Dataset360LocSingle256``) so all train.py and test checks
on ``dataset_class == "Dataset360Loc"`` (``loc360_interleave``, ``skip_unused_depths``, ``skip_rays``,
``num_workers=1``) apply uniformly.
"""

from torch.utils.data import DataLoader

from data.loc360_dataloader_double_all_512 import (
    Dataset360Loc as _BaseDataset360Loc,
    get_generator,
    one_sample,
    pano_height,
    pano_width,
    worker_init_fn,
)

_EVAL_STAGES = {"val": (3456, True), "test": (2345, False)}


class Dataset360Loc(_BaseDataset360Loc):
    """Dataset360Loc configured for single-view (V=1) context=[idx], target=[idx-2, idx, idx+2]."""

    def _reference_extrinsics(self, context_extrinsics, target_extrinsics):
        # Anchor relative poses strictly to context camera `idx` (never target `idx - 2`).
        return context_extrinsics[:1]

    def _sample_indices(self, scene, extrinsics_orig, i):
        return one_sample(
            scene,
            extrinsics_orig,
            stage=self.stage,
            i=i,
            times_per_scene=self.times_per_scene,
        )


Dataset360LocSingle256 = Dataset360Loc


def load_360Loc_single_256(batch_size, stage="train"):
    """DataLoader factory for single-view 360Loc at 256x512."""
    loc360 = Dataset360Loc(stage=stage)
    if stage == "train":
        seed, persistent_workers = 1234, True
    elif stage == "val":
        seed, persistent_workers = 3456, True
    elif stage == "test":
        seed, persistent_workers = 2345, False
    else:
        seed, persistent_workers = 6789, True
    return DataLoader(
        loc360,
        batch_size=batch_size,
        num_workers=1,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )


def load_360Loc_single_256_da(batch_size, stage="val"):
    """Single-view 360Loc 256x512 evaluation loader with Depth Anywhere PCC reference."""
    if stage == "train":
        raise ValueError("load_360Loc_single_256_da is an evaluation loader")
    seed, persistent_workers = _EVAL_STAGES.get(stage, (6789, True))
    return DataLoader(
        Dataset360Loc(stage=stage, pcc_reference="depth_anywhere"),
        batch_size=batch_size,
        num_workers=1,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )


__all__ = [
    "Dataset360Loc",
    "Dataset360LocSingle256",
    "load_360Loc_single_256",
    "load_360Loc_single_256_da",
    "get_generator",
    "worker_init_fn",
    "pano_height",
    "pano_width",
]
