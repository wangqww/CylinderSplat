"""360Loc single-view panorama loader at native 512x1024 (H=512, W=1024).

Subclasses ``Dataset360Loc`` from ``data.loc360_dataloader_single_256`` (which already provides
single-view ``one_sample`` context=[idx], target=[idx-2, idx, idx+2] with boundary clamping) while
keeping the class name ``Dataset360Loc`` (with alias ``Dataset360LocSingle512``) so all train.py and
test checks on ``dataset_class == "Dataset360Loc"`` (``loc360_interleave``, ``skip_unused_depths``,
``skip_rays``, ``num_workers=1``) apply uniformly with zero duplication.
"""

from torch.utils.data import DataLoader

from data.loc360_dataloader_single_256 import (
    Dataset360Loc as _BaseDataset360LocSingle,
    get_generator,
    worker_init_fn,
)

pano_width = 1024
pano_height = 512

_EVAL_STAGES = {"val": (3456, True), "test": (2345, False)}


class Dataset360Loc(_BaseDataset360LocSingle):
    """Dataset360Loc configured for single-view (V=1) native 512x1024 (H=512, W=1024) panoramas."""

    def __init__(
        self,
        stage,
        interleave=False,
        pcc_reference="depth_metric",
        skip_unused_depths: bool = False,
        height: int = pano_height,
        width: int = pano_width,
        skip_rays: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            stage=stage,
            interleave=interleave,
            pcc_reference=pcc_reference,
            skip_unused_depths=skip_unused_depths,
            height=height,
            width=width,
            skip_rays=skip_rays,
            **kwargs,
        )


Dataset360LocSingle512 = Dataset360Loc


def load_360Loc_single_512(batch_size, stage="train"):
    """DataLoader factory for single-view 360Loc at native 512x1024."""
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


def load_360Loc_single_512_da(batch_size, stage="val"):
    """Single-view 360Loc 512x1024 evaluation loader with Depth Anywhere PCC reference."""
    if stage == "train":
        raise ValueError("load_360Loc_single_512_da is an evaluation loader")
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
    "Dataset360LocSingle512",
    "load_360Loc_single_512",
    "load_360Loc_single_512_da",
    "get_generator",
    "worker_init_fn",
    "pano_height",
    "pano_width",
]
