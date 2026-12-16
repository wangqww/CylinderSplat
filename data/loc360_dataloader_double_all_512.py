"""360Loc two-view panorama loader at 256x512 (despite the file name) for the 360Loc train and eval rows."""

from pathlib import Path
from typing import Literal

import torch
import torchvision.transforms as tf
from einops import repeat
from jaxtyping import Float
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset, DataLoader
import numpy as np

import random
from torch import Generator

import torch.nn.functional as F
import json
from functools import cached_property
from model.utils.ops import get_panorama_ray_directions, get_rays
from .paths import LOC360_ROOT

pano_width = 512
pano_height = 256

w2w = torch.tensor(
    [  #  X -> X, Z -> Y, Y -> -Z
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ]
).float()


def one_sample(scene, extrinsics, stage="train", i=0, times_per_scene=100):
    num_views, _, _ = extrinsics.shape
    context_gap = 4
    half_gap = context_gap // 2
    if num_views < context_gap + 1:
        raise ValueError(f"one_sample requires at least {context_gap + 1} views, got {num_views}")

    lo_valid = half_gap
    hi_valid = num_views - half_gap - 1  # inclusive: [2, num_views - 3]

    if stage != "train":
        num_samples = max(int(times_per_scene), 1)
        if num_samples == 1:
            index_context = lo_valid
        else:
            frac = min(max(int(i), 0), num_samples - 1) / float(num_samples - 1)
            index_context = lo_valid + int(round((hi_valid - lo_valid) * frac))
        index_context = max(lo_valid, min(hi_valid, index_context))
    else:
        # Keep [4, n - 5] margins on long sequences (n >= 10); use full valid [2, n - 3] on short n = 5..9.
        if num_views >= 10:
            lo_tr, hi_tr = context_gap, num_views - context_gap - 1
        else:
            lo_tr, hi_tr = lo_valid, hi_valid
        index_context = int(torch.randint(lo_tr, hi_tr + 1, (1,)).item())

    return (
        torch.tensor([index_context]),
        torch.tensor((index_context - half_gap, index_context, index_context + half_gap)),
    )


def two_sample(scene, extrinsics, times_per_scene, stage="train", i=0):
    num_views, _, _ = extrinsics.shape
    # Compute the context view spacing based on the current global step.
    if stage == "val":
        # When testing, always use the full gap.
        min_gap = max_gap = 3
    else:
        min_gap = max_gap = 3
    max_gap = min(num_views - 1, min_gap)

    # Pick the gap between the context views.
    # NOTE: we keep the bug untouched to follow initial pixelsplat cfgs

    context_gap = torch.randint(
        min_gap,
        max_gap + 1,
        size=tuple(),
        device="cpu",
    ).item()

    # Pick the left and right context indices.

    if stage == "val":
        index_context_left = (num_views - context_gap - 1) * i / max((times_per_scene - 1), 1)
        index_context_left = int(index_context_left)
    else:
        index_context_left = torch.randint(
            num_views - context_gap,
            size=tuple(),
            device="cpu",
        ).item()
    index_context_right = index_context_left + context_gap

    index_target = torch.arange(
        index_context_left,
        index_context_right + 1,
        device="cpu",
    )

    return (
        torch.tensor((index_context_left, index_context_right)),
        index_target,
    )


def _resolve_image_path(path) -> Path:
    """Return ``path`` when present, else a lossless ``.png`` sibling for ``.jpg`` paths.

    Accepts both ``Path`` and ``str``. When neither file exists, returns ``Path(path)`` so callers
    still observe ``FileNotFoundError`` for the original path.
    """
    p = Path(path)
    if p.exists():
        return p
    if p.suffix.lower() == ".jpg":
        png = p.with_suffix(".png")
        if png.exists():
            return png
    return p


class Dataset360Loc(IterableDataset):
    def __init__(
        self,
        stage,
        interleave=False,
        pcc_reference="depth_metric",
        skip_unused_depths: bool = False,
        height: int = pano_height,
        width: int = pano_width,
        skip_rays: bool = False,
    ) -> None:
        """stage: 'train' (concourse, hall, piatrium) or another stage ('val' = the held-out atrium).

        Options (the defaults reproduce the released loader):
            interleave (train only; switch loc360_interleave): yield one globally shuffled stream of
                (sequence, sample) pairs instead of the sequences one after another; each sequence still
                gives times_per_scene samples per epoch. Frames are decoded on first use and kept as
                uint8 (to_tensor's exact values), so a persistent worker decodes every frame once.
            pcc_reference (evaluation stages only): 'depth_metric' (the UniK3D prior, as released) or
                'depth_anywhere' (the Depth Anywhere pseudo-GT the paper's PCC uses) as outputs['depth'].
            skip_unused_depths (train only): load only context depth_metric/*_depth.npy (and context
                *_conf.npy when present on disk). Missing context *_conf.npy views emit full-resolution
                (1, H, W) zeros with inputs_pix['conf_m_valid'][i] = False so mixed batches always stack
                safely in DataLoader; unused target depth/conf outputs use (n_tgt, 1, 1, 1) zero
                placeholders. When combined with interleave=True, caches resized (1, H, W) context
                depth_m/conf_m tensors in self._depth_cache.
            height, width: output panorama resolution (defaults to pano_height=256, pano_width=512).
            skip_rays (train only): skip per-sample get_rays(...) construction and populate
                inputs_pix['rays_o'/'rays_d'] and outputs['rays_o'/'rays_d'] with (n, 1, 1, 3) float32
                zero placeholders (default_collate-safe; preserves exact dict keys).
        """
        super().__init__()
        if interleave and stage != "train":
            raise ValueError(f"interleave applies to the train split only, not stage {stage!r}")
        if pcc_reference not in ("depth_metric", "depth_anywhere"):
            raise ValueError(f"pcc_reference must be 'depth_metric' or 'depth_anywhere', got {pcc_reference!r}")
        if pcc_reference != "depth_metric" and stage == "train":
            raise ValueError("pcc_reference applies to evaluation stages only")
        if not isinstance(skip_unused_depths, bool):
            raise ValueError(f"skip_unused_depths must be a bool, got {skip_unused_depths!r}")
        if skip_unused_depths and stage != "train":
            raise ValueError(f"skip_unused_depths applies to the train split only, not stage {stage!r}")
        if not isinstance(skip_rays, bool):
            raise ValueError(f"skip_rays must be a bool, got {skip_rays!r}")
        if skip_rays and stage != "train":
            raise ValueError(f"skip_rays applies to the train split only, not stage {stage!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"height must be a positive int, got {height!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"width must be a positive int, got {width!r}")
        self.interleave = interleave
        self.pcc_reference = pcc_reference
        self.skip_unused_depths = skip_unused_depths
        self.skip_rays = skip_rays
        self.stage = stage
        self.to_tensor = tf.ToTensor()
        # NOTE: update near & far; remember to DISABLE `apply_bounds_shim` in encoder
        self.near = 0.45
        self.far = 50
        self.width = width
        self.height = height

        if stage == "train":
            locations = ["concourse", "hall", "piatrium"]
        else:
            locations = ["atrium"]
        root = LOC360_ROOT
        self.data = []
        for location in locations:
            seqs = [list((root / location / folder).glob("*360*/")) for folder in ("mapping", "query_360")]
            seqs = sum(seqs, [])
            self.data.extend(seqs)

        self.times_per_scene = 1000 if self.stage == "train" else 100
        self.load_images = True
        self.direction = get_panorama_ray_directions(self.height, self.width)

    @property
    def pano_height(self) -> int:
        return self.height

    @pano_height.setter
    def pano_height(self, value: int) -> None:
        self.height = value

    @property
    def pano_width(self) -> int:
        return self.width

    @pano_width.setter
    def pano_width(self, value: int) -> None:
        self.width = value

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def load_extrinsics(self, example_path):
        example = example_path / "camera_pose.json"
        with open(example) as f:
            example = json.load(f)
        frames, extrinsics_orig = list(example.keys()), list(example.values())
        extrinsics_orig = torch.tensor(extrinsics_orig)
        return frames, extrinsics_orig

    @cached_property
    def total_frames(self):
        extrinsics = [self.load_extrinsics(example)[1] for example in self.data]
        return sum(len(e) for e in extrinsics)

    def _sample_indices(self, scene, extrinsics_orig, i):
        return two_sample(
            scene,
            extrinsics_orig,
            self.times_per_scene,
            stage=self.stage,
            i=i,
        )

    def __iter__(self):
        if self.interleave:
            yield from self._iter_interleaved()
            return
        # Chunks must be shuffled here (not inside __init__) for validation to show
        # random chunks. Iterate a local copy so self.data is never mutated across epochs.
        data = list(self.data)
        if self.stage in ("train"):
            data = self.shuffle(data)

        # When testing, the data loaders alternate chunks.
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            data = [
                example
                for data_idx, example in enumerate(data)
                if data_idx % worker_info.num_workers == worker_info.id
            ]

        for example_path in data:
            frames, extrinsics_orig = self.load_extrinsics(example_path)
            scene = f"{example_path.parts[-3]}-{example_path.parts[-1]}"

            if self.stage == "train":
                images_path = [example_path / "image" / frame for frame in frames]
                images = self.convert_images(images_path)

            for i in range(self.times_per_scene):
                context_indices, target_indices = self._sample_indices(scene, extrinsics_orig, i)
                if context_indices is None:
                    break

                yield self._make_sample(
                    example_path,
                    frames,
                    extrinsics_orig,
                    context_indices,
                    target_indices,
                    images=images if self.stage == "train" else None,
                    images_path=images_path if self.stage == "train" else None,
                )

    def _iter_interleaved(self):
        """loc360_interleave: every (sequence, i) pair of the epoch in one random order.

        The released stream (above) shuffles only the sequence order and then yields all
        times_per_scene samples of one sequence before the next, so ~times_per_scene / (ranks x batch)
        consecutive optimizer steps (and the BatchNorm running statistics a checkpoint saves) come
        from a single sequence. Here the pairs of all sequences are permuted together (torch's RNG of
        the worker, like the sequence shuffle above); the per-sample code is the same.
        """
        data = list(self.data)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            data = [
                example for data_idx, example in enumerate(data) if data_idx % worker_info.num_workers == worker_info.id
            ]
        sequences = []
        for example_path in data:
            frames, extrinsics_orig = self.load_extrinsics(example_path)
            images_path = [example_path / "image" / frame for frame in frames]
            sequences.append((example_path, frames, extrinsics_orig, images_path))
        pairs = [(s, i) for s in range(len(sequences)) for i in range(self.times_per_scene)]
        for k in torch.randperm(len(pairs)).tolist():
            s, i = pairs[k]
            example_path, frames, extrinsics_orig, images_path = sequences[s]
            scene = f"{example_path.parts[-3]}-{example_path.parts[-1]}"
            context_indices, target_indices = self._sample_indices(scene, extrinsics_orig, i)
            yield self._make_sample(
                example_path,
                frames,
                extrinsics_orig,
                context_indices,
                target_indices,
                images=_FrameCache(self, images_path),
                images_path=images_path,
            )

    def _reference_extrinsics(self, context_extrinsics, target_extrinsics):
        """Anchor relative extrinsics to the first context camera (identical to target[0] for V=2, target-pose-independent for V=1)."""
        return context_extrinsics[:1]

    def _make_sample(
        self, example_path, frames, extrinsics_orig, context_indices, target_indices, images=None, images_path=None
    ):
        """One sample. Train: `images` indexes the sequence's frames (the stacked sequence, or the
        loc360_interleave frame cache) and `images_path` lists their files; other stages read files."""
        # Resize the world to make the baseline 1.
        context_extrinsics = extrinsics_orig[context_indices]
        target_extrinsics = extrinsics_orig[target_indices]
        ref_extrinsics = self._reference_extrinsics(context_extrinsics, target_extrinsics)
        target_extrinsics_relative = torch.inverse(ref_extrinsics) @ target_extrinsics
        context_extrinsics_relative = torch.inverse(ref_extrinsics) @ context_extrinsics

        # Load the images.
        if self.stage == "train":
            context_images = images[context_indices]
            target_images = images[target_indices]
        else:
            context_images_path = [example_path / "image" / frames[i] for i in context_indices]
            context_images = self.convert_images(context_images_path)
            target_images_path = [example_path / "image" / frames[i] for i in target_indices]
            target_images = self.convert_images(target_images_path)

        input_dict = {"rgb": context_images}

        n_ctx = len(context_indices)
        n_tgt = len(target_indices)
        # Load the depth.
        if self.skip_unused_depths:
            # Train-only fast path: load ONLY context metric depths (and context confs when present on disk).
            # Missing *_conf.npy views emit full-res (1, H, W) zeros with conf_m_valid[i] = False so mixed
            # batches never crash torch.stack in DataLoader.
            context_depths_m_path = [
                example_path / "depth_metric" / f"{Path(frames[int(i)]).stem}_depth.npy" for i in context_indices
            ]
            context_confs_m_path = [
                example_path / "depth_metric" / f"{Path(frames[int(i)]).stem}_conf.npy" for i in context_indices
            ]
            if self.interleave:
                context_m_depths = torch.stack([self.depth_m_tensor(p) for p in context_depths_m_path])
            else:
                context_m_depths = self.convert_depths(context_depths_m_path)
            conf_slices = []
            conf_valid_flags = []
            for p in context_confs_m_path:
                if p.is_file():
                    conf_t = self.depth_m_tensor(p) if self.interleave else self.convert_depths([p])[0]
                    conf_slices.append(conf_t)
                    conf_valid_flags.append(True)
                else:
                    conf_slices.append(torch.zeros((1, self.height, self.width), dtype=torch.float32))
                    conf_valid_flags.append(False)
            context_m_confs = torch.stack(conf_slices)
            conf_m_valid = torch.tensor(conf_valid_flags, dtype=torch.bool).view(n_ctx, 1, 1, 1)
            target_depths = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
            target_m_depths = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
            target_m_confs = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
        else:
            # relative depth path
            index = torch.cat((context_indices, target_indices))
            depths_path = [example_path / "depth_metric" / f"{Path(frames[int(i)]).stem}_depth.npy" for i in index]
            depths_m_path = list(depths_path)
            confs_m_path = [example_path / "depth_metric" / f"{Path(frames[int(i)]).stem}_conf.npy" for i in index]

            target_index = n_ctx

            if self.pcc_reference == "depth_anywhere":
                # PCC reference = Depth Anywhere pseudo-GT, read like the 160x320 loader
                # (data/loc360_dataloader_double_all.py: the png through convert_images, then clamp)
                depths_path = [
                    example_path / "depthanywhere" / f"{Path(frames[int(i)]).stem}_depth_anywhere.png" for i in index
                ]
                context_depths = self.convert_images(depths_path[:target_index], strict=True)
                target_depths = self.convert_images(depths_path[target_index:], strict=True)
            else:
                context_depths = self.convert_depths(depths_path[:target_index])
                target_depths = self.convert_depths(depths_path[target_index:])
            # metric depth path
            context_m_depths = self.convert_depths(depths_m_path[:target_index])
            target_m_depths = self.convert_depths(depths_m_path[target_index:])

            context_m_confs = self.convert_depths(confs_m_path[:target_index])
            target_m_confs = self.convert_depths(confs_m_path[target_index:])
            conf_m_valid = torch.ones((n_ctx, 1, 1, 1), dtype=torch.bool)

            context_depths = context_depths.clamp(min=0.0)
            target_depths = target_depths.clamp(min=0.0)

        # process rays
        output_fovxs = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        output_fovys = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        if self.skip_rays:
            input_rays_o = torch.zeros((n_ctx, 1, 1, 3), dtype=torch.float32)
            input_rays_d = torch.zeros((n_ctx, 1, 1, 3), dtype=torch.float32)
            output_rays_o = torch.zeros((n_tgt, 1, 1, 3), dtype=torch.float32)
            output_rays_d = torch.zeros((n_tgt, 1, 1, 3), dtype=torch.float32)
        else:
            input_directions = output_directions = self.direction.unsqueeze(0)

            input_rays_o, input_rays_d = get_rays(
                input_directions, context_extrinsics_relative, keepdim=True, normalize=False
            )
            output_rays_o, output_rays_d = get_rays(
                output_directions, target_extrinsics_relative, keepdim=True, normalize=False
            )
        fx, fy, cx, cy = 0.25, 0.5, 0.5, 0.5

        input_dict_pix = {
            "depth_m": context_m_depths,
            "conf_m": context_m_confs,
            "conf_m_valid": conf_m_valid,
            "ck": torch.zeros(1, 3, 3),
            "c2w": context_extrinsics_relative,
            "cx": torch.tensor([cx]),
            "cy": torch.tensor([cy]),
            "fx": torch.tensor([fx]),
            "fy": torch.tensor([fy]),
            "rays_o": input_rays_o,
            "rays_d": input_rays_d,
        }

        input_dict_vol = {"w2i": torch.inverse(context_extrinsics_relative)}

        output_dict = {
            "rgb": target_images,
            "depth": target_depths,
            "depth_m": target_m_depths,
            "conf_m": target_m_confs,
            "c2w": target_extrinsics_relative,
            "fovx": output_fovxs,
            "fovy": output_fovys,
            "rays_o": output_rays_o,
            "rays_d": output_rays_d,
        }

        return {
            "outputs": output_dict,
            "inputs": input_dict,
            "inputs_pix": input_dict_pix,
            "inputs_vol": input_dict_vol,
        }

    def convert_depths(
        self,
        depths,
    ):
        torch_depths = []
        for depth_path in depths:
            depth = np.load(depth_path, allow_pickle=False)
            depth = torch.tensor(depth, dtype=torch.float32)
            if depth.ndim == 2:
                depth = depth.unsqueeze(0)
            torch_depths.append(depth)
        stacked = torch.stack(torch_depths)
        if tuple(stacked.shape[-2:]) == (self.height, self.width):
            return stacked
        return F.interpolate(stacked, size=(self.height, self.width), mode="nearest")

    def depth_m_tensor(self, path) -> Tensor:
        """One metric depth frame resized like convert_depths, cached as float32 (1, H, W)."""
        cache = self.__dict__.setdefault("_depth_cache", {})
        key = str(path)
        if key not in cache:
            depth = np.load(path, allow_pickle=False)
            t = torch.tensor(depth, dtype=torch.float32)
            if t.ndim == 2:
                t = t.unsqueeze(0)
            if tuple(t.shape[-2:]) != (self.height, self.width):
                t = F.interpolate(t.unsqueeze(0), size=(self.height, self.width), mode="nearest").squeeze(0)
            cache[key] = t.contiguous()
        return cache[key]

    def convert_images(
        self,
        images,
        strict=False,
    ):
        # strict: raise on an unreadable file (the default prints and skips it, as released, which
        # shifts every later frame of a stacked sequence against its pose)
        torch_images = []
        target_size = (self.width, self.height)
        for image in images:
            try:
                resolved = _resolve_image_path(image)
                with Image.open(resolved) as pil_img:
                    img = pil_img if pil_img.size == target_size else pil_img.resize([self.width, self.height], Image.LANCZOS)
                    torch_images.append(self.to_tensor(img))
            except Exception as e:
                if strict:
                    raise
                print(f"Error: {e}")
        return torch.stack(torch_images)

    def frame_uint8(self, path):
        """loc360_interleave: one frame resized like convert_images, cached as uint8 CHW.

        to_tensor turns a uint8 PIL image into uint8 / 255 in float32, so `.float().div(255)` of the
        cached tensor is bit-identical to convert_images([path])[0].
        """
        cache = self.__dict__.setdefault("_frame_cache", {})
        key = str(path)
        if key not in cache:
            resolved = _resolve_image_path(path)
            target_size = (self.width, self.height)
            with Image.open(resolved) as image:
                if image.size != target_size:
                    image = image.resize([self.width, self.height], Image.LANCZOS)
                if image.mode != "RGB":
                    raise ValueError(f"{resolved}: expected an RGB image, got mode {image.mode}")
                cache[key] = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).contiguous()
        return cache[key]

    def convert_poses(
        self,
        context_extrinsics,
        target_extrinsics,
    ):  # extrinsics

        c2w = torch.inverse(context_extrinsics) @ target_extrinsics
        c2w = w2w @ c2w
        return c2w

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __len__(self) -> int:
        return len(self.data) * self.times_per_scene


class _FrameCache:
    """images[index] for one sequence, served from Dataset360Loc.frame_uint8 (loc360_interleave)."""

    def __init__(self, dataset, images_path):
        self.dataset = dataset
        self.images_path = images_path

    def __getitem__(self, indices):
        return torch.stack([self.dataset.frame_uint8(self.images_path[int(i)]).float().div(255) for i in indices])


def get_generator(seed):
    generator = Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def load_360Loc_data(batch_size, stage="train"):
    """

    Args:
        batch_size: B
        area: same | cross
    """

    Loc360 = Dataset360Loc(stage=stage)

    if stage == "train":
        seed = 1234
        persistent_workers = True
    elif stage == "val":
        seed = 3456
        persistent_workers = True
    elif stage == "test":
        seed = 2345
        persistent_workers = False
    else:
        seed = 6789
        persistent_workers = True

    dataloader = DataLoader(
        Loc360,
        batch_size=batch_size,
        num_workers=1,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )

    return dataloader
