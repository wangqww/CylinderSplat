"""Matterport3D two-view panorama loader at 256x512 (the mp3d_double_256 rows)."""

import math
import os

import torch
from torch import Generator
import torchvision.transforms as tf
from einops import repeat
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
from einops import rearrange
import torch.nn.functional as F
import random

from torch.utils.data import DataLoader
from model.utils.ops import get_panorama_ray_directions, get_rays
from .paths import PANO_GRF_ROOT
from .util import Equirec2Cube

test_datasets = [
    {"name": "m3d", "dis": 0.1},
    {"name": "m3d", "dis": 0.25},
    {"name": "m3d", "dis": 0.5},
    {"name": "m3d", "dis": 0.75},
    {"name": "m3d", "dis": 1.0},
    {"name": "residential", "dis": 0.15},
    {"name": "replica", "dis": 0.5},
]
roots = [PANO_GRF_ROOT]
pano_width = 512
pano_height = 256


class DatasetMP3D(Dataset):
    def __init__(
        self,
        stage="train",
        novel_only=False,
        extrap_prob=0.0,
        skip_mono_cube=False,
        ctx_target_prob=0.0,
        load_gt_depth=True,
        fix_opengl_pose=False,
    ):
        super().__init__()
        if (
            isinstance(extrap_prob, bool)
            or not isinstance(extrap_prob, (int, float, np.floating, np.integer))
            or not math.isfinite(float(extrap_prob))
            or not (0.0 <= float(extrap_prob) <= 1.0)
        ):
            raise ValueError(f"extrap_prob must be finite and in [0.0, 1.0], got {extrap_prob!r}")
        if (
            isinstance(ctx_target_prob, bool)
            or not isinstance(ctx_target_prob, (int, float, np.floating, np.integer))
            or not math.isfinite(float(ctx_target_prob))
            or not (0.0 <= float(ctx_target_prob) <= 1.0)
        ):
            raise ValueError(f"ctx_target_prob must be finite and in [0.0, 1.0], got {ctx_target_prob!r}")
        if float(extrap_prob) > 0.0 and float(ctx_target_prob) > 0.0:
            raise ValueError("extrap_prob and ctx_target_prob are mutually exclusive")
        if stage == "train" and float(ctx_target_prob) > 0.0 and not bool(novel_only):
            raise ValueError("ctx_target_prob > 0 requires novel_only=True on train split")
        if not isinstance(skip_mono_cube, bool):
            raise ValueError(f"skip_mono_cube must be a bool, got {skip_mono_cube!r}")
        if not isinstance(load_gt_depth, bool):
            raise ValueError(f"load_gt_depth must be a bool, got {load_gt_depth!r}")
        if not isinstance(fix_opengl_pose, bool):
            raise ValueError(f"fix_opengl_pose must be a bool, got {fix_opengl_pose!r}")
        self.stage = stage
        self.novel_only = bool(novel_only)
        # extrap_prob, ctx_target_prob, and skip_mono_cube apply ONLY on train (NEVER val/test/predict).
        self.extrap_prob = float(extrap_prob) if stage == "train" else 0.0
        self.ctx_target_prob = float(ctx_target_prob) if stage == "train" else 0.0
        self.skip_mono_cube = bool(skip_mono_cube) and (stage == "train")
        self.load_gt_depth = bool(load_gt_depth)
        self.fix_opengl_pose = bool(fix_opengl_pose)
        self.to_tensor = tf.ToTensor()
        # NOTE: update near & far; remember to DISABLE `apply_bounds_shim` in encoder

        self.near = 0.45
        self.far = 10.0
        self.width = pano_width
        self.height = pano_height

        # scan folders in cfg.roots[0]
        if stage == "predict":
            stage = "test"

        height = 512
        height = max(height, 512)
        resolution = (height * 2, height)
        resolution = "x".join(map(str, resolution))
        if stage == "test":
            self.roots = []
            for test_dataset in test_datasets:
                name = test_dataset["name"]
                dis = test_dataset["dis"]
                self.roots.append(roots[0] / f"png_render_{stage}_{resolution}_seq_len_3_{name}_dist_{dis}")
        else:
            self.roots = [r / f"png_render_{stage}_{resolution}_seq_len_3_m3d_dist_0.5" for r in roots]

        data = []
        for root, test_dataset in zip(self.roots, test_datasets):
            if not os.path.exists(root):
                continue
            scenes = [f for f in os.listdir(root) if "DS_Store" not in f]
            scenes.sort()
            for s in scenes:
                data.append(
                    {
                        "root": root,
                        "scene_id": s,
                        "name": test_dataset["name"],
                        "dis": test_dataset["dis"],
                        "baseline": test_dataset["dis"] * 2,
                    }
                )
        self.data = data
        self.direction = get_panorama_ray_directions(self.height, self.width)
        self.e2c_mono = None if self.skip_mono_cube else Equirec2Cube(512, 1024, 256)

    def __getitem__(self, idx):
        data = self.data[idx].copy()
        scene = data["scene_id"]
        scene_path = data["root"] / scene
        views = [f for f in os.listdir(scene_path) if "DS_Store" not in f]
        views.sort()

        # Load the images.
        rgbs_path = [str(scene_path / v / "rgb.png") for v in views]
        if self.stage == "train" and self.extrap_prob > 0.0:
            u = random.random()
            if u < 0.5 * self.extrap_prob:
                context_indices = torch.tensor([0, 1])
                novel_idx = 2
            elif u < self.extrap_prob:
                context_indices = torch.tensor([2, 1])
                novel_idx = 0
            else:
                context_indices = torch.tensor([0, 2])
                novel_idx = 1
            target_indices = torch.tensor([novel_idx]) if self.novel_only else torch.tensor([0, 1, 2])
        elif self.stage == "train" and self.ctx_target_prob > 0.0 and self.novel_only:
            context_indices = torch.tensor([0, 2])
            u = random.random()
            if u < 0.5 * self.ctx_target_prob:
                target_indices = torch.tensor([0])
            elif u < self.ctx_target_prob:
                target_indices = torch.tensor([2])
            else:
                target_indices = torch.tensor([1])
        else:
            context_indices = torch.tensor([0, 2])
            target_indices = torch.tensor([1]) if self.novel_only else torch.tensor([0, 1, 2])
        context_images = [rgbs_path[i] for i in context_indices]
        target_images = [rgbs_path[i] for i in target_indices]
        context_images = self.convert_images(context_images)
        target_images = self.convert_images(target_images)

        skip_fast = self.stage == "train" and self.skip_mono_cube
        n_ctx = len(context_indices)
        n_tgt = len(target_indices)

        if skip_fast:
            # Train-only fast path: skip unused depth_anywhere.png, depth_metric.npy,
            # depth_conf.npy, and Equirec2Cube; return tiny zero placeholders (never None)
            # so PyTorch DataLoader default_collate always succeeds.
            context_depths = torch.zeros((n_ctx, 1, 1, 1), dtype=torch.float32)
            target_depths = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
            context_m_depths = torch.zeros((n_ctx, 1, 1, 1), dtype=torch.float32)
            target_m_depths = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
            context_m_confs = torch.zeros((n_ctx, 1, 1, 1), dtype=torch.float32)
            target_m_confs = torch.zeros((n_tgt, 1, 1, 1), dtype=torch.float32)
        else:
            # Load the depth.
            # relative depth path
            depths_path = [str(scene_path / v / "depth_anywhere.png") for v in views]
            context_depths = [depths_path[i] for i in context_indices]
            target_depths = [depths_path[i] for i in target_indices]
            context_depths = self.convert_images(context_depths)
            target_depths = self.convert_images(target_depths)

            # metric depth path
            depths_m_path = [str(scene_path / v / "depth_metric.npy") for v in views]
            confs_m_path = [str(scene_path / v / "depth_conf.npy") for v in views]
            context_m_depths = [depths_m_path[i] for i in context_indices]
            target_m_depths = [depths_m_path[i] for i in target_indices]
            context_m_depths = self.convert_depths(context_m_depths)
            target_m_depths = self.convert_depths(target_m_depths)

            context_m_confs = [confs_m_path[i] for i in context_indices]
            target_m_confs = [confs_m_path[i] for i in target_indices]
            context_m_confs = self.convert_depths(context_m_confs)
            target_m_confs = self.convert_depths(target_m_confs)

            context_depths = context_depths.clamp(min=0.0)
            target_depths = target_depths.clamp(min=0.0)

        # load camera
        trans_path = [scene_path / v / "tran.txt" for v in views]
        rots_path = [scene_path / v / "rot.txt" for v in views]
        trans = []
        rots = []
        for tran_path, rot_path in zip(trans_path, rots_path):
            trans.append(np.loadtxt(tran_path))
            rots.append(np.loadtxt(rot_path))
        trans = torch.tensor(np.array(trans))
        rots = torch.tensor(np.array(rots))
        extrinsics = self.convert_poses(trans, rots, fix_opengl_pose=self.fix_opengl_pose)

        intrinsics = torch.eye(3, dtype=torch.float32)
        fx, fy, cx, cy = 0.25, 0.5, 0.5, 0.5
        intrinsics[0, 0] = fx
        intrinsics[1, 1] = fy
        intrinsics[0, 2] = cx
        intrinsics[1, 2] = cy
        intrinsics = repeat(intrinsics, "h w -> b h w", b=len(extrinsics)).clone()

        input_dict = {"rgb": context_images}

        # process rays
        output_fovxs = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        output_fovys = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        input_directions = output_directions = self.direction.unsqueeze(0)
        input_rays_o, input_rays_d = get_rays(
            input_directions, extrinsics[context_indices], keepdim=True, normalize=False
        )
        output_rays_o, output_rays_d = get_rays(
            output_directions, extrinsics[target_indices], keepdim=True, normalize=False
        )

        if skip_fast:
            mono_images = torch.zeros((n_ctx, 1, 1, 1), dtype=torch.float32)
            cube_image = torch.zeros((n_ctx, 1, 1, 1), dtype=torch.float32)
        else:
            # resize images for mono depth
            mono_images = F.interpolate(context_images, size=(256, 512), mode="bilinear")
            mono_images = F.interpolate(mono_images, size=(512, 1024), mode="bilinear")

            # Project the images to the cube.
            cube_image = []
            for img in mono_images:
                img = img.numpy()
                img = rearrange(img, "c h w -> h w c")
                img = self.e2c_mono.run(img)
                cube_image.append(img)
            cube_image = np.stack(cube_image)
            cube_image = rearrange(cube_image, "v h w c -> v c h w")

        input_dict_pix = {
            "depth": context_depths,  # [B, 1, H, W]
            "depth_m": context_m_depths,  # [B, 1, H, W]
            "conf_m": context_m_confs,  # [B, 1, H, W]
            "ck": torch.zeros(1, 3, 3),
            "c2w": extrinsics[context_indices],
            "cx": torch.tensor([cx]),
            "cy": torch.tensor([cy]),
            "fx": torch.tensor([fx]),
            "fy": torch.tensor([fy]),
            "rays_o": input_rays_o,
            "rays_d": input_rays_d,
            "mono_image": mono_images,
            "cube_image": cube_image,
        }

        input_dict_vol = {"w2i": torch.inverse(extrinsics[context_indices])}

        output_dict = {
            "rgb": target_images,  # [B, 3, H, W]
            "depth": target_depths,  # [B, 1, H, W]
            "depth_m": target_m_depths,  # [B, 1, H, W]
            "conf_m": target_m_confs,  # [B, 1, H, W]
            "c2w": extrinsics[target_indices],  # [B, 4, 4]
            "fovx": output_fovxs,  # [B]
            "fovy": output_fovys,
            "rays_o": output_rays_o,
            "rays_d": output_rays_d,
        }

        # Load MP3D GT depth only when load_gt_depth=True (strict zero-touch GT in 0-GT training).
        if self.load_gt_depth:
            if data["name"] == "m3d":
                depths_path_gt = [str(scene_path / v / "depth.png") for v in views]
                context_depths_gt = [depths_path_gt[i] for i in context_indices]
                target_depths_gt = [depths_path_gt[i] for i in target_indices]
                context_depths_gt = self.convert_images(context_depths_gt)
                target_depths_gt = self.convert_images(target_depths_gt)
                context_depths_gt = context_depths_gt.float() / 1000.0
                target_depths_gt = target_depths_gt.float() / 1000.0
                context_depths_gt = context_depths_gt.clamp(min=0.0)
                target_depths_gt = target_depths_gt.clamp(min=0.0)
                context_mask_gt = (context_depths_gt > self.near) & (context_depths_gt < self.far)
                target_mask_gt = (target_depths_gt > self.near) & (target_depths_gt < self.far)
            else:
                context_depths_gt = torch.zeros((n_ctx, 1, self.height, self.width), dtype=torch.float32)
                context_mask_gt = torch.zeros((n_ctx, 1, self.height, self.width), dtype=torch.bool)
                target_depths_gt = torch.zeros((n_tgt, 1, self.height, self.width), dtype=torch.float32)
                target_mask_gt = torch.zeros((n_tgt, 1, self.height, self.width), dtype=torch.bool)
            input_dict_pix["depth_gt"] = context_depths_gt
            input_dict_pix["mask_gt"] = context_mask_gt
            output_dict["depth_gt"] = target_depths_gt
            output_dict["mask_gt"] = target_mask_gt

        scene_name = str(data["name"]) + "_" + str(data["dis"])
        return {
            "outputs": output_dict,
            "inputs": input_dict,
            "inputs_pix": input_dict_pix,
            "inputs_vol": input_dict_vol,
            "scene": scene_name,
        }

    def convert_poses(
        self,
        trans,
        rots,
        fix_opengl_pose=None,
    ):  # extrinsics
        if fix_opengl_pose is None:
            fix_opengl_pose = getattr(self, "fix_opengl_pose", False)
        if not isinstance(fix_opengl_pose, bool):
            raise ValueError(f"fix_opengl_pose must be a bool, got {fix_opengl_pose!r}")
        b, _ = trans.shape

        c2w = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        c2w[:, :3, :3] = rots
        if fix_opengl_pose:
            # Convert OpenGL c2w extrinsics to OpenCV camera convention via conjugation (c2c @ c2w @ c2c).
            c2w[:, :3, 3] = trans
            c2c = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32))
            c2w = c2c @ c2w @ c2c
        else:
            # Original CylinderSplat convention (preserved bitwise for legacy checkpoints).
            c2w[:, :3, 3] = -trans
        return c2w

    def convert_images(
        self,
        images,
    ):
        torch_images = []
        for image in images:
            image = Image.open(image)
            image = image.resize([self.width, self.height], Image.LANCZOS)
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def convert_depths(
        self,
        depths,
    ):
        torch_depths = []
        for depth in depths:
            depth = np.load(depth)
            depth = torch.tensor(depth, dtype=torch.float32)
            torch_depths.append(depth)
        return F.interpolate(
            torch.stack(torch_depths), size=(self.height, self.width), mode="bilinear", align_corners=False
        )

    def get_bound(
        self,
        bound,
        num_views,
    ):
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __len__(self) -> int:
        return len(self.data)


def get_generator(seed):
    generator = Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def load_MP3D_data(batch_size, stage="train", load_gt_depth=True, fix_opengl_pose=False):
    """

    Args:
        batch_size: B
        area: same | cross
    """

    ds_kwargs = {}
    if load_gt_depth is not True:
        ds_kwargs["load_gt_depth"] = load_gt_depth
    if fix_opengl_pose is not False:
        ds_kwargs["fix_opengl_pose"] = fix_opengl_pose
    MP3D = DatasetMP3D(stage=stage, **ds_kwargs)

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
        MP3D,
        batch_size=batch_size,
        num_workers=32,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )

    return dataloader
