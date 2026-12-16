"""Matterport3D single-view panorama loader at 512x1024 (context=[1], target=[0, 1, 2], skips slow Equirec2Cube)."""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf
from einops import repeat
from PIL import Image
from torch import Generator
from torch.utils.data import DataLoader, Dataset

from model.utils.ops import get_panorama_ray_directions, get_rays
from .paths import PANO_GRF_ROOT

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
pano_width = 1024
pano_height = 512


class DatasetMP3D(Dataset):
    def __init__(self, stage="train", load_gt_depth=True, fix_opengl_pose=True):
        super().__init__()
        if not isinstance(load_gt_depth, bool):
            raise ValueError(f"load_gt_depth must be a bool, got {load_gt_depth!r}")
        if not isinstance(fix_opengl_pose, bool):
            raise ValueError(f"fix_opengl_pose must be a bool, got {fix_opengl_pose!r}")
        self.stage = stage
        self.load_gt_depth = bool(load_gt_depth)
        self.fix_opengl_pose = bool(fix_opengl_pose)
        self.to_tensor = tf.ToTensor()
        self.near = 0.45
        self.far = 10.0
        self.width = pano_width
        self.height = pano_height

        if stage == "predict":
            stage = "test"

        height = 512
        resolution = f"{height * 2}x{height}"
        if stage == "test":
            self.roots = [
                roots[0] / f"png_render_{stage}_{resolution}_seq_len_3_{td['name']}_dist_{td['dis']}"
                for td in test_datasets
            ]
        else:
            self.roots = [r / f"png_render_{stage}_{resolution}_seq_len_3_m3d_dist_0.5" for r in roots]

        data = []
        for root, test_dataset in zip(self.roots, test_datasets):
            if not os.path.exists(root):
                continue
            scenes = sorted(f for f in os.listdir(root) if "DS_Store" not in f)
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

    def __getitem__(self, idx):
        data = self.data[idx].copy()
        scene_path = data["root"] / data["scene_id"]
        views = sorted(f for f in os.listdir(scene_path) if "DS_Store" not in f)

        rgbs_path = [str(scene_path / v / "rgb.png") for v in views]
        context_indices = torch.tensor([1])
        target_indices = torch.tensor([0, 1, 2])
        context_images = self.convert_images([rgbs_path[i] for i in context_indices])
        target_images = self.convert_images([rgbs_path[i] for i in target_indices])

        depths_path = [str(scene_path / v / "depth_anywhere.png") for v in views]
        context_depths = self.convert_images([depths_path[i] for i in context_indices]).clamp(min=0.0)
        target_depths = self.convert_images([depths_path[i] for i in target_indices]).clamp(min=0.0)

        depths_m_path = [str(scene_path / v / "depth_metric.npy") for v in views]
        confs_m_path = [str(scene_path / v / "depth_conf.npy") for v in views]
        context_m_depths = self.convert_depths([depths_m_path[i] for i in context_indices])
        target_m_depths = self.convert_depths([depths_m_path[i] for i in target_indices])
        context_m_confs = self.convert_depths([confs_m_path[i] for i in context_indices])
        target_m_confs = self.convert_depths([confs_m_path[i] for i in target_indices])

        trans = torch.tensor(np.array([np.loadtxt(scene_path / v / "tran.txt") for v in views]))
        rots = torch.tensor(np.array([np.loadtxt(scene_path / v / "rot.txt") for v in views]))
        extrinsics = self.convert_poses(trans, rots, fix_opengl_pose=self.fix_opengl_pose)

        fx, fy, cx, cy = 0.25, 0.5, 0.5, 0.5
        output_fovxs = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        output_fovys = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        input_directions = output_directions = self.direction.unsqueeze(0)
        input_rays_o, input_rays_d = get_rays(
            input_directions, extrinsics[context_indices], keepdim=True, normalize=False
        )
        output_rays_o, output_rays_d = get_rays(
            output_directions, extrinsics[target_indices], keepdim=True, normalize=False
        )

        n_ctx, n_tgt = len(context_indices), len(target_indices)
        input_dict_pix = {
            "depth": context_depths,
            "depth_m": context_m_depths,
            "conf_m": context_m_confs,
            "ck": torch.zeros(1, 3, 3),
            "c2w": extrinsics[context_indices],
            "cx": torch.tensor([cx]),
            "cy": torch.tensor([cy]),
            "fx": torch.tensor([fx]),
            "fy": torch.tensor([fy]),
            "rays_o": input_rays_o,
            "rays_d": input_rays_d,
        }
        output_dict = {
            "rgb": target_images,
            "depth": target_depths,
            "depth_m": target_m_depths,
            "conf_m": target_m_confs,
            "c2w": extrinsics[target_indices],
            "fovx": output_fovxs,
            "fovy": output_fovys,
            "rays_o": output_rays_o,
            "rays_d": output_rays_d,
        }
        # Load MP3D GT depth only when load_gt_depth=True (strict zero-touch GT in 0-GT training).
        if self.load_gt_depth:
            if data["name"] == "m3d":
                depths_path_gt = [str(scene_path / v / "depth.png") for v in views]
                context_depths_gt = (self.convert_images([depths_path_gt[i] for i in context_indices]).float() / 1000.0).clamp(min=0.0)
                target_depths_gt = (self.convert_images([depths_path_gt[i] for i in target_indices]).float() / 1000.0).clamp(min=0.0)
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
        return {
            "outputs": output_dict,
            "inputs": {"rgb": context_images},
            "inputs_pix": input_dict_pix,
            "inputs_vol": {"w2i": torch.inverse(extrinsics[context_indices])},
            "scene": f"{data['name']}_{data['dis']}",
        }

    def convert_poses(self, trans, rots, fix_opengl_pose=None):
        if fix_opengl_pose is None:
            fix_opengl_pose = getattr(self, "fix_opengl_pose", True)
        if not isinstance(fix_opengl_pose, bool):
            raise ValueError(f"fix_opengl_pose must be a bool, got {fix_opengl_pose!r}")
        b, _ = trans.shape
        c2w = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        c2w[:, :3, :3] = rots
        if fix_opengl_pose:
            c2w[:, :3, 3] = trans
            c2c = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32))
            return c2c @ c2w @ c2c
        c2w[:, :3, 3] = -trans
        return c2w

    def convert_images(self, images):
        torch_images = []
        target_size = (self.width, self.height)
        for image_path in images:
            with Image.open(image_path) as image:
                if image.size != target_size:
                    image = image.resize([self.width, self.height], Image.LANCZOS)
                torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def convert_depths(self, depths):
        torch_depths = []
        for depth in depths:
            d = torch.tensor(np.load(depth), dtype=torch.float32)
            if d.ndim == 2:
                d = d.unsqueeze(0)
            torch_depths.append(d)
        stacked = torch.stack(torch_depths)
        if tuple(stacked.shape[-2:]) == (self.height, self.width):
            return stacked
        return F.interpolate(stacked, size=(self.height, self.width), mode="bilinear", align_corners=False)

    def get_bound(self, bound, num_views):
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


def load_MP3D_data(batch_size, stage="train", load_gt_depth=True, fix_opengl_pose=True):
    ds_kwargs = {}
    if load_gt_depth is not True:
        ds_kwargs["load_gt_depth"] = load_gt_depth
    if fix_opengl_pose is not True:
        ds_kwargs["fix_opengl_pose"] = fix_opengl_pose
    mp3d = DatasetMP3D(stage=stage, **ds_kwargs)
    if stage == "train":
        seed, persistent_workers = 1234, True
    elif stage == "val":
        seed, persistent_workers = 3456, True
    elif stage == "test":
        seed, persistent_workers = 2345, False
    else:
        seed, persistent_workers = 6789, True
    return DataLoader(
        mp3d,
        batch_size=batch_size,
        num_workers=32,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )
