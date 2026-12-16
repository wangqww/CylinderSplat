"""Gaussian splatting renderer (panorama rasterizer; optional cube-map "vanilla" rasterizer) and Gaussian helpers."""

import numpy as np
import torch
import torch.nn.functional as F

from pano2cube import Cube2Equirec

renderer_type = "panorama"  # "vanilla" or "panorama"

if renderer_type == "panorama":
    from pano_gaussian import GaussianRasterizationSettings, GaussianRasterizer
else:
    # Only the cube-map ("vanilla") renderer needs diff-gaussian-rasterization; it is
    # imported only when that renderer is selected, so it is not an install requirement.
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from .utils.ops import get_cam_info_gaussian
from .utils.typing import *


C0 = 0.28209479177387814


def RGB2SH(rgb):
    return (rgb - 0.5) / C0


def SH2RGB(sh):
    return sh * C0 + 0.5


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty


def strip_symmetric(sym):
    return strip_lowerdiag(sym)


def build_rotation(r):
    norm = torch.sqrt(r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device="cuda")

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]

    L = R @ L
    return L


def compute_equal_aabb_with_margin(
    minima: Float[Tensor, "*#batch 3"],
    maxima: Float[Tensor, "*#batch 3"],
    margin: float = 0.1,
) -> tuple[
    Float[Tensor, "*batch 3"],  # minima of the scene
    Float[Tensor, "*batch 3"],  # maxima of the scene
]:
    midpoint = (maxima + minima) * 0.5
    span = (maxima - minima).max() * (1 + margin)
    scene_minima = midpoint - 0.5 * span
    scene_maxima = midpoint + 0.5 * span
    return scene_minima, scene_maxima


class Depth2Normal(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.delzdelxkernel = torch.tensor(
            [
                [0.00000, 0.00000, 0.00000],
                [-1.00000, 0.00000, 1.00000],
                [0.00000, 0.00000, 0.00000],
            ]
        )
        self.delzdelykernel = torch.tensor(
            [
                [0.00000, -1.00000, 0.00000],
                [0.00000, 0.00000, 0.00000],
                [0.0000, 1.00000, 0.00000],
            ]
        )

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        B, C, H, W = x.shape
        delzdelxkernel = self.delzdelxkernel.view(1, 1, 3, 3).to(x.device)
        delzdelx = F.conv2d(x.reshape(B * C, 1, H, W), delzdelxkernel, padding=1).reshape(B, C, H, W)
        delzdelykernel = self.delzdelykernel.view(1, 1, 3, 3).to(x.device)
        delzdely = F.conv2d(x.reshape(B * C, 1, H, W), delzdelykernel, padding=1).reshape(B, C, H, W)
        normal = -torch.cross(delzdelx, delzdely, dim=1)
        return normal


class GaussianRenderer:
    def __init__(
        self,
        device,
        resolution: list = [512, 512],
        znear: float = 0.1,
        zfar: float = 100.0,
        prune_invisible: bool = False,
        **kwargs,
    ):
        """
        prune_invisible: drop the Gaussians whose opacity is below 1/255 before rasterising. The rasteriser skips every
            pixel contribution with alpha = min(0.99, opacity * exp(power)) < 1/255 (power <= 0), forward and
            backward, so such a Gaussian never blends and never gets a gradient: renders are unchanged.
        """
        self.renderer_type = renderer_type
        if renderer_type == "panorama":
            self.resolution = resolution
        else:
            self.resolution = [int(resolution[0] / 2), int(resolution[1] / 4)]
        self.znear = znear
        self.zfar = zfar
        self.prune_invisible = prune_invisible
        init_device = "cuda" if torch.cuda.is_available() else device
        self.bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device=init_device)

        self.normal_module = Depth2Normal().to(device)

        self.setup_functions()
        self.C2E = Cube2Equirec(cube_length=resolution[0] // 2, equ_h=resolution[1] // 2, device=init_device)
        self.extrinsics = torch.tensor(
            [
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [[0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            ]
        )  ### w2c

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def render(
        self,
        gaussians: Float[Tensor, "B N F"],
        c2w: Float[Tensor, "B V 4 4"],
        fovx: Float[Tensor, "B V"] = None,
        fovy: Float[Tensor, "B V"] = None,
        rays_o: Float[Tensor, "B V H W 3"] = None,
        rays_d: Float[Tensor, "B V H W 3"] = None,
        bg_color: Float[Tensor, "... 3"] = None,
        scale_modifier: float = 1.0,
    ):
        # gaussians: [B, N, 14]
        # cam_view, cam_view_proj: [B, V, 4, 4]
        # cam_pos: [B, V, 3]

        # at least one of fovx and fovy is not none
        assert fovx is not None or fovy is not None
        if fovx is None:
            fovx = fovy
        if fovy is None:
            fovy = fovx

        device = gaussians.device

        if self.renderer_type == "vanilla":
            c2b = torch.inverse(self.extrinsics).to(c2w.device)
            c2w = c2w[:, :, None, :, :] @ c2b[None, None, :, :, :]  # B V 6 4 4
            c2w = c2w.reshape(c2w.shape[0], -1, 4, 4)
            fovx = fovx.repeat(1, 6)
            fovy = fovy.repeat(1, 6)
        B, V = c2w.shape[:2]

        # loop of loop...
        images = []
        alphas = []
        depths = []
        for b in range(B):
            gaussians_b = gaussians[b]
            if self.prune_invisible:
                # the kernel's threshold 1.0f / 255.0f, compared in float32
                visible = gaussians_b[:, 6].float() >= torch.tensor(1.0 / 255.0, dtype=torch.float32, device=device)
                gaussians_b = gaussians_b[visible]
            means3D = gaussians_b[:, 0:3].contiguous().float()
            rgbs = gaussians_b[:, 3:6].contiguous().float()  # [N, 3]
            opacity = gaussians_b[:, 6:7].contiguous().float()
            rotations = gaussians_b[:, 7:11].contiguous().float()
            scales = gaussians_b[:, 11:].contiguous().float()
            means2D = torch.zeros_like(means3D, dtype=means3D.dtype, device=device)

            for v in range(V):
                fovx_ = fovx[b, v].clone()
                fovy_ = fovy[b, v].clone()
                c2w_ = c2w[b, v].clone()
                w2c, proj, cam_p = get_cam_info_gaussian(
                    c2w=c2w_, fovx=fovx_, fovy=fovy_, znear=self.znear, zfar=self.zfar
                )
                # render novel views
                tan_half_fovx = torch.tan(fovx_ * 0.5)
                tan_half_fovy = torch.tan(fovy_ * 0.5)

                if self.renderer_type == "vanilla":
                    raster_settings = GaussianRasterizationSettings(
                        image_height=self.resolution[0],
                        image_width=self.resolution[1],
                        tanfovx=tan_half_fovx,
                        tanfovy=tan_half_fovy,
                        bg=self.bg_color if bg_color is None else bg_color,
                        scale_modifier=scale_modifier,
                        viewmatrix=w2c,
                        projmatrix=proj,
                        sh_degree=0,
                        campos=cam_p,
                        prefiltered=False,
                        debug=False,
                    )
                    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
                elif self.renderer_type == "panorama":
                    raster_settings = GaussianRasterizationSettings(
                        image_height=self.resolution[0],
                        image_width=self.resolution[1],
                        tanfovx=tan_half_fovx,
                        tanfovy=tan_half_fovy,
                        bg=self.bg_color if bg_color is None else bg_color,
                        scale_modifier=1.0,
                        viewmatrix=w2c,
                        projmatrix=proj,
                        sh_degree=0,
                        campos=cam_p,
                        prefiltered=False,  # This matches the original usage.
                        debug=False,
                    )
                    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
                else:
                    raise NotImplementedError

                # Rasterize visible Gaussians to image, obtain their radii (on screen).
                if self.renderer_type == "vanilla":
                    rendered_image, radii, rendered_depth, rendered_alpha = rasterizer(
                        means3D=means3D,
                        means2D=means2D,
                        shs=None,
                        colors_precomp=rgbs,
                        opacities=opacity,
                        scales=scales,
                        rotations=rotations,
                        cov3D_precomp=None,
                    )
                elif self.renderer_type == "panorama":
                    rendered_image, feature_map, confidence_map, rendered_alpha, rendered_depth, rendered_radii = (
                        rasterizer(
                            means3D=means3D,
                            means2D=means2D,
                            shs=None,
                            colors_precomp=rgbs,
                            opacities=opacity,
                            scales=scales,
                            rotations=rotations,
                            cov3D_precomp=None,
                        )
                    )
                else:
                    raise NotImplementedError

                rendered_image = torch.clamp(rendered_image, min=0.0, max=1.0)
                images.append(rendered_image)
                alphas.append(rendered_alpha)
                depths.append(rendered_depth)
        if self.renderer_type == "panorama":
            images = torch.stack(images, dim=0).view(B, V, 3, self.resolution[0], self.resolution[1])
            alphas = torch.stack(alphas, dim=0).view(B, V, 1, self.resolution[0], self.resolution[1])
            depths = torch.stack(depths, dim=0).view(B, V, 1, self.resolution[0], self.resolution[1])
        else:
            images = self.C2E(torch.stack(images, dim=0)).view(B, -1, 3, self.resolution[0] * 2, self.resolution[1] * 4)
            alphas = self.C2E(torch.stack(alphas, dim=0)).view(B, -1, 1, self.resolution[0] * 2, self.resolution[1] * 4)
            depths = self.C2E(torch.stack(depths, dim=0)).view(B, -1, 1, self.resolution[0] * 2, self.resolution[1] * 4)
        return {
            "image": images,  # [B, V, 3, H, W]
            "alpha": alphas,  # [B, V, 1, H, W]
            "depth": depths,
        }

    def render_explicit(
        self,
        means: Float[Tensor, "B N 3"],
        colors: Float[Tensor, "B N 3"],
        opacities: Float[Tensor, "B N 1"],
        cov3D_precomp: Float[Tensor, "B N 6"],
        c2w: Float[Tensor, "B V 4 4"],
        fovx: Float[Tensor, "B V"] = None,
        fovy: Float[Tensor, "B V"] = None,
        rays_o: Float[Tensor, "B V H W 3"] = None,
        rays_d: Float[Tensor, "B V H W 3"] = None,
        bg_color: Float[Tensor, "... 3"] = None,
        resolution: Optional[Tuple[int, int]] = None,
    ):
        """Render Gaussians with precomputed RGB colors and world-space 3D covariances.

        Args:
            means: World-space Gaussian centers [B, N, 3].
            colors: Precomputed RGB colors [B, N, 3] (or per-view [B, V, N, 3]).
            opacities: Opacities in [0, 1], shape [B, N, 1], [B, N], or per-view [B, V, N, 1].
            cov3D_precomp: Upper-triangular world-space covariance [xx, xy, xz, yy, yz, zz], shape [B, N, 6].
            c2w: Camera-to-world extrinsics [B, V, 4, 4].
            fovx, fovy: Field of view in radians [B, V].
            rays_o, rays_d: Unused compatibility arguments matching render().
            bg_color: Optional background RGB color [3]; defaults to self.bg_color on means.device.
            resolution: Optional custom (H, W) tuple for panorama mode (requires W == 2 * H; disallowed in vanilla).

        Returns:
            Dict with "image" [B, V, 3, H, W], "alpha" [B, V, 1, H, W], "depth" [B, V, 1, H, W].
        """
        assert fovx is not None or fovy is not None
        if fovx is None:
            fovx = fovy
        if fovy is None:
            fovy = fovx

        if resolution is not None:
            if self.renderer_type == "vanilla":
                raise ValueError(
                    f"render_explicit custom resolution is not supported in 'vanilla' mode, got {resolution!r}"
                )
            if not isinstance(resolution, (tuple, list)) or len(resolution) != 2:
                raise ValueError(f"resolution must be a 2-tuple of positive integers (H, W), got {resolution!r}")
            res_h, res_w = resolution
            if (
                isinstance(res_h, bool)
                or isinstance(res_w, bool)
                or not isinstance(res_h, int)
                or not isinstance(res_w, int)
                or res_h <= 0
                or res_w <= 0
            ):
                raise ValueError(
                    f"resolution must be a 2-tuple of positive non-bool integers (H, W), got {resolution!r}"
                )
            if self.renderer_type == "panorama" and res_w != 2 * res_h:
                raise ValueError(
                    f"panorama render_explicit requires W == 2 * H (else CUDA rasterizer switches to pinhole), "
                    f"got resolution=({res_h}, {res_w})"
                )
            render_h, render_w = int(res_h), int(res_w)
        else:
            render_h, render_w = self.resolution[0], self.resolution[1]

        if opacities.ndim == 2:
            opacities = opacities.unsqueeze(-1)
            per_view_opacities = False
        elif opacities.ndim == 3:
            per_view_opacities = False
        elif opacities.ndim == 4:
            expected_op_shape = (int(c2w.shape[0]), int(c2w.shape[1]), int(means.shape[1]), 1)
            if tuple(opacities.shape) != expected_op_shape:
                raise ValueError(
                    f"4D per-view opacities must have shape (B, V, N, 1)={expected_op_shape}, "
                    f"got {tuple(opacities.shape)}"
                )
            per_view_opacities = True
        else:
            raise ValueError(
                f"opacities must be 2D [B, N], 3D [B, N, 1], or 4D [B, V, N, 1], got {tuple(opacities.shape)}"
            )

        device = means.device
        if colors.ndim == 3:
            per_view_colors = False
        elif colors.ndim == 4:
            expected_color_shape = (int(c2w.shape[0]), int(c2w.shape[1]), int(means.shape[1]), 3)
            if tuple(colors.shape) != expected_color_shape:
                raise ValueError(
                    f"4D per-view colors must have shape (B, V, N, 3)={expected_color_shape}, "
                    f"got {tuple(colors.shape)}"
                )
            per_view_colors = True
        else:
            raise ValueError(
                f"colors must be 3D [B, N, 3] or 4D [B, V, N, 3], got {tuple(colors.shape)}"
            )

        with torch.cuda.amp.autocast(enabled=False):
            c2w_f = c2w.float()
            fovx_f = fovx.float()
            fovy_f = fovy.float()
            bg = (self.bg_color if bg_color is None else bg_color).to(device=device, dtype=torch.float32).reshape(3)

            if self.renderer_type == "vanilla":
                c2b = torch.inverse(self.extrinsics).to(c2w_f.device)
                c2w_f = c2w_f[:, :, None, :, :] @ c2b[None, None, :, :, :]  # B V 6 4 4
                c2w_f = c2w_f.reshape(c2w_f.shape[0], -1, 4, 4)
                fovx_f = fovx_f.repeat(1, 6)
                fovy_f = fovy_f.repeat(1, 6)
                if per_view_colors:
                    colors = colors.repeat_interleave(6, dim=1)
                if per_view_opacities:
                    opacities = opacities.repeat_interleave(6, dim=1)
            B, V = c2w_f.shape[:2]
            H, W = render_h, render_w
            vis_thresh = torch.tensor(1.0 / 255.0, dtype=torch.float32, device=device)

            images = []
            alphas = []
            depths = []
            for b in range(B):
                means_b_raw = means[b]
                colors_b_raw = colors[b]
                opacities_b_raw = opacities[b]
                cov_b_raw = cov3D_precomp[b]

                if not per_view_opacities:
                    if self.prune_invisible:
                        visible = opacities_b_raw[:, 0].float() >= vis_thresh
                        means_b = means_b_raw[visible]
                        opacities_b = opacities_b_raw[visible]
                        cov_b = cov_b_raw[visible]
                    else:
                        visible = None
                        means_b = means_b_raw
                        opacities_b = opacities_b_raw
                        cov_b = cov_b_raw

                    if means_b.shape[0] == 0:
                        zero_anchor = (
                            means_b_raw.float().sum() * 0.0
                            + colors_b_raw.float().sum() * 0.0
                            + opacities_b_raw.float().sum() * 0.0
                            + cov_b_raw.float().sum() * 0.0
                        )
                        empty_img = bg.view(3, 1, 1).expand(3, H, W).clamp(min=0.0, max=1.0) + zero_anchor
                        empty_alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor
                        empty_depth = torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor
                        for _ in range(V):
                            images.append(empty_img)
                            alphas.append(empty_alpha)
                            depths.append(empty_depth)
                        continue

                    means3D_shared = means_b.contiguous().float()
                    opacity_shared = opacities_b.contiguous().float()
                    cov_i_shared = cov_b.contiguous().float()
                    means2D_shared = torch.zeros_like(means3D_shared, dtype=means3D_shared.dtype, device=device)
                    if not per_view_colors:
                        colors_i_shared = (
                            (colors_b_raw[visible] if visible is not None else colors_b_raw).contiguous().float()
                        )
                elif not self.prune_invisible:
                    if means_b_raw.shape[0] == 0:
                        zero_anchor = (
                            means_b_raw.float().sum() * 0.0
                            + colors_b_raw.float().sum() * 0.0
                            + opacities_b_raw.float().sum() * 0.0
                            + cov_b_raw.float().sum() * 0.0
                        )
                        empty_img = bg.view(3, 1, 1).expand(3, H, W).clamp(min=0.0, max=1.0) + zero_anchor
                        empty_alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor
                        empty_depth = torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor
                        for _ in range(V):
                            images.append(empty_img)
                            alphas.append(empty_alpha)
                            depths.append(empty_depth)
                        continue

                    means3D_shared = means_b_raw.contiguous().float()
                    cov_i_shared = cov_b_raw.contiguous().float()
                    means2D_shared = torch.zeros_like(means3D_shared, dtype=means3D_shared.dtype, device=device)
                    if not per_view_colors:
                        colors_i_shared = colors_b_raw.contiguous().float()

                for v in range(V):
                    if per_view_opacities:
                        op_v_raw = opacities_b_raw[v]
                        if self.prune_invisible:
                            vis_v = op_v_raw[:, 0].float() >= vis_thresh
                            means_v = means_b_raw[vis_v]
                            if means_v.shape[0] == 0:
                                zero_anchor = (
                                    means_b_raw.float().sum() * 0.0
                                    + (colors_b_raw[v] if per_view_colors else colors_b_raw).float().sum() * 0.0
                                    + op_v_raw.float().sum() * 0.0
                                    + cov_b_raw.float().sum() * 0.0
                                )
                                images.append(bg.view(3, 1, 1).expand(3, H, W).clamp(min=0.0, max=1.0) + zero_anchor)
                                alphas.append(torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor)
                                depths.append(torch.zeros((1, H, W), dtype=torch.float32, device=device) + zero_anchor)
                                continue
                            means3D = means_v.contiguous().float()
                            opacity = op_v_raw[vis_v].contiguous().float()
                            cov_i = cov_b_raw[vis_v].contiguous().float()
                            means2D = torch.zeros_like(means3D, dtype=means3D.dtype, device=device)
                            colors_i = (
                                colors_b_raw[v][vis_v] if per_view_colors else colors_b_raw[vis_v]
                            ).contiguous().float()
                        else:
                            means3D = means3D_shared
                            opacity = op_v_raw.contiguous().float()
                            cov_i = cov_i_shared
                            means2D = means2D_shared
                            colors_i = (
                                colors_b_raw[v].contiguous().float() if per_view_colors else colors_i_shared
                            )
                    else:
                        means3D = means3D_shared
                        opacity = opacity_shared
                        cov_i = cov_i_shared
                        means2D = means2D_shared
                        colors_i = (
                            (colors_b_raw[v][visible] if visible is not None else colors_b_raw[v]).contiguous().float()
                            if per_view_colors
                            else colors_i_shared
                        )
                    fovx_ = fovx_f[b, v].clone()
                    fovy_ = fovy_f[b, v].clone()
                    c2w_ = c2w_f[b, v].clone()
                    w2c, proj, cam_p = get_cam_info_gaussian(
                        c2w=c2w_, fovx=fovx_, fovy=fovy_, znear=self.znear, zfar=self.zfar
                    )
                    tan_half_fovx = torch.tan(fovx_ * 0.5)
                    tan_half_fovy = torch.tan(fovy_ * 0.5)

                    if self.renderer_type == "vanilla":
                        raster_settings = GaussianRasterizationSettings(
                            image_height=H,
                            image_width=W,
                            tanfovx=tan_half_fovx,
                            tanfovy=tan_half_fovy,
                            bg=bg,
                            scale_modifier=1.0,
                            viewmatrix=w2c,
                            projmatrix=proj,
                            sh_degree=0,
                            campos=cam_p,
                            prefiltered=False,
                            debug=False,
                        )
                        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
                        rendered_image, radii, rendered_depth, rendered_alpha = rasterizer(
                            means3D=means3D,
                            means2D=means2D,
                            shs=None,
                            colors_precomp=colors_i,
                            opacities=opacity,
                            scales=None,
                            rotations=None,
                            cov3D_precomp=cov_i,
                        )
                    elif self.renderer_type == "panorama":
                        raster_settings = GaussianRasterizationSettings(
                            image_height=H,
                            image_width=W,
                            tanfovx=tan_half_fovx,
                            tanfovy=tan_half_fovy,
                            bg=bg,
                            scale_modifier=1.0,
                            viewmatrix=w2c,
                            projmatrix=proj,
                            sh_degree=0,
                            campos=cam_p,
                            prefiltered=False,
                            debug=False,
                        )
                        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
                        rendered_image, feature_map, confidence_map, rendered_alpha, rendered_depth, rendered_radii = (
                            rasterizer(
                                means3D=means3D,
                                means2D=means2D,
                                shs=None,
                                colors_precomp=colors_i,
                                opacities=opacity,
                                scales=None,
                                rotations=None,
                                cov3D_precomp=cov_i,
                            )
                        )
                    else:
                        raise NotImplementedError

                    rendered_image = torch.clamp(rendered_image, min=0.0, max=1.0)
                    images.append(rendered_image)
                    alphas.append(rendered_alpha)
                    depths.append(rendered_depth)

            if self.renderer_type == "panorama":
                images = torch.stack(images, dim=0).view(B, V, 3, H, W)
                alphas = torch.stack(alphas, dim=0).view(B, V, 1, H, W)
                depths = torch.stack(depths, dim=0).view(B, V, 1, H, W)
            else:
                images = self.C2E(torch.stack(images, dim=0)).view(B, -1, 3, H * 2, W * 4)
                alphas = self.C2E(torch.stack(alphas, dim=0)).view(B, -1, 1, H * 2, W * 4)
                depths = self.C2E(torch.stack(depths, dim=0)).view(B, -1, 1, H * 2, W * 4)
            return {
                "image": images,  # [B, V, 3, H, W]
                "alpha": alphas,  # [B, V, 1, H, W]
                "depth": depths,
            }

    def save_ply(self, gaussians, path, compatible=True):
        # gaussians: [B, N, 14]
        # compatible: save pre-activated gaussians as in the original paper

        assert gaussians.shape[0] == 1, "only support batch size 1"

        from plyfile import PlyData, PlyElement

        means3D = gaussians[0, :, 0:3].contiguous().float()
        opacity = gaussians[0, :, 3:4].contiguous().float()
        scales = gaussians[0, :, 4:7].contiguous().float()
        rotations = gaussians[0, :, 7:11].contiguous().float()
        shs = gaussians[0, :, 11:].unsqueeze(1).contiguous().float()  # [N, 1, 3]

        # prune by opacity
        mask = opacity.squeeze(-1) >= 0.005
        means3D = means3D[mask]
        opacity = opacity[mask]
        scales = scales[mask]
        rotations = rotations[mask]
        shs = shs[mask]

        # invert activation to make it compatible with the original ply format
        if compatible:
            opacity = inverse_sigmoid(opacity)
            scales = torch.log(scales + 1e-8)
            shs = (shs - 0.5) / 0.28209479177387814

        xyzs = means3D.detach().cpu().numpy()
        f_dc = shs.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = opacity.detach().cpu().numpy()
        scales = scales.detach().cpu().numpy()
        rotations = rotations.detach().cpu().numpy()

        l = ["x", "y", "z"]
        # All channels except the 3 DC
        for i in range(f_dc.shape[1]):
            l.append("f_dc_{}".format(i))
        l.append("opacity")
        for i in range(scales.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(rotations.shape[1]):
            l.append("rot_{}".format(i))

        dtype_full = [(attribute, "f4") for attribute in l]

        elements = np.empty(xyzs.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyzs, f_dc, opacities, scales, rotations), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")

        PlyData([el]).write(path)

    def load_ply(self, path, compatible=True):

        from plyfile import PlyData

        plydata = PlyData.read(path)

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        print("Number of points at loading : ", xyz.shape[0])

        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        shs = np.zeros((xyz.shape[0], 3))
        shs[:, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        shs[:, 1] = np.asarray(plydata.elements[0]["f_dc_1"])
        shs[:, 2] = np.asarray(plydata.elements[0]["f_dc_2"])

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot_")]
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        gaussians = np.concatenate([xyz, opacities, scales, rots, shs], axis=1)
        gaussians = torch.from_numpy(gaussians).float()  # cpu

        if compatible:
            gaussians[..., 3:4] = torch.sigmoid(gaussians[..., 3:4])
            gaussians[..., 4:7] = torch.exp(gaussians[..., 4:7])
            gaussians[..., 11:] = 0.28209479177387814 * gaussians[..., 11:] + 0.5

        return gaussians

    def render_orthographic(
        self,
        gaussians: Float[Tensor, "B N F"],
        bg_color: Float[Tensor, "... 3"] = None,
        scale_modifier: float = 1.0,
        width: float = 30,
        height: float = 30,
        fov_degrees: float = 0.1,
        margin: float = 0.1,
        look_axis: int = 1,
        bev_width: int = 256,
    ):
        device = gaussians.device
        B = gaussians.shape[0]
        images = []
        alphas = []
        depths = []
        for b in range(B):
            means3D = gaussians[b, :, 0:3].contiguous().float()
            means2D = torch.zeros_like(means3D, dtype=means3D.dtype, device=device)
            rgbs = gaussians[b, :, 3:6].contiguous().float()  # [N, 3]
            opacity = gaussians[b, :, 6:7].contiguous().float()
            rotations = gaussians[b, :, 7:11].contiguous().float()
            scales = gaussians[b, :, 11:].contiguous().float()

            minima = means3D.min(dim=0).values
            maxima = means3D.max(dim=0).values
            scene_minima, scene_maxima = compute_equal_aabb_with_margin(minima, maxima, margin=margin / 2)

            right_axis = (look_axis + 1) % 3
            down_axis = (look_axis + 2) % 3

            extrinsics = torch.zeros((4, 4), dtype=torch.float32, device=device)
            extrinsics[right_axis, 0] = 1
            extrinsics[down_axis, 1] = 1
            extrinsics[look_axis, 2] = 1

            extrinsics[look_axis, 3] = scene_minima[look_axis]
            extrinsics[3, 3] = 1

            extents = scene_maxima - scene_minima
            far = extents[look_axis]
            near = torch.zeros_like(far)

            fovx = torch.tensor(fov_degrees, device=extrinsics.device).deg2rad()
            tan_fov_x = (0.5 * fovx).tan()
            distance_to_near = (0.5 * width) / tan_fov_x
            tan_fov_y = 0.5 * height / distance_to_near
            fovy = (2 * tan_fov_y).atan()
            near = near + distance_to_near
            far = far + distance_to_near
            move_back = torch.eye(4, dtype=torch.float32, device=extrinsics.device)
            move_back[2, 3] = -distance_to_near
            extrinsics = extrinsics @ move_back

            w2c, proj, cam_p = get_cam_info_gaussian(
                c2w=extrinsics, fovx=fovx, fovy=fovy, znear=self.znear, zfar=self.zfar
            )
            # render novel views
            tan_half_fovx = torch.tan(fovx * 0.5)
            tan_half_fovy = torch.tan(fovy * 0.5)

            if self.renderer_type == "vanilla":
                raster_settings = GaussianRasterizationSettings(
                    image_height=bev_width,
                    image_width=bev_width,
                    tanfovx=tan_half_fovx,
                    tanfovy=tan_half_fovy,
                    bg=self.bg_color if bg_color is None else bg_color,
                    scale_modifier=scale_modifier,
                    viewmatrix=w2c,
                    projmatrix=proj,
                    sh_degree=0,
                    campos=cam_p,
                    prefiltered=False,
                    debug=False,
                )
                rasterizer = GaussianRasterizer(raster_settings=raster_settings)
            elif self.renderer_type == "panorama":
                raster_settings = GaussianRasterizationSettings(
                    image_height=bev_width,
                    image_width=bev_width,
                    tanfovx=tan_half_fovx,
                    tanfovy=tan_half_fovy,
                    bg=self.bg_color if bg_color is None else bg_color,
                    scale_modifier=scale_modifier,
                    viewmatrix=w2c,
                    projmatrix=proj,
                    sh_degree=0,
                    campos=cam_p,
                    prefiltered=False,  # This matches the original usage.
                    debug=False,
                )
                rasterizer = GaussianRasterizer(raster_settings=raster_settings)
            else:
                raise NotImplementedError

            # Rasterize visible Gaussians to image, obtain their radii (on screen).
            if self.renderer_type == "vanilla":
                rendered_image, radii, rendered_depth, rendered_alpha = rasterizer(
                    means3D=means3D,
                    means2D=means2D,
                    shs=None,
                    colors_precomp=rgbs,
                    opacities=opacity,
                    scales=scales,
                    rotations=rotations,
                    cov3D_precomp=None,
                )
            elif self.renderer_type == "panorama":
                rendered_image, feature_map, confidence_map, mask, rendered_depth, rendered_alpha = rasterizer(
                    means3D=means3D,
                    means2D=means2D,
                    shs=None,
                    colors_precomp=rgbs,
                    opacities=opacity,
                    scales=scales,
                    rotations=rotations,
                    cov3D_precomp=None,
                )
            else:
                raise NotImplementedError

            rendered_image = torch.clamp(rendered_image, min=0.0, max=1.0)
            images.append(rendered_image)
            alphas.append(rendered_depth)
            depths.append(rendered_depth)

        images = torch.stack(images, dim=0).view(B, 3, bev_width, bev_width)
        alphas = torch.stack(alphas, dim=0).view(B, 1, bev_width, bev_width)
        depths = torch.stack(depths, dim=0).view(B, 1, bev_width, bev_width)

        return {
            "image": images,  # [B, V, 3, H, W]
            "alpha": alphas,  # [B, V, 1, H, W]
            "depth": depths,
        }
