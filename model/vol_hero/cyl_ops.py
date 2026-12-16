"""3D cylindrical geometry, circular padding/convolution, pole-safe ERP projection, and Z-buffer operators.

Engineering invariants:
- P0-1: ``safe_atan2`` masks ``a^2 + b^2 >= 1e-10`` BEFORE ``torch.atan2``, guaranteeing finite backward
  gradients at exact camera poles ``(0, +-rho, 0)`` on CPU and CUDA.
- bf16-safe circular padding: strictly uses ``torch.cat`` (ZERO ``F.pad(mode="replicate")``).
- FP32 ERP sampling: ``project_and_sample_erp`` executes coordinates and ``F.grid_sample`` under
  ``autocast(enabled=False)`` (CUDA ``grid_sampler_2d`` lacks bf16).
- P1-2: ``build_cyl_zbuf`` (computed once from dense 256x512 surface + 2 iterations of 3x3 circular
  min-pool) + ``query_occ_from_zbuf`` (validity-masked bilinear ``[zbuf * valid, valid]`` -> 0.00%
  ``1e4`` sentinel contamination).
- P1-4: Fully vectorized ``zbuffer_context_gt_to_mid`` (zero Python batch/view loops, zero ``.any()``
  GPU->CPU syncs, strictly consuming context views only).
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def polar_avg_rotation(R0: Tensor, R1: Tensor) -> Tensor:
    """Orthonormal polar mean of two rotation matrices ``[..., 3, 3]`` in FP32 with strict ``det = +1``.

    Returns exact ``R0`` per sample whenever ``max |R0 - R1| <= 1e-5`` (zero rounding drift even in mixed
    batches), and preserves ``det = +1`` even for antipodal 180-degree pairs.
    """
    squeeze = R0.ndim == 2
    with torch.cuda.amp.autocast(enabled=False):
        r0 = R0.float()
        r1 = R1.float()
        if squeeze:
            r0 = r0.unsqueeze(0)
            r1 = r1.unsqueeze(0)

        same = (r0 - r1).abs().amax(dim=(-2, -1)) <= 1e-5  # [B]
        m = 0.5 * (r0 + r1)
        u, _, vh = torch.linalg.svd(m)
        r_svd = torch.matmul(u, vh)
        det = torch.linalg.det(r_svd)
        flip = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
        d = torch.eye(3, device=r_svd.device, dtype=r_svd.dtype).unsqueeze(0).repeat(r_svd.shape[0], 1, 1)
        d[:, 2, 2] = flip
        r_svd = torch.matmul(torch.matmul(u, d), vh)

        out = torch.where(same.view(-1, 1, 1), r0, r_svd)
        return out.squeeze(0) if squeeze else out


def safe_atan2(y: Tensor, x: Tensor, eps: float = 1e-10) -> Tensor:
    """Pole-safe ``torch.atan2(y, x)`` with guaranteed finite gradients at ``(y, x) = (0, 0)``.

    Masks ``r2 = y*y + x*x >= eps`` BEFORE invoking ``torch.atan2`` so neither the forward value
    nor the backward derivative ever evaluates ``0 / 0 = NaN``.
    """
    r2 = y * y + x * x
    safe = r2 >= eps
    ys = torch.where(safe, y, torch.zeros_like(y))
    xs = torch.where(safe, x, torch.ones_like(x))
    return torch.atan2(ys, xs)


def _cat_circular_last_dim(x: Tensor, pad_w: int) -> Tensor:
    """Pad the last dimension circularly using ``torch.cat`` only (bf16-safe, handles ``pad_w > W``)."""
    if pad_w <= 0:
        return x
    rem = pad_w
    out = x
    while rem > 0:
        step = min(rem, out.shape[-1])
        out = torch.cat((out[..., -step:], out, out[..., :step]), dim=-1)
        rem -= step
    return out


def circular_pad_2d(x: Tensor, pad_h: int, pad_w: int) -> Tensor:
    """Pad ``[B, C, H, W]`` with circular wrap along W (THETA) and edge replicate along H (PHI); bf16-safe."""
    if pad_w > 0:
        x = _cat_circular_last_dim(x, pad_w)
    if pad_h > 0:
        top = x[..., :1, :].expand(*x.shape[:-2], pad_h, x.shape[-1])
        bot = x[..., -1:, :].expand(*x.shape[:-2], pad_h, x.shape[-1])
        x = torch.cat((top, x, bot), dim=-2)
    return x


def circular_pad_3d(x: Tensor, pad_r: int, pad_h: int, pad_w: int) -> Tensor:
    """Pad ``[B, C, R, H, W]`` with circular wrap along W (THETA) and edge replicate along H and R; bf16-safe."""
    if pad_w > 0:
        x = _cat_circular_last_dim(x, pad_w)
    if pad_h > 0:
        top = x[..., :1, :].expand(*x.shape[:-2], pad_h, x.shape[-1])
        bot = x[..., -1:, :].expand(*x.shape[:-2], pad_h, x.shape[-1])
        x = torch.cat((top, x, bot), dim=-2)
    if pad_r > 0:
        front = x[..., :1, :, :].expand(*x.shape[:-3], pad_r, x.shape[-2], x.shape[-1])
        back = x[..., -1:, :, :].expand(*x.shape[:-3], pad_r, x.shape[-2], x.shape[-1])
        x = torch.cat((front, x, back), dim=-3)
    return x


def circular_upsample_2d(x: Tensor, scale: int = 2) -> Tensor:
    """Bilinear upsample ``[B, C, H, W]`` with exact 360-degree horizontal wrap."""
    if scale == 1:
        return x
    _, _, h, w = x.shape
    x_pad = torch.cat((x[..., -1:], x, x[..., :1]), dim=-1)
    y = F.interpolate(x_pad, size=(h * scale, (w + 2) * scale), mode="bilinear", align_corners=False)
    return y[..., scale:-scale]


class CylConv2d(nn.Module):
    """2D cylindrical convolution (360-degree circular along W, edge replicate along H) + GroupNorm + GELU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, gn: int = 8, act: bool = True):
        super().__init__()
        self.pad = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=0, bias=(gn == 0))
        self.norm = nn.GroupNorm(min(gn, out_ch), out_ch) if gn > 0 else nn.Identity()
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if self.pad > 0:
            x = circular_pad_2d(x, self.pad, self.pad)
        return self.act(self.norm(self.conv(x)))


class CylConv3d(nn.Module):
    """3D cylindrical convolution (360-degree circular along W, edge replicate along R and H) + GroupNorm + GELU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, gn: int = 8, act: bool = True):
        super().__init__()
        self.pad = k // 2
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=stride, padding=0, bias=(gn == 0))
        self.norm = nn.GroupNorm(min(gn, out_ch), out_ch) if gn > 0 else nn.Identity()
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if self.pad > 0:
            x = circular_pad_3d(x, self.pad, self.pad, self.pad)
        return self.act(self.norm(self.conv(x)))


class CylResBlock3d(nn.Module):
    """Residual block built from two 3D cylindrical convolutions."""

    def __init__(self, ch: int, gn: int = 8):
        super().__init__()
        self.c1 = CylConv3d(ch, ch, k=3, stride=1, gn=gn, act=True)
        self.c2 = CylConv3d(ch, ch, k=3, stride=1, gn=gn, act=False)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.c2(self.c1(x)))


def build_unit_rays_mid(
    H: int,
    W: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pixel-center unit ray directions matching ``pano_gaussian`` ``point_to_equirect``.

    Returns:
        dirs:  ``[H, W, 3]`` unit ray directions.
        theta: ``[H, W]`` azimuth in ``(0, 2*pi)``.
        phi:   ``[H, W]`` elevation in ``(0, pi)``, 0 = ceiling ``-y``, pi = floor ``+y``.
    """
    u = (torch.arange(W, device=device, dtype=dtype) + 0.5) / float(W)
    v = (torch.arange(H, device=device, dtype=dtype) + 0.5) / float(H)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    theta = uu * (2.0 * math.pi)
    phi = vv * math.pi
    x = -torch.sin(phi) * torch.sin(theta)
    y = -torch.cos(phi)
    z = -torch.sin(phi) * torch.cos(theta)
    return torch.stack((x, y, z), dim=-1), theta, phi


def project_and_sample_erp(
    pts_mid: Tensor,
    T_mid2cam: Tensor,
    feat_maps: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Project 3D midpoint coordinates ``[B, N, 3]`` into V ERP views ``[B, V, C, Hf, Wf]`` with circular wrap.

    Runs coordinate math and ``F.grid_sample`` strictly in FP32 (``autocast(enabled=False)``) using
    pole-safe ``safe_atan2`` so backward gradients are finite even at exact poles ``(0, +-rho, 0)``.

    Returns:
        sampled: ``[B, V, C, N]`` sampled features in ``feat_maps.dtype``.
        d_cam:   ``[B, V, N]`` FP32 radial distances from each camera.
        dir_mid: ``[B, V, N, 3]`` FP32 unit ray directions in midpoint frame (camera -> point).
    """
    b, n, _ = pts_mid.shape
    _, v, c, hf, wf = feat_maps.shape

    with torch.cuda.amp.autocast(enabled=False):
        p = pts_mid.float()
        r = T_mid2cam[..., :3, :3].float()
        t = T_mid2cam[..., :3, 3].float()

        p_cam = torch.einsum("bvij,bnj->bvni", r, p) + t.unsqueeze(2)
        x, y, z = p_cam[..., 0], p_cam[..., 1], p_cam[..., 2]
        d_cam = torch.sqrt((x * x + y * y + z * z).clamp(min=1e-8))
        xz = torch.sqrt((x * x + z * z).clamp(min=1e-12))

        u = ((safe_atan2(x, z) + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
        v_coord = (safe_atan2(y, xz) + 0.5 * math.pi) / math.pi

        x_grid = 2.0 * (u * float(wf) + 1.0) / float(wf + 2) - 1.0
        y_grid = 2.0 * v_coord - 1.0
        grid = torch.stack((x_grid, y_grid), dim=-1).reshape(b * v, 1, n, 2)

        u_cam = p_cam / d_cam.unsqueeze(-1).clamp(min=1e-6)
        dir_mid = torch.einsum("bvji,bvnj->bvni", r, u_cam)

        f_flat = feat_maps.reshape(b * v, c, hf, wf).float()
        f_pad = torch.cat((f_flat[..., -1:], f_flat, f_flat[..., :1]), dim=-1)
        sampled = F.grid_sample(
            f_pad,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [B*V, C, 1, N]

    sampled = sampled.squeeze(2).view(b, v, c, n).to(dtype=feat_maps.dtype)
    return sampled, d_cam, dir_mid


def build_cyl_zbuf(
    pts_surf_mid: Tensor,
    T_mid2cam: Tensor,
    Hz: int = 128,
    Wz: int = 256,
    fill_iters: int = 2,
    sentinel: float = 1e4,
    return_raw: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Build per-view cylindrical Z-buffer ``[B, V, 1, Hz, Wz]`` once from dense surface points.

    Uses ``scatter_reduce_("amin")`` followed by ``fill_iters`` (default 2) iterations of
    3x3 circular min-pooling to close sparse projection holes without blurring valid foreground depths.
    When ``return_raw=True``, returns ``(zbuf_filled, zbuf_raw)`` where ``zbuf_raw`` is the pre-fill
    scatter buffer.
    """
    b, v = T_mid2cam.shape[:2]
    device = pts_surf_mid.device
    valid_thresh = 0.5 * sentinel

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        ps = pts_surf_mid.detach().float()
        r = T_mid2cam[..., :3, :3].float()
        t = T_mid2cam[..., :3, 3].float()

        ps_cam = torch.einsum("bvij,bnj->bvni", r, ps) + t.unsqueeze(2)
        xs, ys, zs = ps_cam[..., 0], ps_cam[..., 1], ps_cam[..., 2]
        ds = torch.sqrt((xs * xs + ys * ys + zs * zs).clamp(min=1e-6))
        xzs = torch.sqrt((xs * xs + zs * zs).clamp(min=1e-12))

        us = ((safe_atan2(xs, zs) + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
        vs = (safe_atan2(ys, xzs) + 0.5 * math.pi) / math.pi
        ui = (us * Wz).long().clamp(0, Wz - 1)
        vi = (vs * Hz).long().clamp(0, Hz - 1)
        lin = vi * Wz + ui

        zbuf = torch.full((b * v, Hz * Wz), sentinel, device=device, dtype=torch.float32)
        zbuf.scatter_reduce_(1, lin.reshape(b * v, -1), ds.reshape(b * v, -1), reduce="amin", include_self=True)
        zbuf = zbuf.view(b * v, 1, Hz, Wz)
        zbuf_raw = zbuf.clone().view(b, v, 1, Hz, Wz) if return_raw else None

        for _ in range(int(fill_iters)):
            zb_pad = circular_pad_2d(zbuf, 1, 1)
            zb_min = -F.max_pool2d(-zb_pad, kernel_size=3, stride=1, padding=0)
            zbuf = torch.where(zbuf < valid_thresh, zbuf, zb_min)

        zbuf_filled = zbuf.view(b, v, 1, Hz, Wz)
        if return_raw:
            return zbuf_filled, zbuf_raw
        return zbuf_filled


def query_occ_from_zbuf(
    pts_query_mid: Tensor,
    T_mid2cam: Tensor,
    zbuf: Tensor,
    valid_thresh: float = 5e3,
    weight_eps: float = 1e-4,
) -> Tuple[Tensor, Tensor]:
    """Query occlusion margins ``occ [B, V, Nq]`` and camera distances ``dq [B, V, Nq]`` from ``zbuf``.

    Uses validity-masked bilinear interpolation on ``[zbuf * valid, valid]`` so ``1e4`` hole sentinels
    never bleed into adjacent valid depths (0.00% sentinel contamination).
    """
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        zb_f = zbuf.float()
        valid = zb_f < valid_thresh
        zb_clean = torch.where(valid, zb_f, torch.zeros_like(zb_f))
        zb_pack = torch.cat((zb_clean, valid.float()), dim=2)  # [B, V, 2, Hz, Wz]

        samp, dq, _ = project_and_sample_erp(pts_query_mid.detach().float(), T_mid2cam, zb_pack)
        zb_num = samp[:, :, 0]
        zb_den = samp[:, :, 1]
        has_valid = zb_den > weight_eps
        zb_q = zb_num / zb_den.clamp(min=weight_eps)
        occ = torch.where(has_valid, (dq - zb_q) / dq.clamp(min=0.2), torch.zeros_like(dq)).clamp(-0.2, 1.0)
        return occ, dq


def zbuffer_context_gt_to_mid(
    depth_gt_ctx: Tensor,
    mask_gt_ctx: Tensor,
    c2w_ctx: Tensor,
    c_mid: Tensor,
    R_mid: Tensor,
    H_out: int,
    W_out: int,
    rho_min: float = 0.42,
    rho_max: float = 10.0,
    dirs: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Fully vectorized pose-agnostic midpoint radial GT depth Z-buffer from context views ONLY.

    Zero Python batch/view loops and zero ``.any()`` GPU->CPU synchronizations. Strictly consumes
    context-view GT depth/mask/poses (zero target-view depth leakage).

    Returns:
        zb:  ``[B, 1, H_out, W_out]`` FP32 radial depths in midpoint frame (``1.0`` where invalid).
        val: ``[B, 1, H_out, W_out]`` bool validity mask.
    """
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        d = depth_gt_ctx.float() if depth_gt_ctx.ndim == 4 else depth_gt_ctx[:, :, 0].float()
        m = mask_gt_ctx.bool() if mask_gt_ctx.ndim == 4 else mask_gt_ctx[:, :, 0].bool()
        b, v, h, w = d.shape
        device = d.device

        if dirs is None:
            dirs_hw, _, _ = build_unit_rays_mid(h, w, device=device, dtype=torch.float32)
        else:
            dirs_hw = dirs.to(device=device, dtype=torch.float32)
        dirs_flat = dirs_hw.reshape(-1, 3)  # [H*W, 3]

        valid_in = m & torch.isfinite(d) & (d > rho_min) & (d < rho_max)
        d_safe = torch.where(valid_in, d, torch.ones_like(d))

        c2w_f = c2w_ctx.float()
        rv = c2w_f[..., :3, :3]  # [B, V, 3, 3]
        tv = c2w_f[..., :3, 3]   # [B, V, 3]
        rm = R_mid.float()       # [B, 3, 3]
        tm = c_mid.float()       # [B, 3]

        # Fold R_mid^T @ R_v and R_mid^T @ (t_v - c_mid) before projecting rays.
        r_rel = torch.einsum("bki,bvkj->bvij", rm, rv)               # [B, V, 3, 3]
        t_rel = torch.einsum("bki,bvk->bvi", rm, tv - tm.unsqueeze(1))  # [B, V, 3]
        rd_m = torch.matmul(dirs_flat, r_rel.transpose(-1, -2))      # [B, V, H*W, 3]
        pm = (t_rel.unsqueeze(2) + rd_m * d_safe.reshape(b, v, -1, 1)).reshape(b, v * h * w, 3)

        rho = torch.sqrt((pm * pm).sum(dim=-1).clamp(min=1e-8))
        valid_flat = valid_in.reshape(b, v * h * w) & (rho > rho_min) & (rho < rho_max)

        xz = torch.sqrt((pm[..., 0] * pm[..., 0] + pm[..., 2] * pm[..., 2]).clamp(min=1e-12))
        u = ((safe_atan2(pm[..., 0], pm[..., 2]) + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
        v_coord = (safe_atan2(pm[..., 1], xz) + 0.5 * math.pi) / math.pi
        ui = (u * W_out).long().clamp(0, W_out - 1)
        vi = (v_coord * H_out).long().clamp(0, H_out - 1)
        lin = vi * W_out + ui  # [B, V*H*W]

        sentinel = 1e6
        rho_scatter = torch.where(valid_flat, rho, torch.full_like(rho, sentinel))
        zb = torch.full((b, H_out * W_out), sentinel, device=device, dtype=torch.float32)
        zb.scatter_reduce_(1, lin, rho_scatter, reduce="amin", include_self=True)
        zb = zb.view(b, 1, H_out, W_out)

        val = (zb < 1e5) & (zb > rho_min) & (zb < rho_max)
        zb = torch.where(val, zb, torch.ones_like(zb))
        return zb, val
