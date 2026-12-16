"""0-GT Multi-View UniK3D Metric Scale Self-Calibration & Cross-View Stereo Consistency (v2).

Implements the empirically winning ``trim60_rgb_log_parab`` self-calibration from
``diag_unik3d_0gt.py`` strictly under ``torch.no_grad()`` + ``autocast(enabled=False)`` (FP32,
zero GT depth, zero ``F.pad``):
- Nearest downsample for ``depth_m`` / ``conf_m`` / validity mask; bilinear downsample for ``imgs``.
- Verified ``map_unik3d_confidence`` weighting (``c_norm = exp(-conf / tau)`` in ``[0, 1]``).
- Per-sample vectorized ``K=35`` scale scan (peak VRAM overhead ~12 MiB) with top-60% occlusion
  trimming on ``e_rgb + 0.5 * e_log`` and 3-point parabolic sub-grid refinement.
- Cross-view stereo consistency map ``w_cons = c_norm * exp(-(e_d + 1.0 * e_rgb) / 0.08)`` at
  ``s_cal``, bilinearly upsampled to full resolution and masked by ``valid_u``.
"""

import math
import numbers
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .cyl_ops import build_unit_rays_mid, project_and_sample_erp, safe_atan2
from .losses_vol import map_unik3d_confidence


def _pad_circular_x(x: Tensor) -> Tensor:
    """Circularly pad last dim (width) by 1 pixel on each side using ``torch.cat`` only."""
    return torch.cat((x[..., -1:], x, x[..., :1]), dim=-1)


def _project_rays_to_erp(pts: Tensor, h: int, w: int) -> Tuple[Tensor, Tensor]:
    """Project 3D camera-frame points ``[..., 3]`` to circular-padded ERP grid ``[..., 2]`` and range."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    xz = torch.sqrt((x * x + z * z).clamp(min=1e-12))
    d = torch.sqrt((x * x + y * y + z * z).clamp(min=1e-12))
    u = ((safe_atan2(x, z) + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
    v = (safe_atan2(y, xz) + 0.5 * math.pi) / math.pi
    gx = 2.0 * (u * float(w) + 1.0) / float(w + 2) - 1.0
    gy = (2.0 * v - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.stack((gx, gy), dim=-1), d


def _normalize_5d(t: Tensor, name: str, exp_bvhw: Tuple[int, int, int, int]) -> Tensor:
    if t.ndim == 4:
        out = t.unsqueeze(2)
    elif t.ndim == 5 and t.shape[2] == 1:
        out = t
    else:
        raise ValueError(f"{name} must be [B, V, 1, H, W] or [B, V, H, W], got {tuple(t.shape)}")
    b, v, h, w = exp_bvhw
    if (int(out.shape[0]), int(out.shape[1]), int(out.shape[3]), int(out.shape[4])) != (b, v, h, w):
        raise ValueError(f"{name} shape {tuple(t.shape)} mismatches imgs {(b, v, 3, h, w)}")
    return out.float()


def _normalize_conf_5d(conf_m: Optional[Tensor], name: str, exp_bvhw: Tuple[int, int, int, int]) -> Optional[Tensor]:
    if conf_m is None:
        return None
    if conf_m.ndim in (4, 5) and (int(conf_m.shape[-2]), int(conf_m.shape[-1])) != (exp_bvhw[2], exp_bvhw[3]):
        return None
    return _normalize_5d(conf_m, name, exp_bvhw)


def _check_w_cons_floor(w_cons_floor: float) -> float:
    if (
        isinstance(w_cons_floor, bool)
        or not isinstance(w_cons_floor, numbers.Real)
        or not math.isfinite(float(w_cons_floor))
        or not (0.0 <= float(w_cons_floor) <= 1.0)
    ):
        raise ValueError(f"w_cons_floor must be finite in [0.0, 1.0], got {w_cons_floor!r}")
    return float(w_cons_floor)


def _check_nonneg_float(name: str, val: float) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, numbers.Real)
        or not math.isfinite(float(val))
        or float(val) < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return float(val)


@torch.no_grad()
def calibrate_unik3d_scale_v2(
    imgs: Tensor,
    c2ws: Tensor,
    depth_m: Optional[Tensor],
    conf_m: Optional[Tensor],
    *,
    s_min: float = 0.50,
    s_max: float = 1.35,
    n_scales: int = 35,
    hw: Tuple[int, int] = (64, 128),
    trim_frac: float = 0.60,
    conf_tau: float = 0.02,
    min_baseline: float = 0.03,
    log_space: bool = False,
    d_max: float = 12.0,
    w_cons_floor: float = 0.0,
    compute_w_cons: bool = True,
    min_cost_margin: float = 0.001,
    min_rel_margin: float = 0.03,
) -> Tuple[Tensor, Tensor, Tensor]:
    """0-GT multi-view scale self-calibration & stereo consistency weighting (FP32, ``no_grad``).

    Args:
        d_max: Upper validity bound filtering **pre-calibration** raw UniK3D depth ``depth_m``
            (applied before multiplying by candidate scales ``s``).
        min_cost_margin: Minimum absolute cost-curve prominence ``c_med - c_min`` required for
            both the combined (``e_rgb + 0.5 * e_log``) and photometric (``e_rgb``) curves.
            Samples with flat/textureless curves are rejected (``has_cal=False, s_cal=1.0``).
        min_rel_margin: Minimum relative cost-curve prominence ``(c_med - c_min) / max(c_med, 1e-4)``
            required across ``>= 3`` finite candidate scales (set both margins to ``0.0`` to disable).

    Returns:
        s_cal:   ``[B, 1]`` FP32 per-sample calibrated metric scale factor (``1.0`` on fallback).
        w_cons:  ``[B, V, 1, H, W]`` FP32 stereo-consistency confidence weights in ``[0, 1]``.
        has_cal: ``[B]`` bool indicating whether each sample was successfully calibrated.
    """
    if imgs.ndim != 5 or imgs.shape[2] != 3:
        raise ValueError(f"Expected imgs [B, V, 3, H, W], got {tuple(imgs.shape)}")
    b, v, _, h_full, w_full = (int(x) for x in imgs.shape)
    if c2ws.ndim != 4 or tuple(c2ws.shape) != (b, v, 4, 4):
        raise ValueError(f"Expected c2ws {(b, v, 4, 4)}, got {tuple(c2ws.shape)}")
    if n_scales < 2 or not (0.0 < float(s_min) < float(s_max)):
        raise ValueError(f"Invalid scale scan config: s_min={s_min}, s_max={s_max}, n_scales={n_scales}")
    if not (0.0 < float(trim_frac) <= 1.0):
        raise ValueError(f"trim_frac must be in (0, 1], got {trim_frac}")
    if not (float(d_max) > 0.1):
        raise ValueError(f"d_max must be > 0.1, got {d_max}")
    w_floor = _check_w_cons_floor(w_cons_floor)
    min_c_margin = _check_nonneg_float("min_cost_margin", min_cost_margin)
    min_r_margin = _check_nonneg_float("min_rel_margin", min_rel_margin)
    check_margin = (min_c_margin > 0.0) or (min_r_margin > 0.0)

    device = imgs.device
    with torch.cuda.amp.autocast(enabled=False):
        s_cal = torch.ones((b, 1), device=device, dtype=torch.float32)
        has_cal = torch.zeros((b,), device=device, dtype=torch.bool)
        if depth_m is None:
            w_ones = torch.ones((b, v, 1, h_full, w_full), device=device, dtype=torch.float32)
            return s_cal, w_ones, has_cal

        dm_full = _normalize_5d(depth_m, "depth_m", (b, v, h_full, w_full))
        cm_full = _normalize_conf_5d(conf_m, "conf_m", (b, v, h_full, w_full))
        valid_full, c_norm_full = map_unik3d_confidence(dm_full, cm_full, conf_tau=conf_tau)
        w_cons = c_norm_full.clone()

        if v < 2:
            return s_cal, w_cons, has_cal

        h_low, w_low = int(hw[0]), int(hw[1])
        imgs_f = imgs.float().clamp(0.0, 1.0)
        d_cap = max(50.0, float(d_max))
        dm_clean = torch.where(valid_full, dm_full.clamp(min=0.1, max=d_cap), torch.zeros_like(dm_full))
        if (h_full, w_full) == (h_low, w_low):
            imgs_s, dm_s, cn_s, val_s = imgs_f, dm_clean, c_norm_full, valid_full
        else:
            imgs_s = F.interpolate(
                imgs_f.reshape(b * v, 3, h_full, w_full), size=(h_low, w_low), mode="bilinear", align_corners=False
            ).view(b, v, 3, h_low, w_low)
            dm_s = F.interpolate(dm_clean.reshape(b * v, 1, h_full, w_full), size=(h_low, w_low), mode="nearest").view(
                b, v, 1, h_low, w_low
            )
            cn_s = F.interpolate(
                c_norm_full.reshape(b * v, 1, h_full, w_full), size=(h_low, w_low), mode="nearest"
            ).view(b, v, 1, h_low, w_low)
            val_s = (
                F.interpolate(
                    valid_full.float().reshape(b * v, 1, h_full, w_full), size=(h_low, w_low), mode="nearest"
                ).view(b, v, 1, h_low, w_low)
                > 0.5
            )

        dirs_low, _, phi_low = build_unit_rays_mid(h_low, w_low, device=device, dtype=torch.float32)
        sin_phi_low = torch.sin(phi_low).clamp(min=1e-3)
        if log_space:
            log_min, log_max = math.log(float(s_min)), math.log(float(s_max))
            log_grid = torch.linspace(log_min, log_max, int(n_scales), device=device, dtype=torch.float32)
            s_grid = torch.exp(log_grid)
            k_cnt = int(s_grid.shape[0])
            step_s = float((log_max - log_min) / float(k_cnt - 1))
        else:
            log_grid = None
            s_grid = torch.linspace(float(s_min), float(s_max), int(n_scales), device=device, dtype=torch.float32)
            k_cnt = int(s_grid.shape[0])
            step_s = float((s_max - s_min) / float(k_cnt - 1))
        base_pairs = [(0, 1), (1, 0)] if v == 2 else [(i, (i + 1) % v) for i in range(v)] + [((i + 1) % v, i) for i in range(v)]
        c2ws_f = c2ws.float()
        d_lim = float(d_max)

        for bi in range(b):
            c2w_b = c2ws_f[bi]  # [V, 4, 4]
            if not torch.isfinite(c2w_b).all():
                continue
            t_b = c2w_b[:, :3, 3]
            dist_mat = (t_b.unsqueeze(1) - t_b.unsqueeze(0)).norm(dim=-1).cpu()
            valid_pairs = [(src, dst) for (src, dst) in base_pairs if float(dist_mat[src, dst].item()) >= float(min_baseline)]
            if not valid_pairs:
                continue

            # Stack [rgb(3), depth(1), c_norm(1), valid(1)] -> [V, 6, h_low, w_low+2]
            tgt_pack = _pad_circular_x(
                torch.cat((imgs_s[bi], dm_s[bi], cn_s[bi], val_s[bi].float()), dim=1)
            )

            pair_cache = []
            err_list, rgb_list, w_list, valid_list = [], [], [], []
            for src, dst in valid_pairs:
                r_src, t_src = c2w_b[src, :3, :3], c2w_b[src, :3, 3]
                r_dst, t_dst = c2w_b[dst, :3, :3], c2w_b[dst, :3, 3]
                r_rel = r_dst.t() @ r_src
                t_rel = r_dst.t() @ (t_src - t_dst)

                d_src = dm_s[bi, src, 0]
                c_src = cn_s[bi, src, 0]
                v_src = val_s[bi, src, 0]
                rgb_src = imgs_s[bi, src]

                dirs_rot = torch.einsum("ij,hwj->hwi", r_rel, dirs_low) * d_src.unsqueeze(-1)
                if compute_w_cons:
                    pair_cache.append((src, dst, dirs_rot, t_rel, d_src, v_src, rgb_src))

                pts_dst = s_grid.view(k_cnt, 1, 1, 1) * dirs_rot.unsqueeze(0) + t_rel.view(1, 1, 1, 3)
                grid, d_proj = _project_rays_to_erp(pts_dst, h_low, w_low)

                samp = F.grid_sample(
                    tgt_pack[dst : dst + 1].expand(k_cnt, -1, -1, -1),
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                rgb_dst = samp[:, :3]
                v_dst = samp[:, 5]
                d_dst = samp[:, 3] / v_dst.clamp(min=0.5)
                c_dst = samp[:, 4] / v_dst.clamp(min=0.5)

                d_dst_s = s_grid.view(k_cnt, 1, 1) * d_dst
                e_rgb = (rgb_src.unsqueeze(0) - rgb_dst).abs().mean(dim=1)
                e_log = (torch.log(d_proj.clamp(min=1e-3)) - torch.log(d_dst_s.clamp(min=1e-3))).abs()
                comb_log = e_rgb + 0.5 * e_log

                w_pix = (c_src.unsqueeze(0).clamp(min=1e-3) * c_dst.clamp(min=1e-3)).sqrt() * sin_phi_low.unsqueeze(0)
                v_pair = (
                    v_src.unsqueeze(0)
                    & (v_dst > 0.9)
                    & (d_src.unsqueeze(0) > 0.1)
                    & (d_dst > 0.1)
                    & (d_proj > 0.1)
                )
                if d_lim != 12.0 or log_space:
                    v_pair = v_pair & (d_src.unsqueeze(0) < d_lim) & (d_dst < d_lim)

                err_list.append(comb_log.reshape(k_cnt, -1))
                if check_margin:
                    rgb_list.append(e_rgb.reshape(k_cnt, -1))
                w_list.append(torch.where(v_pair, w_pix, torch.zeros_like(w_pix)).reshape(k_cnt, -1))
                valid_list.append(v_pair.reshape(k_cnt, -1))

            err_all = torch.cat(err_list, dim=1)
            w_eff = torch.cat(w_list, dim=1)
            valid_all = torch.cat(valid_list, dim=1)

            n_valid_k = valid_all.sum(dim=1)
            max_valid = int(n_valid_k.max().item())
            if max_valid < 16:
                continue

            k_keep = max(
                1,
                min(int(round(err_all.shape[1] * float(trim_frac))), max(1, int(round(max_valid * float(trim_frac))))),
            )
            err_masked = torch.where(valid_all, err_all, torch.full_like(err_all, 1e6))
            vals, idx_top = torch.topk(err_masked, k=k_keep, dim=1, largest=False, sorted=False)
            ws = torch.gather(w_eff, 1, idx_top)
            ws_sum = ws.sum(dim=1)
            costs = torch.where(
                (n_valid_k >= 16) & (ws_sum > 1e-6),
                (vals * ws).sum(dim=1) / ws_sum.clamp(min=1e-6),
                torch.full_like(ws_sum, 1e6),
            )

            costs_cpu = costs.cpu()
            idx_min = int(torch.argmin(costs_cpu).item())
            c_min = float(costs_cpu[idx_min].item())
            if not math.isfinite(c_min) or c_min >= 1e5:
                continue
            if check_margin:
                finite_costs = costs_cpu[torch.isfinite(costs_cpu) & (costs_cpu < 1e5)]
                if int(finite_costs.numel()) < 3:
                    continue
                c_med = float(torch.median(finite_costs).item())
                c_margin = c_med - c_min
                if c_margin < min_c_margin or (c_margin / max(c_med, 1e-4)) < min_r_margin:
                    continue
                # Verify photometric identifiability (blocks textureless/flat-RGB monotone e_log drift to s_max)
                rgb_all = torch.cat(rgb_list, dim=1)
                rgb_masked = torch.where(valid_all, rgb_all, torch.full_like(rgb_all, 1e6))
                r_vals, r_idx = torch.topk(rgb_masked, k=k_keep, dim=1, largest=False, sorted=False)
                r_ws = torch.gather(w_eff, 1, r_idx)
                r_ws_sum = r_ws.sum(dim=1)
                r_costs_cpu = torch.where(
                    (n_valid_k >= 16) & (r_ws_sum > 1e-6),
                    (r_vals * r_ws).sum(dim=1) / r_ws_sum.clamp(min=1e-6),
                    torch.full_like(r_ws_sum, 1e6),
                ).cpu()
                r_fin = r_costs_cpu[torch.isfinite(r_costs_cpu) & (r_costs_cpu < 1e5)]
                if int(r_fin.numel()) < 3:
                    continue
                r_min = float(r_fin.min().item())
                r_med = float(torch.median(r_fin).item())
                r_margin = r_med - r_min
                if r_margin < min_c_margin or (r_margin / max(r_med, 1e-4)) < min_r_margin:
                    continue

            delta = 0.0
            if 0 < idx_min < k_cnt - 1:
                y0, y1, y2 = float(costs_cpu[idx_min - 1].item()), c_min, float(costs_cpu[idx_min + 1].item())
                if math.isfinite(y0) and math.isfinite(y2) and y0 < 1e5 and y2 < 1e5:
                    denom = y0 - 2.0 * y1 + y2
                    if denom > 1e-12:
                        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            if log_space and log_grid is not None:
                s_best = math.exp(float(log_grid[idx_min].item()) + delta * step_s)
            else:
                s_best = float(s_grid[idx_min].item()) + delta * step_s
            s_best = max(float(s_min), min(float(s_max), s_best))

            s_cal[bi, 0] = s_best
            has_cal[bi] = True

            if not compute_w_cons:
                continue

            # Cross-view stereo consistency map at s_cal: c_norm * exp(-(e_d + 1.0 * e_rgb) / 0.08)
            cons_low = torch.zeros((v, 1, h_low, w_low), device=device, dtype=torch.float32)
            has_src_pair = [False] * v
            for src, dst, dirs_rot, t_rel, d_src, v_src, rgb_src in pair_cache:
                has_src_pair[src] = True
                pts_dst = s_best * dirs_rot + t_rel.view(1, 1, 3)
                grid, d_proj = _project_rays_to_erp(pts_dst.unsqueeze(0), h_low, w_low)
                samp = F.grid_sample(
                    tgt_pack[dst : dst + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
                )[0]
                rgb_dst = samp[:3]
                v_dst = samp[5]
                d_dst = samp[3] / v_dst.clamp(min=0.5)
                d_dst_s = s_best * d_dst
                e_rgb = (rgb_src - rgb_dst).abs().mean(dim=0)
                e_d = (d_proj[0] - d_dst_s).abs() / (d_proj[0] + d_dst_s + 1e-6)
                v_pair = v_src & (v_dst > 0.9) & (d_src > 0.1) & (d_dst > 0.1) & (d_proj[0] > 0.1)
                if d_lim != 12.0 or log_space:
                    v_pair = v_pair & (d_src < d_lim) & (d_dst < d_lim)
                cons_p = torch.where(v_pair, torch.exp(-(e_d + 1.0 * e_rgb) / 0.08), torch.zeros_like(e_d))
                cons_low[src, 0] = torch.maximum(cons_low[src, 0], cons_p)

            for vi in range(v):
                if not has_src_pair[vi]:
                    cons_low[vi].fill_(1.0)

            if (h_full, w_full) == (h_low, w_low):
                cons_up = cons_low
            else:
                cons_up = F.interpolate(cons_low, size=(h_full, w_full), mode="bilinear", align_corners=False)
            cons_c = cons_up.clamp(0.0, 1.0)
            cons_eff = w_floor + (1.0 - w_floor) * cons_c if w_floor > 0.0 else cons_c
            w_cons[bi] = torch.where(
                valid_full[bi], c_norm_full[bi] * cons_eff, torch.zeros_like(c_norm_full[bi])
            )

        return s_cal, w_cons, has_cal


@torch.no_grad()
def calibrate_unik3d_scale_v1_train(
    ctx_img: Tensor,
    ctx_c2w: Tensor,
    ctx_depth_m: Optional[Tensor],
    ctx_conf_m: Optional[Tensor],
    tgt_imgs: Optional[Tensor],
    tgt_c2ws: Optional[Tensor],
    *,
    s_min: float = 0.50,
    s_max: float = 1.35,
    n_scales: int = 35,
    hw: Tuple[int, int] = (64, 128),
    trim_frac: float = 0.60,
    conf_tau: float = 0.02,
    min_baseline: float = 0.03,
    log_space: bool = False,
    d_max: float = 12.0,
    w_cons_floor: float = 0.0,
    compute_w_cons: bool = True,
    min_cost_margin: float = 0.001,
    min_rel_margin: float = 0.03,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Train-only 0-GT single-view (V=1) UniK3D scale calibration using novel target RGB/poses (FP32, ``no_grad``).

    Strictly consumes ONLY context RGB/pose/UniK3D and training novel target RGB/poses (ZERO GT depth, ZERO ``F.pad``).
    NEVER call at validation or test time.

    Args:
        d_max: Upper validity bound filtering **pre-calibration** raw UniK3D context depth ``ctx_depth_m``
            (applied before multiplying by candidate scales ``s``).
        min_cost_margin: Minimum absolute photometric cost prominence ``c_med - c_min`` required across
            ``>= 3`` finite candidate scales; flat/textureless curves return ``has_cal=False, s_train=1.0``.
        min_rel_margin: Minimum relative prominence ``(c_med - c_min) / max(c_med, 1e-4)`` (set both to ``0.0``
            to disable).

    Returns:
        s_train: ``[B, 1]`` FP32 per-sample calibrated metric scale factor (``1.0`` on fallback).
        w_cons:  ``[B, 1, 1, H, W]`` FP32 photometric consistency confidence weights in ``[0, 1]``.
        has_cal: ``[B]`` bool indicating whether each sample was successfully calibrated.
    """
    if ctx_img.ndim != 5 or ctx_img.shape[1] != 1 or ctx_img.shape[2] != 3:
        raise ValueError(f"Expected ctx_img [B, 1, 3, H, W], got {tuple(ctx_img.shape)}")
    b, _, _, h_full, w_full = (int(x) for x in ctx_img.shape)
    if ctx_c2w.ndim != 4 or tuple(ctx_c2w.shape) != (b, 1, 4, 4):
        raise ValueError(f"Expected ctx_c2w {(b, 1, 4, 4)}, got {tuple(ctx_c2w.shape)}")
    if n_scales < 2 or not (0.0 < float(s_min) < float(s_max)):
        raise ValueError(f"Invalid scale scan config: s_min={s_min}, s_max={s_max}, n_scales={n_scales}")
    if not (0.0 < float(trim_frac) <= 1.0):
        raise ValueError(f"trim_frac must be in (0, 1], got {trim_frac}")
    if not (float(d_max) > 0.1):
        raise ValueError(f"d_max must be > 0.1, got {d_max}")
    w_floor = _check_w_cons_floor(w_cons_floor)
    min_c_margin = _check_nonneg_float("min_cost_margin", min_cost_margin)
    min_r_margin = _check_nonneg_float("min_rel_margin", min_rel_margin)
    check_margin = (min_c_margin > 0.0) or (min_r_margin > 0.0)

    device = ctx_img.device
    with torch.cuda.amp.autocast(enabled=False):
        s_train = torch.ones((b, 1), device=device, dtype=torch.float32)
        has_cal = torch.zeros((b,), device=device, dtype=torch.bool)
        if ctx_depth_m is None:
            w_ones = torch.ones((b, 1, 1, h_full, w_full), device=device, dtype=torch.float32)
            return s_train, w_ones, has_cal

        dm_full = _normalize_5d(ctx_depth_m, "ctx_depth_m", (b, 1, h_full, w_full))
        cm_full = _normalize_conf_5d(ctx_conf_m, "ctx_conf_m", (b, 1, h_full, w_full))
        valid_full, c_norm_full = map_unik3d_confidence(dm_full, cm_full, conf_tau=conf_tau)
        w_cons = c_norm_full.clone()

        if tgt_imgs is None or tgt_c2ws is None or int(tgt_imgs.shape[1]) < 1:
            return s_train, w_cons, has_cal
        if tgt_imgs.ndim != 5 or int(tgt_imgs.shape[0]) != b or int(tgt_imgs.shape[2]) != 3:
            raise ValueError(f"Expected tgt_imgs [B, V_nov, 3, H, W], got {tuple(tgt_imgs.shape)}")
        v_nov, h_tgt, w_tgt = int(tgt_imgs.shape[1]), int(tgt_imgs.shape[3]), int(tgt_imgs.shape[4])
        if tgt_c2ws.ndim != 4 or tuple(tgt_c2ws.shape) != (b, v_nov, 4, 4):
            raise ValueError(f"Expected tgt_c2ws {(b, v_nov, 4, 4)}, got {tuple(tgt_c2ws.shape)}")

        h_low, w_low = int(hw[0]), int(hw[1])
        n_pix = h_low * w_low
        ctx_f = ctx_img.float().clamp(0.0, 1.0)
        tgt_f = tgt_imgs.float().clamp(0.0, 1.0)
        if (h_full, w_full) == (h_low, w_low):
            ctx_s, dm_s, cm_s = ctx_f, dm_full, cm_full
        else:
            ctx_s = F.interpolate(
                ctx_f.reshape(b, 3, h_full, w_full), size=(h_low, w_low), mode="bilinear", align_corners=False
            ).view(b, 1, 3, h_low, w_low)
            dm_s = F.interpolate(dm_full.reshape(b, 1, h_full, w_full), size=(h_low, w_low), mode="nearest").view(
                b, 1, 1, h_low, w_low
            )
            cm_s = (
                F.interpolate(cm_full.reshape(b, 1, h_full, w_full), size=(h_low, w_low), mode="nearest").view(
                    b, 1, 1, h_low, w_low
                )
                if cm_full is not None
                else None
            )
        if (h_tgt, w_tgt) == (h_low, w_low):
            tgt_s = tgt_f
        else:
            tgt_s = F.interpolate(
                tgt_f.reshape(b * v_nov, 3, h_tgt, w_tgt), size=(h_low, w_low), mode="bilinear", align_corners=False
            ).view(b, v_nov, 3, h_low, w_low)

        valid_u, c_u = map_unik3d_confidence(dm_s, cm_s, conf_tau=conf_tau)
        d_lim = float(d_max)
        d_cap = max(50.0, d_lim)
        dm_s_clean = torch.where(valid_u, dm_s.clamp(min=0.1, max=d_cap), torch.zeros_like(dm_s))

        dirs_low, _, phi_low = build_unit_rays_mid(h_low, w_low, device=device, dtype=torch.float32)
        sin_phi_flat = torch.sin(phi_low).clamp(min=1e-3).reshape(1, n_pix)
        if log_space:
            log_min, log_max = math.log(float(s_min)), math.log(float(s_max))
            log_grid = torch.linspace(log_min, log_max, int(n_scales), device=device, dtype=torch.float32)
            s_grid = torch.exp(log_grid)
            k_cnt = int(s_grid.shape[0])
            step_s = float((log_max - log_min) / float(k_cnt - 1))
        else:
            log_grid = None
            s_grid = torch.linspace(float(s_min), float(s_max), int(n_scales), device=device, dtype=torch.float32)
            k_cnt = int(s_grid.shape[0])
            step_s = float((s_max - s_min) / float(k_cnt - 1))
        ctx_c2w_f = ctx_c2w.float()
        tgt_c2w_f = tgt_c2ws.float()

        for bi in range(b):
            c2w_ctx_b = ctx_c2w_f[bi, 0]
            if not torch.isfinite(c2w_ctx_b).all():
                continue
            r_ctx, t_ctx = c2w_ctx_b[:3, :3], c2w_ctx_b[:3, 3]
            d_src = dm_s_clean[bi, 0, 0]
            v_src = valid_u[bi, 0, 0] & (d_src > 0.1) & (d_src < d_lim)
            v_src_flat = v_src.reshape(n_pix)
            if int(v_src_flat.sum().item()) < 16:
                continue

            c_src_flat = c_u[bi, 0, 0].reshape(1, n_pix).clamp(min=1e-3)
            w_pix_base = c_src_flat * sin_phi_flat  # [1, N]
            rgb_src_flat = ctx_s[bi, 0].reshape(1, 3, n_pix)
            pts_base = (dirs_low * d_src.unsqueeze(-1)).reshape(1, n_pix, 3)
            pts_k = s_grid.view(k_cnt, 1, 1) * pts_base  # [K, N, 3]

            valid_tgts = []
            err_list, w_list, valid_list = [], [], []
            for vi in range(v_nov):
                c2w_tgt_v = tgt_c2w_f[bi, vi]
                if not torch.isfinite(c2w_tgt_v).all():
                    continue
                r_tgt, t_tgt = c2w_tgt_v[:3, :3], c2w_tgt_v[:3, 3]
                if float((t_tgt - t_ctx).norm().item()) < float(min_baseline):
                    continue
                t_ctx2tgt = torch.eye(4, device=device, dtype=torch.float32)
                t_ctx2tgt[:3, :3] = r_tgt.t() @ r_ctx
                t_ctx2tgt[:3, 3] = r_tgt.t() @ (t_ctx - t_tgt)
                valid_tgts.append((vi, t_ctx2tgt))

                samp_rgb, d_proj, _ = project_and_sample_erp(
                    pts_k,
                    t_ctx2tgt.view(1, 1, 4, 4).expand(k_cnt, 1, 4, 4).contiguous(),
                    tgt_s[bi, vi : vi + 1].unsqueeze(0).expand(k_cnt, 1, 3, h_low, w_low).contiguous(),
                )
                rgb_e = (rgb_src_flat - samp_rgb[:, 0]).abs().mean(dim=1)  # [K, N]
                v_pair = v_src_flat.unsqueeze(0) & (d_proj[:, 0] > 0.25)
                err_list.append(rgb_e)
                w_list.append(torch.where(v_pair, w_pix_base.expand(k_cnt, -1), torch.zeros_like(rgb_e)))
                valid_list.append(v_pair)

            if not valid_tgts:
                continue

            err_all = torch.cat(err_list, dim=1)
            w_eff = torch.cat(w_list, dim=1)
            valid_all = torch.cat(valid_list, dim=1)

            n_valid_k = valid_all.sum(dim=1)
            max_valid = int(n_valid_k.max().item())
            if max_valid < 16:
                continue

            k_keep = max(
                1,
                min(int(round(err_all.shape[1] * float(trim_frac))), max(1, int(round(max_valid * float(trim_frac))))),
            )
            err_masked = torch.where(valid_all, err_all, torch.full_like(err_all, 1e6))
            vals, idx_top = torch.topk(err_masked, k=k_keep, dim=1, largest=False, sorted=False)
            ws = torch.gather(w_eff, 1, idx_top)
            ws_sum = ws.sum(dim=1)
            costs = torch.where(
                (n_valid_k >= 16) & (ws_sum > 1e-6),
                (vals * ws).sum(dim=1) / ws_sum.clamp(min=1e-6),
                torch.full_like(ws_sum, 1e6),
            )

            costs_cpu = costs.cpu()
            idx_min = int(torch.argmin(costs_cpu).item())
            c_min = float(costs_cpu[idx_min].item())
            if not math.isfinite(c_min) or c_min >= 1e5:
                continue
            if check_margin:
                finite_costs = costs_cpu[torch.isfinite(costs_cpu) & (costs_cpu < 1e5)]
                if int(finite_costs.numel()) < 3:
                    continue
                c_med = float(torch.median(finite_costs).item())
                c_margin = c_med - c_min
                if c_margin < min_c_margin or (c_margin / max(c_med, 1e-4)) < min_r_margin:
                    continue

            delta = 0.0
            if 0 < idx_min < k_cnt - 1:
                y0, y1, y2 = float(costs_cpu[idx_min - 1].item()), c_min, float(costs_cpu[idx_min + 1].item())
                if math.isfinite(y0) and math.isfinite(y2) and y0 < 1e5 and y2 < 1e5:
                    denom = y0 - 2.0 * y1 + y2
                    if denom > 1e-12:
                        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            if log_space and log_grid is not None:
                s_best = math.exp(float(log_grid[idx_min].item()) + delta * step_s)
            else:
                s_best = float(s_grid[idx_min].item()) + delta * step_s
            s_best = max(float(s_min), min(float(s_max), s_best))

            s_train[bi, 0] = s_best
            has_cal[bi] = True

            if not compute_w_cons:
                continue

            # Per-pixel best (minimum across valid target views) photometric consistency at s_train[bi]
            pts_best = s_best * pts_base  # [1, N, 3]
            min_rgb_e = torch.full((n_pix,), 1e6, device=device, dtype=torch.float32)
            any_valid = torch.zeros((n_pix,), device=device, dtype=torch.bool)
            for vi, t_ctx2tgt in valid_tgts:
                samp_rgb, d_proj, _ = project_and_sample_erp(
                    pts_best,
                    t_ctx2tgt.view(1, 1, 4, 4),
                    tgt_s[bi, vi : vi + 1].unsqueeze(0),
                )
                e_rgb = (rgb_src_flat[0] - samp_rgb[0, 0]).abs().mean(dim=0)
                v_p = v_src_flat & (d_proj[0, 0] > 0.25)
                min_rgb_e = torch.where(v_p, torch.minimum(min_rgb_e, e_rgb), min_rgb_e)
                any_valid = any_valid | v_p

            cons_low = torch.where(
                any_valid, torch.exp(-min_rgb_e / 0.08), torch.zeros_like(min_rgb_e)
            ).view(1, 1, h_low, w_low)
            if (h_full, w_full) == (h_low, w_low):
                cons_up = cons_low
            else:
                cons_up = F.interpolate(cons_low, size=(h_full, w_full), mode="bilinear", align_corners=False)
            cons_c = cons_up.clamp(0.0, 1.0)
            cons_eff = w_floor + (1.0 - w_floor) * cons_c if w_floor > 0.0 else cons_c
            w_cons[bi] = torch.where(
                valid_full[bi], c_norm_full[bi] * cons_eff, torch.zeros_like(c_norm_full[bi])
            )

        return s_train, w_cons, has_cal
