"""FP32 equirectangular rendering losses (WS-L2, WS-LPIPS, WS-SSIM), decoupled 3D volume depth supervision,
and optional uniform context-view rendered log-depth supervision.

Key invariants:
- ``compute_ws_ssim_loss`` uses pure-PyTorch FP32 separable 11x11 Gaussian filtering with horizontal circular
  and vertical replicate padding via ``circular_pad_2d`` (zero ``F.pad(mode="replicate")``).
- ``compute_vol_depth_loss`` supervises ONLY the 3D cylinder probability volumes ``inv_rho_c`` and
  ``inv_rho_f`` against context-only Z-buffered GT depth (zero gradient to Gaussian opacity/scale/rot/SH,
  zero target-view depth leakage).
- ``compute_rendered_log_depth_loss`` computes optional uniform (non-WS) FP32 log-depth L1 on context views
  only, with empty-mask DDP autograd safety (zero target-view depth leakage).
- P2-1 empty-mask DDP guard: when ``val_128`` is empty, returns
  ``inv_rho_c.float().sum() * 0.0 + inv_rho_f.float().sum() * 0.0`` so both stages stay attached to the
  autograd graph.
"""

import math
import numbers
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .cyl_ops import circular_pad_2d, circular_upsample_2d, zbuffer_context_gt_to_mid


def ws_mean(err: Tensor) -> Tensor:
    """Latitude-weighted (WS-PSNR) mean over ``err [..., H, W]`` in FP32."""
    with torch.cuda.amp.autocast(enabled=False):
        e = err.float()
        h = e.shape[-2]
        rows = torch.arange(h, device=e.device, dtype=torch.float32)
        w = torch.sin((rows + 0.5) * (math.pi / float(h))).view(*([1] * (e.ndim - 2)), h, 1)
        return (e * w).sum() / w.expand_as(e).sum()


def _validate_ws_mix(ws_mix: float) -> float:
    if (
        isinstance(ws_mix, bool)
        or not isinstance(ws_mix, numbers.Real)
        or not math.isfinite(float(ws_mix))
        or not (0.0 <= float(ws_mix) <= 1.0)
    ):
        raise ValueError(f"ws_mix must be a finite non-bool float in [0.0, 1.0], got {ws_mix!r}")
    return float(ws_mix)


def compute_ws_ssim_loss(
    pred: Tensor,
    gt: Tensor,
    *,
    ws_weight: bool = True,
    ws_mix: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> Tensor:
    """Compute pure-PyTorch FP32 equirectangular ``1 - WS-SSIM`` loss in ``[0, 1]``.

    Args:
        pred: Predicted ERP image ``[N, C, H, W]`` or ``[B, V, C, H, W]`` in ``[0, data_range]``.
        gt: Ground-truth ERP image matching ``pred.shape``.
        ws_weight: If True, weight rows by ``sin((row + 0.5) * pi / H)``.
        ws_mix: Blend ratio in ``[0.0, 1.0]`` between WS-SSIM and uniform SSIM when ``ws_weight=True``
            (default ``1.0`` runs the exact legacy WS-SSIM branch).
        window_size: Odd Gaussian window size (default ``11``).
        sigma: Gaussian window std (default ``1.5``).
        data_range: Dynamic range of input images (default ``1.0``).

    Returns:
        FP32 scalar loss ``1 - WS-SSIM`` clamped to ``[0.0, 1.0]``.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")
    mix = _validate_ws_mix(ws_mix)
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd integer, got {window_size}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")

    if pred.ndim == 5:
        b_dim, v_dim, c_dim, h, w = pred.shape
        n_dim = b_dim * v_dim
        pred_4d = pred.reshape(n_dim, c_dim, h, w)
        gt_4d = gt.reshape(n_dim, c_dim, h, w)
    elif pred.ndim == 4:
        n_dim, c_dim, h, w = pred.shape
        pred_4d = pred
        gt_4d = gt
    else:
        raise ValueError(f"Expected 4D [N, C, H, W] or 5D [B, V, C, H, W], got {tuple(pred.shape)}")

    with torch.cuda.amp.autocast(enabled=False):
        x = pred_4d.float().reshape(n_dim * c_dim, 1, h, w)
        y = gt_4d.float().reshape(n_dim * c_dim, 1, h, w)

        radius = window_size // 2
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
        k1d = k1d / k1d.sum()
        k_h = k1d.view(1, 1, 1, window_size)
        k_v = k1d.view(1, 1, window_size, 1)

        def _filt(t: Tensor) -> Tensor:
            if radius > 0:
                t = circular_pad_2d(t, radius, radius)
            t = F.conv2d(t, k_h)
            t = F.conv2d(t, k_v)
            return t

        ux = _filt(x)
        uy = _filt(y)
        uxx = _filt(x * x)
        uyy = _filt(y * y)
        uxy = _filt(x * y)

        vx = (uxx - ux * ux).clamp(min=0.0)
        vy = (uyy - uy * uy).clamp(min=0.0)
        vxy = uxy - ux * uy

        c1 = (0.01 * float(data_range)) ** 2
        c2 = (0.03 * float(data_range)) ** 2

        num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
        den = (ux * ux + uy * uy + c1) * (vx + vy + c2) + 1e-12
        ssim_map = (num / den).reshape(n_dim, c_dim, h, w)

        if ws_weight:
            if mix == 1.0:
                rows = torch.arange(h, device=x.device, dtype=torch.float32)
                rw = torch.sin((rows + 0.5) * (math.pi / float(h))).view(1, 1, h, 1)
                ws_ssim = (ssim_map * rw).sum() / rw.expand_as(ssim_map).sum()
                return (1.0 - ws_ssim).clamp(min=0.0, max=1.0)
            if mix == 0.0:
                return (1.0 - ssim_map.mean()).clamp(min=0.0, max=1.0)
            rows = torch.arange(h, device=x.device, dtype=torch.float32)
            rw = torch.sin((rows + 0.5) * (math.pi / float(h))).view(1, 1, h, 1)
            ssim_ws = (ssim_map * rw).sum() / rw.expand_as(ssim_map).sum()
            ssim_unif = ssim_map.mean()
            l_ws = (1.0 - ssim_ws).clamp(min=0.0, max=1.0)
            l_unif = (1.0 - ssim_unif).clamp(min=0.0, max=1.0)
            return mix * l_ws + (1.0 - mix) * l_unif

        ws_ssim = ssim_map.mean()
        return (1.0 - ws_ssim).clamp(min=0.0, max=1.0)


def compute_vol_depth_loss(
    inv_rho_c: Tensor,
    inv_rho_f: Tensor,
    c_mid: Tensor,
    R_mid: Tensor,
    depth_gt_ctx: Optional[Tensor],
    mask_gt_ctx: Optional[Tensor],
    c2w_ctx: Tensor,
    *,
    rho_min: float = 0.42,
    rho_max: float = 10.0,
    dirs_ctx: Optional[Tensor] = None,
) -> Tensor:
    """Decoupled FP32 inverse-depth L1 supervision on ``inv_rho_c`` (0.9x) and ``inv_rho_f`` (1.0x).

    Strictly consumes context-view GT depth/mask/poses only. When ``mask_gt_ctx`` produces no valid
    midpoint pixels, returns ``inv_rho_c.float().sum() * 0.0 + inv_rho_f.float().sum() * 0.0`` (P2-1
    DDP guard attaching both coarse and fine stages).
    """
    with torch.cuda.amp.autocast(enabled=False):
        inv_c_f = inv_rho_c.float()
        inv_f_f = inv_rho_f.float()
        h_out, w_out = inv_f_f.shape[-2], inv_f_f.shape[-1]
        h_c, w_c = inv_c_f.shape[-2], inv_c_f.shape[-1]
        if (
            h_c <= 0
            or w_c <= 0
            or h_out % h_c != 0
            or w_out % w_c != 0
            or (h_out // h_c) != (w_out // w_c)
        ):
            raise ValueError(
                f"inv_rho_f spatial size {(h_out, w_out)} must be an isotropic integer multiple of "
                f"inv_rho_c spatial size {(h_c, w_c)}"
            )
        if depth_gt_ctx is None or mask_gt_ctx is None:
            return inv_c_f.sum() * 0.0 + inv_f_f.sum() * 0.0

        zb_128, val_128 = zbuffer_context_gt_to_mid(
            depth_gt_ctx,
            mask_gt_ctx,
            c2w_ctx,
            c_mid,
            R_mid,
            H_out=h_out,
            W_out=w_out,
            rho_min=rho_min,
            rho_max=rho_max,
            dirs=dirs_ctx,
        )
        if not val_128.any():
            return inv_c_f.sum() * 0.0 + inv_f_f.sum() * 0.0

        inv_gt_128 = 1.0 / zb_128.clamp(min=rho_min, max=rho_max)
        scale_up = h_out // h_c
        inv_c_128 = circular_upsample_2d(inv_c_f, scale=scale_up)
        l_dc = (inv_c_128[val_128] - inv_gt_128[val_128]).abs().mean()
        l_df = (inv_f_f[val_128] - inv_gt_128[val_128]).abs().mean()
        return 0.9 * l_dc + 1.0 * l_df


def _validate_pos_depth_param(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return float(val)


def _normalize_depth_tensor_4d(t: Tensor, name: str) -> Tensor:
    if t.ndim == 5:
        if t.shape[2] != 1:
            raise ValueError(f"{name} 5D tensor must have singleton channel dim at axis 2, got {tuple(t.shape)}")
        return t.squeeze(2)
    if t.ndim == 4:
        return t
    raise ValueError(f"{name} must be 4D [B, V, H, W] or 5D [B, V, 1, H, W], got {tuple(t.shape)}")


def compute_rendered_log_depth_loss(
    pred_depth: Tensor,
    gt_depth: Tensor,
    valid_mask: Tensor,
    min_depth: float = 0.25,
    rho_min: float = 0.45,
    rho_max: float = 50.0,
) -> Tensor:
    """Uniform (non-WS) FP32 log-depth L1 loss on rendered depth with DDP-safe empty-mask zero.

    Accepts ``pred_depth``, ``gt_depth``, and ``valid_mask`` of matching ``[B, V, 1, H, W]`` or
    ``[B, V, H, W]`` shapes (squeezing a singleton channel axis if present). Clamps ``pred_depth`` to
    ``[min_depth, rho_max]`` and ``gt_depth`` to ``[rho_min, rho_max]`` in FP32 before taking
    ``|log(pred_safe) - log(gt_safe)|`` over finite valid pixels.
    """
    min_d = _validate_pos_depth_param("min_depth", min_depth)
    r_min = _validate_pos_depth_param("rho_min", rho_min)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= r_min:
        raise ValueError(f"rho_max ({r_max}) must be > rho_min ({r_min})")
    if r_max < min_d:
        raise ValueError(f"rho_max ({r_max}) must be >= min_depth ({min_d})")

    pred_4d = _normalize_depth_tensor_4d(pred_depth, "pred_depth")
    gt_4d = _normalize_depth_tensor_4d(gt_depth, "gt_depth")
    mask_4d = _normalize_depth_tensor_4d(valid_mask, "valid_mask")
    if pred_4d.shape != gt_4d.shape:
        raise ValueError(
            f"pred_depth shape {tuple(pred_depth.shape)} (4D {tuple(pred_4d.shape)}) "
            f"!= gt_depth shape {tuple(gt_depth.shape)} (4D {tuple(gt_4d.shape)})"
        )
    if mask_4d.shape != pred_4d.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} (4D {tuple(mask_4d.shape)}) "
            f"!= pred_depth shape {tuple(pred_depth.shape)} (4D {tuple(pred_4d.shape)})"
        )

    with torch.cuda.amp.autocast(enabled=False):
        pred_f = pred_4d.float()
        gt_f = gt_4d.float()
        mask = mask_4d.bool() & torch.isfinite(pred_f) & torch.isfinite(gt_f)
        if not mask.any():
            return torch.where(torch.isfinite(pred_f), pred_f, pred_f.new_zeros(())).sum() * 0.0
        pred_safe = pred_f[mask].clamp(min=min_d, max=r_max)
        gt_safe = gt_f[mask].clamp(min=r_min, max=r_max)
        return (torch.log(pred_safe) - torch.log(gt_safe)).abs().mean()


def compute_rendered_depth_pcc_loss(
    pred_depth: Tensor,
    gt_depth: Tensor,
    valid_mask: Tensor,
    min_depth: float = 0.25,
    rho_max: float = 50.0,
    min_valid: int = 16,
) -> Tensor:
    """Vectorized per-view FP32 scale/shift-invariant ``1 - PCC`` rendered-depth loss.

    Computes Pearson correlation independently per ``(b, v)`` view over valid finite pixels,
    clamping ``var_p`` and ``var_g`` to ``>= 1e-12`` BEFORE ``torch.sqrt`` so constant GT
    views or all-sky/empty DDP ranks never leak ``0 * inf = NaN`` in backward.
    """
    min_d = _validate_pos_depth_param("min_depth", min_depth)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= min_d:
        raise ValueError(f"rho_max ({r_max}) must be > min_depth ({min_d})")
    if isinstance(min_valid, bool) or not isinstance(min_valid, int) or min_valid < 1:
        raise ValueError(f"min_valid must be a positive integer, got {min_valid!r}")

    pred_4d = _normalize_depth_tensor_4d(pred_depth, "pred_depth")
    gt_4d = _normalize_depth_tensor_4d(gt_depth, "gt_depth")
    mask_4d = _normalize_depth_tensor_4d(valid_mask, "valid_mask")
    if pred_4d.shape != gt_4d.shape:
        raise ValueError(
            f"pred_depth shape {tuple(pred_depth.shape)} (4D {tuple(pred_4d.shape)}) "
            f"!= gt_depth shape {tuple(gt_depth.shape)} (4D {tuple(gt_4d.shape)})"
        )
    if mask_4d.shape != pred_4d.shape:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} (4D {tuple(mask_4d.shape)}) "
            f"!= pred_depth shape {tuple(pred_depth.shape)} (4D {tuple(pred_4d.shape)})"
        )

    with torch.cuda.amp.autocast(enabled=False):
        pred_f = pred_4d.float()
        gt_f = gt_4d.float()
        b_dim, v_dim = int(pred_f.shape[0]), int(pred_f.shape[1])
        pred_n = pred_f.reshape(b_dim * v_dim, -1)
        gt_n = gt_f.reshape(b_dim * v_dim, -1)
        m_n = mask_4d.reshape(b_dim * v_dim, -1).bool() & torch.isfinite(pred_n) & torch.isfinite(gt_n)
        zero_anchor = torch.where(torch.isfinite(pred_f), pred_f, pred_f.new_zeros(())).sum() * 0.0

        p_clean = torch.where(m_n, pred_n, pred_n.new_zeros(())).clamp(min=min_d, max=r_max)
        g_clean = torch.where(m_n, gt_n, gt_n.new_zeros(())).clamp(min=min_d, max=r_max)
        w = m_n.to(dtype=torch.float32)

        cnt = w.sum(dim=1)
        cnt_safe = cnt.clamp(min=1.0)
        mean_p = (p_clean * w).sum(dim=1, keepdim=True) / cnt_safe.unsqueeze(1)
        mean_g = (g_clean * w).sum(dim=1, keepdim=True) / cnt_safe.unsqueeze(1)

        dp = (p_clean - mean_p) * w
        dg = (g_clean - mean_g) * w

        var_p = (dp * dp).sum(dim=1) / cnt_safe
        var_g = (dg * dg).sum(dim=1) / cnt_safe
        cov = (dp * dg).sum(dim=1) / cnt_safe

        view_ok = (cnt >= float(min_valid)) & (var_p > 1e-12) & (var_g > 1e-12)
        std_p = torch.sqrt(var_p.clamp(min=1e-12))
        std_g = torch.sqrt(var_g.clamp(min=1e-12))
        pcc = (cov / (std_p * std_g)).clamp(min=-1.0, max=1.0)

        n_ok = view_ok.to(dtype=torch.float32).sum()
        per_view_loss = torch.where(view_ok, 1.0 - pcc, pcc.new_zeros(()))
        loss = torch.where(
            n_ok > 0.0,
            per_view_loss.sum() / n_ok.clamp(min=1.0),
            zero_anchor,
        )
        return loss + zero_anchor


def _validate_lpips_chunk_size(lpips_chunk_size: int) -> int:
    if isinstance(lpips_chunk_size, bool) or not isinstance(lpips_chunk_size, int) or lpips_chunk_size < 0:
        raise ValueError(f"lpips_chunk_size must be a non-negative integer, got {lpips_chunk_size!r}")
    return int(lpips_chunk_size)


def compute_photo_loss(
    pred: Tensor,
    gt: Tensor,
    *,
    lpips_module: Optional[nn.Module] = None,
    w_l2: float = 1.0,
    w_lpips: float = 0.05,
    w_ssim: float = 0.03,
    ws_loss: bool = True,
    ws_mix: float = 1.0,
    lpips_input_range: bool = True,
    checkpoint_lpips: bool = False,
    lpips_chunk_size: int = 0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute FP32 photometric loss: ``w_l2 * (WS-)L2 + w_lpips * (WS-)LPIPS + w_ssim * (WS-)SSIM``.

    Safely skips LPIPS when ``w_lpips <= 0.0`` or ``lpips_module is None`` (CPU unit tests),
    and wraps LPIPS with ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` only
    when ``checkpoint_lpips and torch.is_grad_enabled() and p_in.requires_grad``.
    When ``1 <= lpips_chunk_size < N``, evaluates LPIPS in chunks with exact sample-weighted
    accumulation ``sum((float(e - s) / float(n_total)) * chunk_loss)``.
    When ``ws_loss=True`` and ``ws_mix < 1.0``, mixes ``ws_mix * ws + (1.0 - ws_mix) * unif``
    inline on L2 and SSIM while keeping a single LPIPS pass with ``row_weighted=bool(ws_loss and ws_mix > 0.0)``.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")
    mix = _validate_ws_mix(ws_mix)
    chunk_sz = _validate_lpips_chunk_size(lpips_chunk_size)
    with torch.cuda.amp.autocast(enabled=False):
        p = pred.float()
        g = gt.float()

        total = p.sum() * 0.0
        terms: Dict[str, float] = {}

        if w_l2 > 0.0:
            err_sq = (p - g) ** 2
            if ws_loss:
                if mix == 1.0:
                    l_recon = ws_mean(err_sq)
                    terms["recon_ws"] = float(l_recon.detach().item())
                    terms["recon"] = float(err_sq.mean().detach().item())
                elif mix == 0.0:
                    l_recon = err_sq.mean()
                    terms["recon_ws"] = float(ws_mean(err_sq).detach().item())
                    terms["recon"] = float(l_recon.detach().item())
                else:
                    l_recon_ws = ws_mean(err_sq)
                    l_recon_unif = err_sq.mean()
                    l_recon = mix * l_recon_ws + (1.0 - mix) * l_recon_unif
                    terms["recon_ws"] = float(l_recon_ws.detach().item())
                    terms["recon"] = float(l_recon_unif.detach().item())
            else:
                l_recon = err_sq.mean()
                terms["recon"] = float(l_recon.detach().item())
            total = total + float(w_l2) * l_recon

        if w_lpips > 0.0 and lpips_module is not None:
            if p.ndim == 5:
                pred_4d = rearrange(p, "b v c h w -> (b v) c h w")
                gt_4d = rearrange(g, "b v c h w -> (b v) c h w")
            elif p.ndim == 4:
                pred_4d = p
                gt_4d = g
            else:
                raise ValueError(f"Expected 4D [N, C, H, W] or 5D [B, V, C, H, W], got {tuple(p.shape)}")
            if lpips_input_range:
                p_in = 2.0 * pred_4d - 1.0
                g_in = 2.0 * gt_4d - 1.0
            else:
                p_in, g_in = pred_4d, gt_4d
            row_w = bool(ws_loss and mix > 0.0)
            use_ckpt = bool(checkpoint_lpips and torch.is_grad_enabled() and p_in.requires_grad)

            def _lpips_call(a: Tensor, b: Tensor) -> Tensor:
                return lpips_module(a, b, row_weighted=row_w).mean()

            n_total = int(p_in.shape[0])
            if chunk_sz == 0 or chunk_sz >= n_total:
                if use_ckpt:
                    l_lpips = torch.utils.checkpoint.checkpoint(_lpips_call, p_in, g_in, use_reentrant=False)
                else:
                    l_lpips = _lpips_call(p_in, g_in)
            else:
                l_lpips = None
                for s in range(0, n_total, chunk_sz):
                    e = min(s + chunk_sz, n_total)
                    p_chunk = p_in[s:e]
                    g_chunk = g_in[s:e]
                    if use_ckpt:
                        chunk_loss = torch.utils.checkpoint.checkpoint(
                            _lpips_call, p_chunk, g_chunk, use_reentrant=False
                        )
                    else:
                        chunk_loss = _lpips_call(p_chunk, g_chunk)
                    weighted_chunk = (float(e - s) / float(n_total)) * chunk_loss
                    l_lpips = weighted_chunk if l_lpips is None else (l_lpips + weighted_chunk)
            total = total + float(w_lpips) * l_lpips
            terms["perceptual"] = float(l_lpips.detach().item())

        if w_ssim > 0.0:
            l_ssim = compute_ws_ssim_loss(p, g, ws_weight=bool(ws_loss), ws_mix=mix)
            total = total + float(w_ssim) * l_ssim
            terms["ssim"] = float(l_ssim.detach().item())

        return total, terms


def compute_vol_hero_losses(
    render_pkg: Dict[str, Tensor],
    gs: Dict[str, Tensor],
    rgb_gt: Tensor,
    depth_gt_ctx: Optional[Tensor],
    mask_gt_ctx: Optional[Tensor],
    c2w_ctx: Tensor,
    *,
    lpips_module: Optional[nn.Module] = None,
    w_l2: float = 1.0,
    w_lpips: float = 0.05,
    w_ssim: float = 0.03,
    w_vol_depth: float = 0.10,
    ws_loss: bool = True,
    lpips_input_range: bool = True,
    rho_min: float = 0.42,
    rho_max: float = 10.0,
    dirs_ctx: Optional[Tensor] = None,
    checkpoint_lpips: bool = False,
    lpips_chunk_size: int = 0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute total CylinderSplat+ loss: ``w_l2 * WS-L2 + w_lpips * WS-LPIPS + w_ssim * WS-SSIM + w_vol_depth * vol_depth``.

    Strictly zero rendered-depth ``inv_l1`` and zero depth gradient to Gaussian opacity/scale/rot/SH.
    """
    with torch.cuda.amp.autocast(enabled=False):
        total, terms = compute_photo_loss(
            render_pkg["image"],
            rgb_gt,
            lpips_module=lpips_module,
            w_l2=w_l2,
            w_lpips=w_lpips,
            w_ssim=w_ssim,
            ws_loss=ws_loss,
            lpips_input_range=lpips_input_range,
            checkpoint_lpips=checkpoint_lpips,
            lpips_chunk_size=lpips_chunk_size,
        )

        if w_vol_depth > 0.0:
            l_vol_depth = compute_vol_depth_loss(
                gs["inv_rho_c"],
                gs["inv_rho_f"],
                gs["c_mid"],
                gs["R_mid"],
                depth_gt_ctx,
                mask_gt_ctx,
                c2w_ctx,
                rho_min=rho_min,
                rho_max=rho_max,
                dirs_ctx=dirs_ctx,
            )
            total = total + float(w_vol_depth) * l_vol_depth
            terms["vol_depth"] = float(l_vol_depth.detach().item())

        terms["total"] = float(total.detach().item())
        return total, terms


def _validate_nonneg_loss_param(name: str, val: float) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, numbers.Real)
        or not math.isfinite(float(val))
        or float(val) < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return float(val)


def compute_metric_aligned_photo_loss(
    pred: Tensor,
    gt: Tensor,
    lpips_fn: Optional[nn.Module] = None,
    w_lpips: float = 0.06,
    w_ssim: float = 0.04,
    use_lpips_checkpoint: bool = True,
    *,
    w_l2: float = 1.0,
    lpips_chunk_size: int = 0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute metric-aligned FP32 photometric loss matching ``tools/metrics.py``.

    Evaluates ``w_l2 * WS_L2 + w_lpips * Uniform_LPIPS(row_weighted=False) + w_ssim * Uniform_SSIM(ws_weight=False)``
    with ``[-1, 1]`` LPIPS input scaling (matching ``WSPSNR``, ``compute_lpips``, and ``compute_ssim``).
    """
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}")
    if pred.ndim not in (4, 5):
        raise ValueError(f"Expected 4D [N, C, H, W] or 5D [B, V, C, H, W], got {tuple(pred.shape)}")
    wl2 = _validate_nonneg_loss_param("w_l2", w_l2)
    wlp = _validate_nonneg_loss_param("w_lpips", w_lpips)
    wss = _validate_nonneg_loss_param("w_ssim", w_ssim)
    chunk_sz = _validate_lpips_chunk_size(lpips_chunk_size)

    with torch.cuda.amp.autocast(enabled=False):
        p = pred.float()
        g = gt.float()
        total = p.sum() * 0.0
        terms: Dict[str, float] = {}

        if wl2 > 0.0:
            err_sq = (p - g) ** 2
            l_recon = ws_mean(err_sq)
            total = total + wl2 * l_recon
            terms["recon_ws"] = float(l_recon.detach().item())
            terms["recon"] = float(err_sq.mean().detach().item())

        if wlp > 0.0 and lpips_fn is not None:
            pred_4d = rearrange(p, "b v c h w -> (b v) c h w") if p.ndim == 5 else p
            gt_4d = rearrange(g, "b v c h w -> (b v) c h w") if g.ndim == 5 else g
            p_in = 2.0 * pred_4d - 1.0
            g_in = 2.0 * gt_4d - 1.0
            use_ckpt = bool(use_lpips_checkpoint and torch.is_grad_enabled() and p_in.requires_grad)

            def _lpips_call(a: Tensor, b: Tensor) -> Tensor:
                return lpips_fn(a, b, row_weighted=False).mean()

            n_total = int(p_in.shape[0])
            if chunk_sz == 0 or chunk_sz >= n_total:
                l_lpips = (
                    torch.utils.checkpoint.checkpoint(_lpips_call, p_in, g_in, use_reentrant=False)
                    if use_ckpt
                    else _lpips_call(p_in, g_in)
                )
            else:
                l_lpips = None
                for s in range(0, n_total, chunk_sz):
                    e = min(s + chunk_sz, n_total)
                    pc, gc = p_in[s:e], g_in[s:e]
                    c_loss = (
                        torch.utils.checkpoint.checkpoint(_lpips_call, pc, gc, use_reentrant=False)
                        if use_ckpt
                        else _lpips_call(pc, gc)
                    )
                    w_chunk = (float(e - s) / float(n_total)) * c_loss
                    l_lpips = w_chunk if l_lpips is None else (l_lpips + w_chunk)
            total = total + wlp * l_lpips
            terms["perceptual"] = float(l_lpips.detach().item())

        if wss > 0.0:
            l_ssim = compute_ws_ssim_loss(p, g, ws_weight=False)
            total = total + wss * l_ssim
            terms["ssim"] = float(l_ssim.detach().item())

        return total, terms


def compute_deadzone_pix_depth_loss(
    inv_d_pix: Tensor,
    ctx_depth_gt: Optional[Tensor],
    rho_min: float = 0.5,
    rho_max: float = 15.0,
    deadzone: float = 0.02,
    ctx_mask_gt: Optional[Tensor] = None,
) -> Tensor:
    """Context-only FP32 deadzone inverse-depth L1 on ``inv_d_pix`` with DDP-safe empty-mask zero.

    Raises ``ValueError`` on shape mismatch between ``inv_d_pix`` and ``ctx_depth_gt`` (or ``ctx_mask_gt``).
    Computes ``F.relu((inv_d_pix[m] - inv_gt[m]).abs() - deadzone * inv_gt[m]).mean()`` over valid
    context depth pixels ``(rho_min < d < rho_max)`` (intersected with ``ctx_mask_gt`` when provided).
    """
    r_min = _validate_pos_depth_param("rho_min", rho_min)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= r_min:
        raise ValueError(f"rho_max ({r_max}) must be > rho_min ({r_min})")
    dz = _validate_nonneg_loss_param("deadzone", deadzone)

    with torch.cuda.amp.autocast(enabled=False):
        inv_p = inv_d_pix.float()
        zero_anchor = torch.where(torch.isfinite(inv_p), inv_p, inv_p.new_zeros(())).sum() * 0.0
        if ctx_depth_gt is None:
            return zero_anchor
        if tuple(ctx_depth_gt.shape) != tuple(inv_p.shape):
            raise ValueError(
                f"ctx_depth_gt shape {tuple(ctx_depth_gt.shape)} != inv_d_pix shape {tuple(inv_p.shape)}"
            )
        d = ctx_depth_gt.float()
        m = torch.isfinite(d) & (d > r_min) & (d < r_max)
        if ctx_mask_gt is not None:
            if tuple(ctx_mask_gt.shape) != tuple(inv_p.shape):
                raise ValueError(
                    f"ctx_mask_gt shape {tuple(ctx_mask_gt.shape)} != inv_d_pix shape {tuple(inv_p.shape)}"
                )
            m = m & ctx_mask_gt.bool()
        if not m.any():
            return zero_anchor
        inv_gt = 1.0 / d.clamp(min=r_min, max=r_max)
        return F.relu((inv_p[m] - inv_gt[m]).abs() - dz * inv_gt[m]).mean()


def map_unik3d_confidence(
    depth_m: Tensor,
    conf_m: Optional[Tensor] = None,
    *,
    conf_tau: float = 0.02,
    min_valid_depth: float = 0.1,
) -> Tuple[Tensor, Tensor]:
    """Map raw UniK3D ``depth_metric`` & ``depth_conf`` to ``(valid_mask, c_norm in [0, 1])``.

    Empirically verified on MP3D train scenes: raw ``depth_conf.npy`` is positively correlated
    with depth error (aligned AbsRel Pearson +0.279, Spearman +0.216; meter err Pearson +0.355),
    i.e. higher ``depth_conf`` means HIGHER uncertainty / error. Hence ``c_norm = exp(-conf / tau)``
    is monotonically decreasing in ``conf_m`` so ``1 = most confident``, ``0 = least confident / invalid``.
    """
    tau = _validate_pos_depth_param("conf_tau", conf_tau)
    d_min = _validate_pos_depth_param("min_valid_depth", min_valid_depth)
    with torch.cuda.amp.autocast(enabled=False):
        dm = depth_m.float()
        valid = torch.isfinite(dm) & (dm > d_min)
        if conf_m is None:
            return valid, valid.to(dtype=torch.float32)
        if tuple(conf_m.shape) != tuple(depth_m.shape):
            raise ValueError(f"conf_m shape {tuple(conf_m.shape)} != depth_m shape {tuple(depth_m.shape)}")
        cm = conf_m.float()
        cm_fin = torch.isfinite(cm)
        valid = valid & cm_fin
        cm_safe = torch.where(cm_fin, cm.clamp(min=0.0, max=10.0), cm.new_full((), 10.0))
        c_norm = torch.where(valid, torch.exp(-cm_safe / tau), torch.zeros_like(cm_safe))
        return valid, c_norm


def compute_scale_invariant_unik3d_loss(
    pred_depth: Tensor,
    depth_m: Optional[Tensor],
    conf_m: Optional[Tensor] = None,
    *,
    min_depth: float = 0.25,
    rho_max: float = 15.0,
    w_pcc: float = 0.5,
    conf_tau: float = 0.02,
    min_valid: int = 16,
) -> Tensor:
    """Per-view FP32 scale-invariant log-depth L1 + PCC against UniK3D ``depth_m`` (0 GT depth).

    Detaches per-view optimal scale ``s* = exp(mean_w(log(d_pred) - log(d_uni)))`` weighted by
    verified ``c_norm in [0, 1]`` so UniK3D's +22% MP3D metric scale bias never fights stereo
    triangulation. DDP-safe on empty/all-zero masks.
    """
    min_d = _validate_pos_depth_param("min_depth", min_depth)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= min_d:
        raise ValueError(f"rho_max ({r_max}) must be > min_depth ({min_d})")
    wpcc = _validate_nonneg_loss_param("w_pcc", w_pcc)
    if isinstance(min_valid, bool) or not isinstance(min_valid, int) or min_valid < 1:
        raise ValueError(f"min_valid must be a positive integer, got {min_valid!r}")

    pred_4d = _normalize_depth_tensor_4d(pred_depth, "pred_depth")
    with torch.cuda.amp.autocast(enabled=False):
        pred_f = pred_4d.float()
        zero_anchor = torch.where(torch.isfinite(pred_f), pred_f, pred_f.new_zeros(())).sum() * 0.0
        if depth_m is None:
            return zero_anchor
        dm_4d = _normalize_depth_tensor_4d(depth_m, "depth_m")
        if dm_4d.shape != pred_4d.shape:
            raise ValueError(f"depth_m shape {tuple(depth_m.shape)} != pred_depth shape {tuple(pred_depth.shape)}")
        cm_4d = _normalize_depth_tensor_4d(conf_m, "conf_m") if conf_m is not None else None
        if cm_4d is not None and cm_4d.shape != pred_4d.shape:
            raise ValueError(f"conf_m shape {tuple(conf_m.shape)} != pred_depth shape {tuple(pred_depth.shape)}")

        valid_u, c_norm = map_unik3d_confidence(dm_4d, cm_4d, conf_tau=conf_tau)
        mask = valid_u & torch.isfinite(pred_f) & (dm_4d.float() < r_max)
        if not mask.any():
            return zero_anchor

        b_dim, v_dim = int(pred_f.shape[0]), int(pred_f.shape[1])
        p_n = pred_f.reshape(b_dim * v_dim, -1)
        u_n = dm_4d.float().reshape(b_dim * v_dim, -1)
        m_n = mask.reshape(b_dim * v_dim, -1)
        c_n = c_norm.reshape(b_dim * v_dim, -1)

        w = torch.where(m_n, c_n.clamp(min=1e-4), torch.zeros_like(c_n))
        p_safe = torch.where(m_n, p_n, torch.ones_like(p_n)).clamp(min=min_d, max=r_max)
        u_safe = torch.where(m_n, u_n, torch.ones_like(u_n)).clamp(min=0.1, max=r_max)

        log_p, log_u = torch.log(p_safe), torch.log(u_safe)
        w_sum = w.sum(dim=1, keepdim=True)
        log_s = ((w * (log_p - log_u)).sum(dim=1, keepdim=True) / w_sum.clamp(min=1e-6)).clamp(-1.5, 1.5).detach()

        cnt = m_n.sum(dim=1)
        view_ok = (cnt >= min_valid) & (w_sum.squeeze(1) > 1e-6)
        l_log_v = (w * (log_p - (log_u + log_s)).abs()).sum(dim=1) / w_sum.squeeze(1).clamp(min=1e-6)
        n_ok = view_ok.to(dtype=torch.float32).sum()
        l_si_log = torch.where(n_ok > 0.0, torch.where(view_ok, l_log_v, torch.zeros_like(l_log_v)).sum() / n_ok.clamp(min=1.0), zero_anchor)

        if wpcc > 0.0:
            l_pcc = compute_rendered_depth_pcc_loss(pred_4d, dm_4d, mask, min_depth=min_d, rho_max=r_max, min_valid=min_valid)
            return l_si_log + wpcc * l_pcc + zero_anchor
        return l_si_log + zero_anchor


def compute_vol_unik3d_depth_loss(
    inv_rho_c: Tensor,
    inv_rho_f: Tensor,
    c_mid: Tensor,
    R_mid: Tensor,
    depth_m_ctx: Optional[Tensor],
    conf_m_ctx: Optional[Tensor],
    c2w_ctx: Tensor,
    ref_depth_ctx: Optional[Tensor] = None,
    *,
    rho_min: float = 0.5,
    rho_max: float = 15.0,
    w_pcc: float = 0.5,
    conf_tau: float = 0.02,
    dirs_ctx: Optional[Tensor] = None,
) -> Tensor:
    """Scale-invariant UniK3D 3D-volume depth loss on ``inv_rho_c`` (0.9x) + ``inv_rho_f`` (1.0x), 0 GT depth."""
    with torch.cuda.amp.autocast(enabled=False):
        inv_c_f, inv_f_f = inv_rho_c.float(), inv_rho_f.float()
        zero_anchor = inv_c_f.sum() * 0.0 + inv_f_f.sum() * 0.0
        h_out, w_out = inv_f_f.shape[-2], inv_f_f.shape[-1]
        h_c, w_c = inv_c_f.shape[-2], inv_c_f.shape[-1]
        if h_c <= 0 or w_c <= 0 or h_out % h_c != 0 or w_out % w_c != 0 or (h_out // h_c) != (w_out // w_c):
            raise ValueError(f"inv_rho_f {(h_out, w_out)} must be isotropic multiple of inv_rho_c {(h_c, w_c)}")
        if depth_m_ctx is None:
            return zero_anchor

        valid_2d, c_2d = map_unik3d_confidence(depth_m_ctx, conf_m_ctx, conf_tau=conf_tau)
        dm_f = depth_m_ctx.float().detach()
        if ref_depth_ctx is not None and tuple(ref_depth_ctx.shape) == tuple(dm_f.shape):
            ref_f = ref_depth_ctx.float().detach()
            m_al = valid_2d & torch.isfinite(ref_f) & (ref_f > 0.25) & (ref_f < rho_max) & (dm_f < rho_max)
            w_al = torch.where(m_al, c_2d.clamp(min=1e-4), torch.zeros_like(c_2d))
            r_safe = torch.where(m_al, ref_f, torch.ones_like(ref_f)).clamp(min=0.25, max=rho_max)
            u_safe = torch.where(m_al, dm_f, torch.ones_like(dm_f)).clamp(min=0.1, max=rho_max)
            w_sum = w_al.sum(dim=(-3, -2, -1), keepdim=True)
            log_s = torch.where(
                w_sum > 1e-4,
                ((w_al * (torch.log(r_safe) - torch.log(u_safe))).sum(dim=(-3, -2, -1), keepdim=True) / w_sum.clamp(min=1e-4)).clamp(-0.9, 0.9),
                torch.zeros_like(w_sum),
            )
            dm_al = dm_f * torch.exp(log_s)
        else:
            dm_al = dm_f

        zb_128, val_128 = zbuffer_context_gt_to_mid(
            dm_al, valid_2d, c2w_ctx, c_mid, R_mid, H_out=h_out, W_out=w_out,
            rho_min=rho_min, rho_max=rho_max, dirs=dirs_ctx,
        )
        if not val_128.any():
            return zero_anchor

        zb_in = torch.where(val_128, zb_128, torch.zeros_like(zb_128)).unsqueeze(1)
        inv_lo, inv_hi = 1.0 / float(rho_max), 1.0 / float(rho_min)
        d_c = (1.0 / circular_upsample_2d(inv_c_f, scale=h_out // h_c).clamp(min=inv_lo, max=inv_hi)).unsqueeze(1)
        d_f = (1.0 / inv_f_f.clamp(min=inv_lo, max=inv_hi)).unsqueeze(1)
        l_dc = compute_scale_invariant_unik3d_loss(d_c, zb_in, None, min_depth=rho_min, rho_max=rho_max, w_pcc=w_pcc)
        l_df = compute_scale_invariant_unik3d_loss(d_f, zb_in, None, min_depth=rho_min, rho_max=rho_max, w_pcc=w_pcc)
        return 0.9 * l_dc + 1.0 * l_df + zero_anchor


def compute_deadzone_metric_unik3d_loss(
    pred_depth: Tensor,
    depth_m_cal: Optional[Tensor],
    weight_map: Optional[Tensor] = None,
    *,
    min_depth: float = 0.25,
    rho_max: float = 15.0,
    deadzone: float = 0.12,
    min_valid: int = 16,
) -> Tensor:
    """FP32 deadzone metric log-depth loss against calibrated UniK3D depth (NO scale elimination).

    Preserves the exact calibrated metric scale outside ``±deadzone`` in log space while producing
    exact zero gradient inside ``|log(pred) - log(u_cal)| <= deadzone`` so photometric supervision
    refines fine geometry unhindered by residual UniK3D noise. At the default ``deadzone=0.12``,
    the zero-loss band corresponds to exact multiplicative ratio bounds
    ``[exp(-0.12), exp(0.12)] = [0.8869, 1.1275]`` (i.e. ``[-11.31%, +12.75%]``). DDP-safe on empty masks.
    """
    min_d = _validate_pos_depth_param("min_depth", min_depth)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= min_d:
        raise ValueError(f"rho_max ({r_max}) must be > min_depth ({min_d})")
    dz = _validate_nonneg_loss_param("deadzone", deadzone)
    if isinstance(min_valid, bool) or not isinstance(min_valid, int) or min_valid < 1:
        raise ValueError(f"min_valid must be a positive integer, got {min_valid!r}")

    pred_4d = _normalize_depth_tensor_4d(pred_depth, "pred_depth")
    with torch.cuda.amp.autocast(enabled=False):
        pred_f = pred_4d.float()
        zero_anchor = torch.where(torch.isfinite(pred_f), pred_f, pred_f.new_zeros(())).sum() * 0.0
        if depth_m_cal is None:
            return zero_anchor
        u_4d = _normalize_depth_tensor_4d(depth_m_cal, "depth_m_cal")
        if u_4d.shape != pred_4d.shape:
            raise ValueError(f"depth_m_cal shape {tuple(depth_m_cal.shape)} != pred_depth shape {tuple(pred_depth.shape)}")
        u_f = u_4d.float().detach()
        mask = torch.isfinite(pred_f) & torch.isfinite(u_f) & (u_f > 0.1) & (u_f < r_max)
        if weight_map is not None:
            w_4d = _normalize_depth_tensor_4d(weight_map, "weight_map")
            if w_4d.shape != pred_4d.shape:
                raise ValueError(f"weight_map shape {tuple(weight_map.shape)} != pred_depth shape {tuple(pred_depth.shape)}")
            w_f = w_4d.float().detach()
            mask = mask & torch.isfinite(w_f)
            w_full = torch.where(mask, w_f.clamp(min=0.0), torch.zeros_like(w_f))
        else:
            w_full = mask.to(dtype=torch.float32)

        if not mask.any():
            return zero_anchor

        b_dim, v_dim = int(pred_f.shape[0]), int(pred_f.shape[1])
        p_n = pred_f.reshape(b_dim * v_dim, -1)
        u_n = u_f.reshape(b_dim * v_dim, -1)
        m_n = mask.reshape(b_dim * v_dim, -1)
        w_n = w_full.reshape(b_dim * v_dim, -1)

        p_safe = torch.where(m_n, p_n, torch.ones_like(p_n)).clamp(min=min_d, max=r_max)
        u_safe = torch.where(m_n, u_n, torch.ones_like(u_n)).clamp(min=0.1, max=r_max)
        err = F.relu((torch.log(p_safe) - torch.log(u_safe)).abs() - dz)

        cnt = m_n.sum(dim=1)
        w_sum = w_n.sum(dim=1)
        view_ok = (cnt >= min_valid) & (w_sum > 1e-6)
        l_v = (w_n * err).sum(dim=1) / w_sum.clamp(min=1e-6)
        n_ok = view_ok.to(dtype=torch.float32).sum()
        loss = torch.where(
            n_ok > 0.0,
            torch.where(view_ok, l_v, torch.zeros_like(l_v)).sum() / n_ok.clamp(min=1.0),
            zero_anchor,
        )
        return loss + zero_anchor


def apply_unik3d_sup_c_floor(
    w_cons: Optional[Tensor],
    depth_m: Optional[Tensor],
    conf_m: Optional[Tensor] = None,
    *,
    sup_c_floor: float = 0.0,
    conf_tau: float = 0.02,
) -> Optional[Tensor]:
    """Floor UniK3D supervision weights to ``>= sup_c_floor`` on all ``valid_2d`` pixels (default 0.0 = bit-identical)."""
    c_floor = _validate_nonneg_loss_param("sup_c_floor", sup_c_floor)
    if c_floor > 1.0:
        raise ValueError(f"sup_c_floor must be in [0.0, 1.0], got {sup_c_floor!r}")
    if c_floor <= 0.0 or depth_m is None or w_cons is None:
        return w_cons
    if tuple(w_cons.shape) != tuple(depth_m.shape):
        raise ValueError(f"w_cons shape {tuple(w_cons.shape)} != depth_m shape {tuple(depth_m.shape)}")
    with torch.cuda.amp.autocast(enabled=False):
        valid_2d, _ = map_unik3d_confidence(depth_m, conf_m, conf_tau=conf_tau)
        w_f = w_cons.float().detach()
        w_safe = torch.where(torch.isfinite(w_f), w_f, torch.zeros_like(w_f))
        floor_t = w_safe.new_full((), c_floor)
        return torch.where(valid_2d, torch.maximum(w_safe, floor_t), torch.zeros_like(w_safe))


def compute_deadzone_depth_pcc_loss(
    pred_depth: Tensor,
    ref_depth: Optional[Tensor],
    *,
    min_depth: float = 0.25,
    rho_max: float = 100.0,
    deadzone: float = 0.08,
    min_valid: int = 16,
) -> Tensor:
    """Per-view FP32 deadzone structural ``ReLU((1 - PCC) - deadzone)`` rendered-depth loss (0 GT depth).

    Uses valid mask ``isfinite(pred) & isfinite(ref) & (ref > 0.1) & (ref < rho_max)`` so close-range
    ``0.10..0.50m`` nadir pixels are retained, clamps both to ``[min_depth, rho_max]``, and guards
    ``sqrt(var_p * var_r + 1e-8)`` so flat predictions receive finite gradients while empty or constant
    references return DDP-safe exact ``0.0`` without NaN/Inf.
    """
    min_d = _validate_pos_depth_param("min_depth", min_depth)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= min_d:
        raise ValueError(f"rho_max ({r_max}) must be > min_depth ({min_d})")
    dz = _validate_nonneg_loss_param("deadzone", deadzone)
    if dz > 2.0:
        raise ValueError(f"deadzone must be in [0.0, 2.0], got {deadzone!r}")
    if isinstance(min_valid, bool) or not isinstance(min_valid, int) or min_valid < 1:
        raise ValueError(f"min_valid must be a positive integer, got {min_valid!r}")

    pred_4d = _normalize_depth_tensor_4d(pred_depth, "pred_depth")
    with torch.cuda.amp.autocast(enabled=False):
        pred_f = pred_4d.float()
        zero_anchor = torch.where(torch.isfinite(pred_f), pred_f, pred_f.new_zeros(())).sum() * 0.0
        if ref_depth is None:
            return zero_anchor
        ref_4d = _normalize_depth_tensor_4d(ref_depth, "ref_depth")
        if ref_4d.shape != pred_4d.shape:
            raise ValueError(
                f"ref_depth shape {tuple(ref_depth.shape)} (4D {tuple(ref_4d.shape)}) "
                f"!= pred_depth shape {tuple(pred_depth.shape)} (4D {tuple(pred_4d.shape)})"
            )
        ref_f = ref_4d.float().detach()
        b_dim, v_dim = int(pred_f.shape[0]), int(pred_f.shape[1])
        p_n = pred_f.reshape(b_dim * v_dim, -1)
        r_n = ref_f.reshape(b_dim * v_dim, -1)
        m_n = torch.isfinite(p_n) & torch.isfinite(r_n) & (r_n > 0.1) & (r_n < r_max)
        if not m_n.any():
            return zero_anchor

        p_safe = torch.where(m_n, p_n, p_n.new_full((), min_d)).clamp(min=min_d, max=r_max)
        r_safe = torch.where(m_n, r_n, r_n.new_full((), min_d)).clamp(min=min_d, max=r_max)
        w = m_n.to(dtype=torch.float32)

        cnt = w.sum(dim=1)
        cnt_safe = cnt.clamp(min=1.0)
        mean_p = (p_safe * w).sum(dim=1, keepdim=True) / cnt_safe.unsqueeze(1)
        mean_r = (r_safe * w).sum(dim=1, keepdim=True) / cnt_safe.unsqueeze(1)

        dp = (p_safe - mean_p) * w
        dr = (r_safe - mean_r) * w

        var_p = (dp * dp).sum(dim=1) / cnt_safe
        var_r = (dr * dr).sum(dim=1) / cnt_safe
        cov = (dp * dr).sum(dim=1) / cnt_safe

        view_ok = (cnt >= float(min_valid)) & (var_r > 1e-8)
        pcc_v = (cov / torch.sqrt(var_p * var_r + 1e-8)).clamp(min=-1.0, max=1.0)
        err_v = F.relu((1.0 - pcc_v) - dz)

        n_ok = view_ok.to(dtype=torch.float32).sum()
        per_view = torch.where(view_ok, err_v, err_v.new_zeros(()))
        loss = torch.where(n_ok > 0.0, per_view.sum() / n_ok.clamp(min=1.0), zero_anchor)
        return loss + zero_anchor


def compute_vol_unik3d_v2_depth_loss(
    inv_rho_c: Tensor,
    inv_rho_f: Tensor,
    c_mid: Tensor,
    R_mid: Tensor,
    depth_m_ctx: Optional[Tensor],
    conf_m_ctx: Optional[Tensor],
    c2w_ctx: Tensor,
    s_cal: Tensor,
    w_cons_ctx: Optional[Tensor] = None,
    *,
    rho_min: float = 0.5,
    rho_max: float = 15.0,
    deadzone: float = 0.12,
    conf_tau: float = 0.02,
    dirs_ctx: Optional[Tensor] = None,
    clamp_near_nadir: bool = False,
    r_coarse: int = 64,
    sup_c_floor: float = 0.0,
) -> Tensor:
    """Single-scale metric deadzone 3D-volume UniK3D v2 depth loss (0 GT depth, NO scale elimination).

    Uses ``deadzone`` in log space (at ``0.12``, exact ratio bounds ``[exp(-0.12), exp(0.12)]`` =
    ``[-11.31%, +12.75%]``). Clamps ONLY the Stage-A coarse target to its farthest reachable bin
    center ``d_c_max = 1 / (inv_lo + 0.5 * (inv_hi - inv_lo) / r_coarse)`` (``39.1437 m`` at
    ``r_coarse=64, [0.5, 100]``), while keeping Stage-B ``inv_rho_f`` supervised over full ``[rho_min, rho_max]``.
    """
    r_min = _validate_pos_depth_param("rho_min", rho_min)
    r_max = _validate_pos_depth_param("rho_max", rho_max)
    if r_max <= r_min:
        raise ValueError(f"rho_max ({r_max}) must be > rho_min ({r_min})")
    if isinstance(r_coarse, bool) or not isinstance(r_coarse, numbers.Integral) or int(r_coarse) < 1:
        raise ValueError(f"r_coarse must be a positive integer, got {r_coarse!r}")
    c_floor = _validate_nonneg_loss_param("sup_c_floor", sup_c_floor)
    if c_floor > 1.0:
        raise ValueError(f"sup_c_floor must be in [0.0, 1.0], got {sup_c_floor!r}")
    r_c = int(r_coarse)
    with torch.cuda.amp.autocast(enabled=False):
        inv_c_f, inv_f_f = inv_rho_c.float(), inv_rho_f.float()
        zero_anchor = inv_c_f.sum() * 0.0 + inv_f_f.sum() * 0.0
        h_out, w_out = inv_f_f.shape[-2], inv_f_f.shape[-1]
        h_c, w_c = inv_c_f.shape[-2], inv_c_f.shape[-1]
        if h_c <= 0 or w_c <= 0 or h_out % h_c != 0 or w_out % w_c != 0 or (h_out // h_c) != (w_out // w_c):
            raise ValueError(f"inv_rho_f {(h_out, w_out)} must be isotropic multiple of inv_rho_c {(h_c, w_c)}")
        if depth_m_ctx is None:
            return zero_anchor

        valid_2d, c_2d = map_unik3d_confidence(depth_m_ctx, conf_m_ctx, conf_tau=conf_tau)
        dm_f = depth_m_ctx.float().detach()
        b_dim = int(dm_f.shape[0])
        s_b = s_cal.float().detach().view(1).expand(b_dim) if s_cal.numel() == 1 else s_cal.float().detach().reshape(b_dim)
        dm_cal = dm_f * s_b.view(b_dim, *([1] * (dm_f.ndim - 1)))

        view_shape = (*valid_2d.shape[:2], *([1] * (valid_2d.ndim - 2)))
        if c_floor > 0.0:
            floor_t = c_2d.new_full((), c_floor)
            c_eff = torch.where(valid_2d, torch.maximum(c_2d, floor_t), torch.zeros_like(c_2d))
        else:
            c_eff = c_2d
        valid_c = valid_2d & (c_eff > 0.05)
        valid_z = torch.where(valid_c.flatten(2).any(dim=2).view(view_shape), valid_c, valid_2d)
        if w_cons_ctx is not None and tuple(w_cons_ctx.shape) == tuple(c_2d.shape):
            w_f = w_cons_ctx.float().detach()
            if c_floor > 0.0:
                w_safe = torch.where(torch.isfinite(w_f), w_f, torch.zeros_like(w_f))
                w_eff = torch.where(valid_2d, torch.maximum(w_safe, w_safe.new_full((), c_floor)), torch.zeros_like(w_safe))
            else:
                w_eff = w_f
            valid_w = valid_2d & (w_eff > 0.05)
            valid_z = torch.where(valid_w.flatten(2).any(dim=2).view(view_shape), valid_w, valid_z)

        if clamp_near_nadir:
            near_target = min(r_min + 1e-3, 0.5 * (r_min + r_max))
            near_mask = valid_z & torch.isfinite(dm_cal) & (dm_cal > 0.10) & (dm_cal <= r_min)
            dm_cal = torch.where(near_mask, dm_cal.new_full((), near_target), dm_cal)

        zb_128, val_128 = zbuffer_context_gt_to_mid(
            dm_cal, valid_z, c2w_ctx, c_mid, R_mid, H_out=h_out, W_out=w_out,
            rho_min=r_min, rho_max=r_max, dirs=dirs_ctx,
        )
        if not val_128.any():
            return zero_anchor

        zb_in = torch.where(val_128, zb_128, torch.zeros_like(zb_128)).unsqueeze(1)
        w_zb = val_128.to(dtype=torch.float32).unsqueeze(1)
        inv_lo, inv_hi = 1.0 / r_max, 1.0 / r_min
        inv_c_min = inv_lo + 0.5 * (inv_hi - inv_lo) / float(r_c)
        d_c_max = 1.0 / inv_c_min
        zb_c = zb_in.clamp(max=d_c_max)
        d_c = (1.0 / circular_upsample_2d(inv_c_f, scale=h_out // h_c).clamp(min=inv_lo, max=inv_hi)).unsqueeze(1)
        d_f = (1.0 / inv_f_f.clamp(min=inv_lo, max=inv_hi)).unsqueeze(1)
        l_dc = compute_deadzone_metric_unik3d_loss(d_c, zb_c, w_zb, min_depth=r_min, rho_max=r_max, deadzone=deadzone)
        l_df = compute_deadzone_metric_unik3d_loss(d_f, zb_in, w_zb, min_depth=r_min, rho_max=r_max, deadzone=deadzone)
        return 0.9 * l_dc + 1.0 * l_df + zero_anchor
