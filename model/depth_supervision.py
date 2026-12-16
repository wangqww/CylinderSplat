"""Ground-truth panoramic depth supervision and no-grad depth metrics.

Shared by Stage 1 (OmniGaussianCylinderPixel), Stage 2 (OmniGaussianCylinderVolume),
and Stage 3 (OmniGaussianCylinderAll). All computations and reductions run in FP32
so bf16/fp16 training never suffers reciprocal or sum rounding drift.
"""

import math
from typing import Dict, Optional

import torch


def compute_gt_depth_loss(
    pred_depth: torch.Tensor,
    depth_gt: torch.Tensor,
    mask_gt: torch.Tensor,
    *,
    loss_type: str = "inv_l1",
    ws_loss: bool = False,
    extra_mask: Optional[torch.Tensor] = None,
    pred_alpha: Optional[torch.Tensor] = None,
    min_alpha_valid: float = 0.0,
    min_pred_valid: float = 1e-3,
    min_pred_clamp: float = 0.2,
    max_pred_clamp: float = 15.0,
    min_gt_clamp: float = 0.45,
    max_gt_clamp: float = 10.0,
) -> torch.Tensor:
    """Compute FP32 masked ground-truth depth loss (inverse-depth L1 or direct L1).

    Clamps pred_depth and depth_gt before taking reciprocals so invalid zero-depth
    pixels can never create ``inf * 0 = NaN`` in forward or backward passes. When no
    pixels are valid, returns ``pred_depth.float().sum() * 0.0`` to keep the autograd
    graph connected and avoid DDP unused-parameter stalls.
    """
    if loss_type not in ("inv_l1", "l1"):
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected 'inv_l1' or 'l1'.")
    if min_gt_clamp > max_gt_clamp:
        raise ValueError(f"min_gt_clamp ({min_gt_clamp}) must be <= max_gt_clamp ({max_gt_clamp}).")
    if min_pred_clamp > max_pred_clamp:
        raise ValueError(f"min_pred_clamp ({min_pred_clamp}) must be <= max_pred_clamp ({max_pred_clamp}).")
    if loss_type == "inv_l1" and (min_pred_clamp <= 0.0 or min_gt_clamp <= 0.0):
        raise ValueError(
            f"inv_l1 requires positive clamp bounds; got min_pred_clamp={min_pred_clamp}, min_gt_clamp={min_gt_clamp}."
        )

    pred_f = pred_depth.float()
    gt_f = depth_gt.float()

    if gt_f.shape != pred_f.shape:
        raise ValueError(
            f"depth_gt shape {tuple(gt_f.shape)} does not match pred_depth shape {tuple(pred_f.shape)}."
        )

    valid = mask_gt.detach().bool() & (pred_f.detach() > min_pred_valid)
    if extra_mask is not None:
        valid = valid & (extra_mask.detach().float() > 0.5)
    if pred_alpha is not None and min_alpha_valid > 0.0:
        valid = valid & (pred_alpha.detach().float() >= min_alpha_valid)

    if valid.shape != pred_f.shape:
        raise ValueError(
            f"valid mask shape {tuple(valid.shape)} does not match pred_depth shape {tuple(pred_f.shape)}."
        )

    if not valid.any():
        return pred_f.sum() * 0.0

    gt_safe = gt_f.clamp(min=min_gt_clamp, max=max_gt_clamp)
    if loss_type == "inv_l1":
        pred_safe = pred_f.clamp(min=min_pred_clamp, max=max_pred_clamp)
        err = torch.abs(1.0 / pred_safe - 1.0 / gt_safe)
    else:
        err = torch.abs(pred_f.clamp(min=0.0, max=max_pred_clamp) - gt_safe)

    if ws_loss:
        height = err.shape[-2]
        rows = torch.arange(height, device=err.device, dtype=torch.float32)
        row_w = torch.sin((rows + 0.5) * (math.pi / height))[:, None]
        w_valid = row_w * valid.to(dtype=torch.float32)
    else:
        w_valid = valid.to(dtype=torch.float32)

    return (err * w_valid).sum() / w_valid.sum().clamp(min=1e-8)


@torch.no_grad()
def compute_depth_metrics_no_grad(
    pred_depth: torch.Tensor,
    depth_gt: torch.Tensor,
    mask_gt: torch.Tensor,
) -> Dict[str, float]:
    """Compute unaligned AbsRel and delta1 matching ``evaluate.py:depth_metrics`` in FP32.

    Averages inside ``mask_gt`` per view, then averages across views that have at least
    one valid GT pixel. Returns ``{}`` if no valid pixels exist.
    """
    pred_f = pred_depth.detach().float()
    gt_f = depth_gt.detach().float()
    mask_b = mask_gt.detach().bool()

    if pred_f.ndim == 5 and pred_f.shape[2] == 1:
        pred_f = pred_f.squeeze(2)
    if gt_f.ndim == 5 and gt_f.shape[2] == 1:
        gt_f = gt_f.squeeze(2)
    if mask_b.ndim == 5 and mask_b.shape[2] == 1:
        mask_b = mask_b.squeeze(2)

    if pred_f.ndim < 2 or not (pred_f.shape == gt_f.shape == mask_b.shape):
        raise ValueError(
            "pred_depth, depth_gt, and mask_gt must share the same [..., H, W] shape; got "
            f"{tuple(pred_f.shape)}, {tuple(gt_f.shape)}, {tuple(mask_b.shape)}."
        )

    mask_f = mask_b.float()
    valid_count = mask_f.sum(dim=(-2, -1))
    valid_views = valid_count > 0
    if not valid_views.any():
        return {}

    # Exact parity with evaluate.py:depth_metrics (lines 151-183)
    abs_diff = (gt_f - pred_f).abs()
    rel_err_map = (abs_diff / (gt_f + 1e-8)) * mask_f
    bv_abs = rel_err_map.sum(dim=(-2, -1)) / (valid_count + 1e-8)

    r1 = gt_f / (pred_f + 1e-8)
    r2 = pred_f / (gt_f + 1e-8)
    thresh = torch.max(r1, r2)
    delta1_correct = (thresh < 1.25) & mask_b
    bv_delta1 = delta1_correct.float().sum(dim=(-2, -1)) / (valid_count + 1e-8)

    return {
        "depth_absrel": float(bv_abs[valid_views].mean().item()),
        "depth_delta1": float(bv_delta1[valid_views].mean().item()),
    }
