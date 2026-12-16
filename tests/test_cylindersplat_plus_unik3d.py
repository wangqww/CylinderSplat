"""Unit, end-to-end CUDA, config, and 2-rank DDP tests for CylinderSplat+ UniK3D v2 (0-GT self-cal + deadzone loss)."""

import importlib
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import REPO_ROOT, import_models, load_by_path
from tools import switches

torch = pytest.importorskip("torch")
import torch.nn.functional as F

ENTRIES_TABLE = load_by_path("configs/entries.py", "cylindersplat_plus_entries_unik3d")
PLUS_ENTRIES = ENTRIES_TABLE.PLUS_ENTRIES


def _make_exact_room_views(
    c2w_list,
    *,
    h: int = 128,
    w: int = 256,
    room_bounds=((-3.2, 3.2), (-1.6, 2.0), (-2.8, 3.6)),
    device: str = "cpu",
    max_depth: float = 100.0,
):
    """Render geometrically exact multi-view ERP RGB + radial depth inside a textured 3D box room."""
    from model.vol_hero.cyl_ops import build_unit_rays_mid

    dirs, _, _ = build_unit_rays_mid(h, w, device=device, dtype=torch.float32)  # [H, W, 3]
    c2ws = torch.stack(c2w_list, dim=0).to(device=device, dtype=torch.float32)  # [V, 4, 4]
    v = int(c2ws.shape[0])
    lo = torch.tensor([b[0] for b in room_bounds], device=device, dtype=torch.float32)
    hi = torch.tensor([b[1] for b in room_bounds], device=device, dtype=torch.float32)

    imgs, depths = [], []
    for vi in range(v):
        r = c2ws[vi, :3, :3]
        t = c2ws[vi, :3, 3]
        dw = torch.einsum("ij,hwj->hwi", r, dirs)  # [H, W, 3]
        # Exact analytic ray-AABB exit distance from interior camera position t (handles signed dw cleanly)
        dw_safe = torch.where(dw.abs() > 1e-6, dw, dw.new_full((), 1e-6))
        inv_d = 1.0 / dw_safe
        t_lo = (lo - t) * inv_d
        t_hi = (hi - t) * inv_d
        t_pos = torch.where(dw > 0, t_hi, t_lo)
        t_pos = torch.where(dw.abs() > 1e-6, t_pos, torch.full_like(t_pos, 1e6))
        d_true = t_pos.amin(dim=-1).clamp(min=0.2, max=float(max_depth))  # [H, W]
        pw = t.view(1, 1, 3) + dw * d_true.unsqueeze(-1)
        # Smooth, rich 3D procedural RGB texture in [0, 1]
        r_ch = 0.5 + 0.45 * torch.sin(1.9 * pw[..., 0] + 0.7 * pw[..., 2]) * torch.cos(1.3 * pw[..., 1])
        g_ch = 0.5 + 0.45 * torch.cos(1.5 * pw[..., 2] - 0.9 * pw[..., 0]) * torch.sin(1.7 * pw[..., 1] + 0.5)
        b_ch = 0.5 + 0.45 * torch.sin(2.3 * pw[..., 1] + 1.1 * pw[..., 0] - 0.8 * pw[..., 2])
        rgb = torch.stack((r_ch, g_ch, b_ch), dim=0).clamp(0.0, 1.0)
        imgs.append(rgb)
        depths.append(d_true.unsqueeze(0))
    return torch.stack(imgs, dim=0), c2ws, torch.stack(depths, dim=0)


def _pose(tx: float, ty: float = 0.0, tz: float = 0.0, yaw: float = 0.0) -> torch.Tensor:
    c, s = math.cos(yaw), math.sin(yaw)
    m = torch.eye(4, dtype=torch.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def _select_idle_cuda_devices(min_needed: int = 2) -> list[int]:
    if not torch.cuda.is_available():
        return []
    n_vis = torch.cuda.device_count()
    if n_vis < min_needed:
        return []
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return list(range(n_vis))[:min_needed]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        rows = sorted(
            (int(p.split(",")[1].strip()), int(p.split(",")[0].strip()))
            for p in out.strip().splitlines()
            if p.strip()
        )
        # Prefer GPUs with the most free VRAM (>= 8 GiB free)
        return [idx for free_mb, idx in reversed(rows) if idx < n_vis and free_mb >= 8000][:min_needed]
    except Exception:
        return list(range(n_vis))[:min_needed]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_batch_no_gt(
    bs: int = 1,
    v_ctx: int = 2,
    v_out: int = 3,
    h: int = 256,
    w: int = 512,
    device: str = "cpu",
    seed: int = 1111,
    zero_baseline: bool = False,
    textured: bool = True,
    s_true: float = 0.80,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    xs_out = torch.linspace(-0.35, 0.35, v_out)
    ctx_sel = [v_out // 2] if v_ctx == 1 else ([0, v_out - 1] if v_ctx == 2 else list(range(v_ctx)))
    if textured and not zero_baseline:
        pose_list = [_pose(float(xs_out[vi].item()), 0.05 * (vi - 1), 0.08 * (vi - 1), 0.1 * (vi - 1)) for vi in range(v_out)]
        imgs_v, c2w_v, d_true_v = _make_exact_room_views(pose_list, h=h, w=w, device=device)
        imgs_tgt = imgs_v.unsqueeze(0).expand(bs, -1, -1, -1, -1).clone()
        c2w_tgt = c2w_v.unsqueeze(0).expand(bs, -1, -1, -1).clone()
        imgs_ctx = imgs_tgt[:, ctx_sel].clone()
        c2w_ctx = c2w_tgt[:, ctx_sel].clone()
        depth_m_ctx = (d_true_v[ctx_sel] / float(s_true)).unsqueeze(0).expand(bs, -1, -1, -1, -1).clone()
        depth_m_ctx[:, :, :, :8, :12] = 0.0
    else:
        imgs_ctx = torch.rand(bs, v_ctx, 3, h, w, generator=gen).to(device)
        imgs_tgt = torch.rand(bs, v_out, 3, h, w, generator=gen).to(device)
        c2w_tgt = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(bs, v_out, 1, 1)
        for vi in range(v_out):
            c2w_tgt[:, vi, 0, 3] = 0.0 if zero_baseline else xs_out[vi]
        c2w_ctx = c2w_tgt[:, ctx_sel].clone().to(device)
        c2w_tgt = c2w_tgt.to(device)
        rows = torch.linspace(0.0, math.pi, h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)
        cols = torch.linspace(0.0, 2.0 * math.pi, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)
        depth_base = (2.2 + 0.7 * torch.sin(rows) + 0.25 * torch.cos(2.0 * cols)).clamp(0.6, 10.0)
        depth_m_ctx = (depth_base * 1.25).expand(bs, v_ctx, 1, h, w).clone()
        depth_m_ctx[:, :, :, :8, :12] = 0.0
    fov = torch.full((bs, v_out), math.pi / 2.0, dtype=torch.float32, device=device)
    conf_m_ctx = (0.005 + 0.02 * torch.rand(bs, v_ctx, 1, h, w, generator=gen)).to(device)
    return {
        "inputs": {"rgb": imgs_ctx},
        "inputs_pix": {
            "c2w": c2w_ctx,
            "depth_m": depth_m_ctx,
            "conf_m": conf_m_ctx,
        },
        "inputs_vol": {"w2i": torch.inverse(c2w_ctx)},
        "outputs": {
            "rgb": imgs_tgt,
            "c2w": c2w_tgt,
            "fovx": fov,
            "fovy": fov,
            "depth": None,
            "depth_m": None,
            "depth_gt": None,
            "mask_gt": None,
        },
        "scene": ["m3d_0.5"] * bs,
    }


# ---------------------------------------------------------------------------
# 1. calibrate_unik3d_scale_v2: exact scale recovery + stereo consistency + edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_true", [0.78, 1.15])
def test_calibrate_unik3d_scale_v2_synthetic_recovery(s_true):
    from model.vol_hero.cyl_triplane_net import calibrate_unik3d_scale_v2

    imgs_v, c2ws_v, d_true_v = _make_exact_room_views([_pose(-0.40, 0.0, 0.0, 0.0), _pose(0.40, 0.10, 0.15, 0.2)])
    imgs = imgs_v.unsqueeze(0)
    c2ws = c2ws_v.unsqueeze(0)
    # UniK3D has scale bias 1 / s_true so true scale factor is s_true
    dm = (d_true_v / float(s_true)).unsqueeze(0)
    cm = torch.full_like(dm, 0.008)

    s_cal, w_cons, has_cal = calibrate_unik3d_scale_v2(imgs, c2ws, dm, cm)
    assert tuple(s_cal.shape) == (1, 1)
    assert tuple(w_cons.shape) == (1, 2, 1, 128, 256)
    assert tuple(has_cal.shape) == (1,) and bool(has_cal[0].item()) is True
    rel_err = abs(float(s_cal[0, 0].item()) - s_true) / s_true
    assert rel_err < 0.02, f"Expected <2% error for s_true={s_true}, got s_cal={s_cal[0,0].item():.4f} ({rel_err*100:.2f}%)"
    assert torch.isfinite(w_cons).all() and (w_cons >= 0.0).all() and (w_cons <= 1.0).all()
    assert float(w_cons.mean().item()) > 0.4

    # Corrupt a depth patch in view 0 and verify stereo consistency w_cons drops strongly there
    dm_bad = dm.clone()
    dm_bad[:, 0, :, 48:80, 96:160] *= 2.5
    _, w_cons_bad, has_cal_bad = calibrate_unik3d_scale_v2(imgs, c2ws, dm_bad, cm)
    assert bool(has_cal_bad[0].item()) is True
    w_clean_region = float(w_cons_bad[:, 0, :, 48:80, 16:64].mean().item())
    w_bad_region = float(w_cons_bad[:, 0, :, 54:74, 104:152].mean().item())
    assert w_bad_region < 0.25 * w_clean_region, f"Expected corrupt patch downweighted: bad={w_bad_region:.4f} vs clean={w_clean_region:.4f}"


def test_calibrate_unik3d_scale_v2_edge_cases_and_v3():
    from model.vol_hero.cyl_triplane_net import calibrate_unik3d_scale_v2
    from model.vol_hero.losses_vol import map_unik3d_confidence

    # V=3 exact scale recovery (s_true=0.82)
    imgs3, c2ws3, d3 = _make_exact_room_views([_pose(-0.4, 0.0, 0.0), _pose(0.4, 0.0, 0.1), _pose(0.0, 0.15, -0.45, -0.15)])
    s_cal3, w_cons3, has_cal3 = calibrate_unik3d_scale_v2(
        imgs3.unsqueeze(0), c2ws3.unsqueeze(0), (d3 / 0.82).unsqueeze(0), torch.full_like(d3, 0.01).unsqueeze(0)
    )
    assert bool(has_cal3[0].item()) is True
    assert abs(float(s_cal3[0, 0].item()) - 0.82) / 0.82 < 0.02
    assert tuple(w_cons3.shape) == (1, 3, 1, 128, 256)

    # V=1 graceful fallback
    dm1 = d3[:1].unsqueeze(0)
    cm1 = torch.full_like(dm1, 0.01)
    _, c_norm1 = map_unik3d_confidence(dm1, cm1, conf_tau=0.02)
    s1, w1, hc1 = calibrate_unik3d_scale_v2(imgs3[:1].unsqueeze(0), c2ws3[:1].unsqueeze(0), dm1, cm1)
    assert bool(hc1[0].item()) is False and float(s1[0, 0].item()) == 1.0
    assert torch.allclose(w1, c_norm1, atol=1e-6)

    # Zero-baseline identical poses -> fallback
    c2w_same = c2ws3[:1].repeat(2, 1, 1).unsqueeze(0)
    s_zb, w_zb, hc_zb = calibrate_unik3d_scale_v2(imgs3[:2].unsqueeze(0), c2w_same, d3[:2].unsqueeze(0), torch.full_like(d3[:2], 0.01).unsqueeze(0))
    assert bool(hc_zb[0].item()) is False and float(s_zb[0, 0].item()) == 1.0 and torch.isfinite(w_zb).all()

    # All-zero depth_m -> fallback
    s_z0, w_z0, hc_z0 = calibrate_unik3d_scale_v2(imgs3[:2].unsqueeze(0), c2ws3[:2].unsqueeze(0), torch.zeros_like(d3[:2]).unsqueeze(0), torch.full_like(d3[:2], 0.01).unsqueeze(0))
    assert bool(hc_z0[0].item()) is False and float(s_z0[0, 0].item()) == 1.0 and float(w_z0.abs().max().item()) == 0.0

    # Partial NaN & all-NaN conf_m -> finite, no crash
    cm_nan = torch.full_like(d3[:2], 0.01).unsqueeze(0)
    cm_nan[:, :, :, :20, :20] = float("nan")
    s_pn, w_pn, hc_pn = calibrate_unik3d_scale_v2(imgs3[:2].unsqueeze(0), c2ws3[:2].unsqueeze(0), (d3[:2] / 0.90).unsqueeze(0), cm_nan)
    assert bool(hc_pn[0].item()) is True and torch.isfinite(s_pn).all() and torch.isfinite(w_pn).all()
    assert float(w_pn[:, :, :, :20, :20].abs().max().item()) == 0.0

    cm_all_nan = torch.full_like(cm_nan, float("nan"))
    s_an, w_an, hc_an = calibrate_unik3d_scale_v2(imgs3[:2].unsqueeze(0), c2ws3[:2].unsqueeze(0), d3[:2].unsqueeze(0), cm_all_nan)
    assert bool(hc_an[0].item()) is False and float(s_an[0, 0].item()) == 1.0 and torch.isfinite(w_an).all()

    # depth_m=None -> fallback
    s_none, w_none, hc_none = calibrate_unik3d_scale_v2(imgs3[:2].unsqueeze(0), c2ws3[:2].unsqueeze(0), None, None)
    assert bool(hc_none[0].item()) is False and float(s_none[0, 0].item()) == 1.0 and torch.all(w_none == 1.0)


# ---------------------------------------------------------------------------
# 2. compute_deadzone_metric_unik3d_loss: zero grad in ±12%, restoring grad outside
# ---------------------------------------------------------------------------


def test_compute_deadzone_metric_unik3d_loss():
    from model.vol_hero.losses_vol import compute_deadzone_metric_unik3d_loss

    u = torch.linspace(1.0, 5.0, 2 * 32 * 32).view(1, 2, 1, 32, 32)
    w = torch.ones_like(u)

    # Strictly inside ±12% log deadzone: exact 0 loss & exact 0 grad
    for mult in (math.exp(0.08), math.exp(-0.08), 1.0):
        pred = (u * mult).detach().clone().requires_grad_(True)
        loss = compute_deadzone_metric_unik3d_loss(pred, u, w, deadzone=0.12)
        assert loss.item() == 0.0
        loss.backward()
        assert torch.all(pred.grad == 0.0)

    # 2.0x scale blowup: strong restoring positive grad (pulls pred DOWN toward u)
    pred_hi = (u * 2.0).detach().clone().requires_grad_(True)
    loss_hi = compute_deadzone_metric_unik3d_loss(pred_hi, u, w, deadzone=0.12)
    assert math.isclose(loss_hi.item(), math.log(2.0) - 0.12, rel_tol=1e-4)
    loss_hi.backward()
    assert torch.isfinite(pred_hi.grad).all() and (pred_hi.grad > 0.0).all()

    # 0.5x scale collapse: strong restoring negative grad (pushes pred UP toward u)
    pred_lo = (u * 0.5).detach().clone().requires_grad_(True)
    loss_lo = compute_deadzone_metric_unik3d_loss(pred_lo, u, w, deadzone=0.12)
    assert math.isclose(loss_lo.item(), math.log(2.0) - 0.12, rel_tol=1e-4)
    loss_lo.backward()
    assert torch.isfinite(pred_lo.grad).all() and (pred_lo.grad < 0.0).all()

    # Empty mask -> DDP-safe zero with finite zero grad
    pred_emp = (u * 2.0).detach().clone().requires_grad_(True)
    loss_emp = compute_deadzone_metric_unik3d_loss(pred_emp, torch.zeros_like(u), w, deadzone=0.12)
    assert loss_emp.item() == 0.0
    loss_emp.backward()
    assert torch.isfinite(pred_emp.grad).all() and pred_emp.grad.abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 3. compute_vol_unik3d_v2_depth_loss: single-scale Z-buffer & DDP safety
# ---------------------------------------------------------------------------


def test_compute_vol_unik3d_v2_depth_loss():
    from model.vol_hero.cyl_ops import zbuffer_context_gt_to_mid
    from model.vol_hero.cyl_triplane_net import _compute_mid_frame_v
    from model.vol_hero.losses_vol import compute_vol_unik3d_v2_depth_loss

    imgs_v, c2ws_v, d_true_v = _make_exact_room_views([_pose(-0.35), _pose(0.35)], h=64, w=128)
    c2w_ctx = c2ws_v.unsqueeze(0)
    c_mid, r_mid, _, _ = _compute_mid_frame_v(c2w_ctx)
    s_true = 0.80
    dm_ctx = (d_true_v / s_true).unsqueeze(0)  # [1, 2, 1, 64, 128]
    cm_ctx = torch.full_like(dm_ctx, 0.01)
    s_cal = torch.tensor([[s_true]], dtype=torch.float32)

    zb_true, val_true = zbuffer_context_gt_to_mid(
        d_true_v.unsqueeze(0), torch.ones_like(dm_ctx, dtype=torch.bool), c2w_ctx, c_mid, r_mid, H_out=64, W_out=128, rho_min=0.5, rho_max=15.0
    )
    assert val_true.any()

    # Matching calibrated depth -> ~0 loss
    inv_f = (1.0 / zb_true.clamp(0.5, 15.0)).detach().clone().requires_grad_(True)
    inv_c = F.avg_pool2d(inv_f.detach(), 2).clone().requires_grad_(True)
    l_ok = compute_vol_unik3d_v2_depth_loss(inv_c, inv_f, c_mid, r_mid, dm_ctx, cm_ctx, c2w_ctx, s_cal, deadzone=0.12)
    assert l_ok.item() < 0.05

    # 2x scale error (inv_rho halved -> depth doubled) -> strong restoring loss & grads
    inv_f_bad = (0.5 / zb_true.clamp(0.5, 15.0)).clamp(1.0 / 15.0, 2.0).detach().clone().requires_grad_(True)
    inv_c_bad = F.avg_pool2d(inv_f_bad.detach(), 2).clone().requires_grad_(True)
    l_bad = compute_vol_unik3d_v2_depth_loss(inv_c_bad, inv_f_bad, c_mid, r_mid, dm_ctx, cm_ctx, c2w_ctx, s_cal, deadzone=0.12)
    assert l_bad.item() > 0.3
    l_bad.backward()
    assert torch.isfinite(inv_c_bad.grad).all() and torch.isfinite(inv_f_bad.grad).all()
    assert inv_f_bad.grad.abs().max().item() > 0.0 and inv_c_bad.grad.abs().max().item() > 0.0

    # High-conf fallback (all c_2d < 0.05 -> falls back to valid_2d cleanly)
    l_fb = compute_vol_unik3d_v2_depth_loss(
        inv_c_bad.detach().clone().requires_grad_(True),
        inv_f_bad.detach().clone().requires_grad_(True),
        c_mid, r_mid, dm_ctx, torch.full_like(cm_ctx, 5.0), c2w_ctx, s_cal, deadzone=0.12,
    )
    assert l_fb.item() > 0.3

    # Empty mask -> DDP-safe zero with zero finite grads on BOTH inv_rho_c and inv_rho_f
    ic_e = inv_c_bad.detach().clone().requires_grad_(True)
    if_e = inv_f_bad.detach().clone().requires_grad_(True)
    l_emp = compute_vol_unik3d_v2_depth_loss(ic_e, if_e, c_mid, r_mid, torch.zeros_like(dm_ctx), cm_ctx, c2w_ctx, s_cal)
    assert l_emp.item() == 0.0
    l_emp.backward()
    assert ic_e.grad is not None and if_e.grad is not None
    assert ic_e.grad.abs().max().item() == 0.0 and if_e.grad.abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. Config validation + End-to-end CUDA OmniGaussianCylTriPlane (unik3d_v2)
# ---------------------------------------------------------------------------


def test_unik3d_v2_config_and_registration():
    config = pytest.importorskip("mmengine.config")
    import_models()
    rel = "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py"
    abs_path = os.path.join(REPO_ROOT, rel)
    src = Path(abs_path).read_text()
    assert src.index("_base_") < src.index("import os")
    assert rel in PLUS_ENTRIES["plus_mp3d_double_256"]["configs"]

    cfg = config.Config.fromfile(abs_path)
    assert cfg.exp_name == "cylindersplat_plus_mp3d_double_256x512"
    assert cfg.model.type == "OmniGaussianCylTriPlane"
    assert cfg.model.use_unik3d_prior is True and cfg.model.use_unik3d_self_cal is True
    assert cfg.model.depth_supervision == "unik3d_v2"
    assert math.isclose(cfg.model.unik3d_deadzone, 0.12, abs_tol=1e-9)
    assert cfg.dataset_params.batch_size_train == 7 and cfg.max_epochs == 18 and cfg.seed == 1111
    assert cfg.load_gt_depth_train is False and cfg.dataset_params.load_gt_depth_train is False
    assert cfg.dataset_params.fix_opengl_pose is True
    assert math.isclose(cfg.lr, 9.354e-4, rel_tol=1e-6)
    sw = switches.apply(cfg, [])
    assert sw["ddp_forward"] is True and sw["pixel_branch_low_lr"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx", [2, 1])
def test_cuda_end_to_end_unik3d_v2_curriculum_and_zero_gt(v_ctx):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None,
        use_unik3d_prior=True,
        use_unik3d_self_cal=True,
        depth_supervision="unik3d_v2",
        unik3d_deadzone=0.12,
        unik3d_decay_frac=0.35,
        unik3d_decay_floor=0.15,
        w_lpips=0.0,
    ).to(dev)
    batch = _make_batch_no_gt(bs=1, v_ctx=v_ctx, v_out=3, device=str(dev), seed=420 + v_ctx)

    # Check curriculum decay at iter=0, mid-decay, and post-decay (iter_end=10000)
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss0, terms0, *_ = m(batch, split="train", iter=0, iter_end=10000)
    assert torch.isfinite(loss0)
    assert math.isclose(terms0["train/uni_decay"], 1.0, abs_tol=1e-6)
    assert "train/s_cal" in terms0 and "train/has_cal_frac" in terms0
    assert terms0["train/has_cal_frac"] == 1.0
    if v_ctx == 1:
        assert "train/loss_s_uni" in terms0 and math.isfinite(terms0["train/loss_s_uni"])
    else:
        assert "train/loss_s_uni" not in terms0
    loss0.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused params in unik3d_v2 (V={v_ctx}): {unused}"
    non_fin = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert non_fin == [], f"Non-finite grads in unik3d_v2 (V={v_ctx}): {non_fin}"
    assert m.vol_net.log_scale_uni.grad is not None and torch.isfinite(m.vol_net.log_scale_uni.grad).all()

    with torch.no_grad():
        _, terms_mid, *_ = m(batch, split="train", iter=1750, iter_end=10000)
        _, terms_end, *_ = m(batch, split="train", iter=10000, iter_end=10000)
    assert math.isclose(terms_mid["train/uni_decay"], 0.575, abs_tol=1e-4)
    assert math.isclose(terms_end["train/uni_decay"], 0.15, abs_tol=1e-6)

    # Verify forward_test NEVER touches GT depth (corrupt depth_gt/mask_gt -> bit-identical preds)
    m.eval()
    b_corrupt = {
        **batch,
        "inputs_pix": {
            **batch["inputs_pix"],
            "depth_gt": torch.full((1, v_ctx, 1, 256, 512), float("nan"), device=dev),
            "mask_gt": torch.zeros((1, v_ctx, 1, 256, 512), dtype=torch.bool, device=dev),
        },
        "outputs": {
            **batch["outputs"],
            "depth_gt": torch.full((1, 3, 1, 256, 512), 1e9, device=dev),
            "mask_gt": torch.zeros((1, 3, 1, 256, 512), dtype=torch.bool, device=dev),
        },
    }
    with torch.no_grad():
        p1, _ = m.forward_test(batch, render_mode="fuse")
        p2, _ = m.forward_test(b_corrupt, render_mode="fuse")
    for k in ("img", "depth", "gaussian"):
        assert torch.equal(p1[k], p2[k]), f"GT depth leaked into forward_test unik3d_v2 (V={v_ctx}, {k})"


# ---------------------------------------------------------------------------
# 5. 2-rank NCCL DDP smoke test (mixed has_cal across ranks, find_unused_parameters=False)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available() or len(_select_idle_cuda_devices(2)) < 2, reason="Need 2 idle CUDA GPUs")
def test_cuda_2rank_nccl_ddp_unik3d_v2(tmp_path):
    devs = _select_idle_cuda_devices(2)
    port = _free_port()
    script = tmp_path / "ddp_unik3d_v2_smoke.py"
    script.write_text(
        f"""
import math, os, sys, torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0, {REPO_ROOT!r})
from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

dist.init_process_group(backend="nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank)
dev = torch.device(f"cuda:{{rank}}")

torch.manual_seed(1111)
m = OmniGaussianCylTriPlane(
    pansplat_ckpt=None, use_unik3d_prior=True, use_unik3d_self_cal=True,
    depth_supervision="unik3d_v2", unik3d_deadzone=0.12, w_lpips=0.0,
).to(dev)
ddp = DDP(m, device_ids=[rank], find_unused_parameters=False)
(opt,) = m.configure_optimizers(1e-3)

# Rank 0: textured room views with valid 2-view baseline (has_cal=True); Rank 1: zero baseline (has_cal=False) -> mixed DDP stress!
from tests.test_cylindersplat_plus_unik3d import _make_exact_room_views, _pose
if rank == 0:
    imgs_v, c2w_v, d_v = _make_exact_room_views([_pose(-0.35, 0.0, 0.0), _pose(0.0, 0.0, 0.0), _pose(0.35, 0.08, 0.1, 0.12)], h=256, w=512, device=str(dev))
    imgs_tgt = imgs_v.unsqueeze(0)
    c2w_tgt = c2w_v.unsqueeze(0)
    imgs_ctx = imgs_tgt[:, [0, 2]].clone()
    c2w_ctx = c2w_tgt[:, [0, 2]].clone()
    d_m = (d_v[[0, 2]] / 0.80).unsqueeze(0).clone()
    d_m[:, :, :, :8, :8] = 0.0
else:
    gen = torch.Generator(device="cpu").manual_seed(200 + rank)
    imgs_ctx = torch.rand(1, 2, 3, 256, 512, generator=gen).to(dev)
    imgs_tgt = torch.rand(1, 3, 3, 256, 512, generator=gen).to(dev)
    c2w_tgt = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1).to(dev)
    c2w_ctx = c2w_tgt[:, [0, 2]].clone()
    d_m = torch.full((1, 2, 1, 256, 512), 3.0, device=dev)
    d_m[:, :, :, :8, :8] = 0.0
fov = torch.full((1, 3), math.pi / 2.0, device=dev)
c_m = torch.full_like(d_m, 0.01)
batch = {{
    "inputs": {{"rgb": imgs_ctx}},
    "inputs_pix": {{"c2w": c2w_ctx, "depth_m": d_m, "conf_m": c_m}},
    "inputs_vol": {{"w2i": torch.inverse(c2w_ctx)}},
    "outputs": {{"rgb": imgs_tgt, "c2w": c2w_tgt, "fovx": fov, "fovy": fov}},
    "scene": ["m3d_0.5"],
}}
for step in range(2):
    opt.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, *_ = ddp(batch, split="train", iter=step * 500, iter_end=10000)
    assert torch.isfinite(loss), f"non-finite loss on rank {{rank}}"
    assert terms["train/has_cal_frac"] == (1.0 if rank == 0 else 0.0)
    loss.backward()
    opt.step()

w = m.vol_net.log_scale_uni.detach().clone()
w0 = w.clone()
dist.broadcast(w0, src=0)
assert torch.equal(w, w0), "log_scale_uni desync!"
w_p = m.vol_net.coarse_prob_head.weight.detach().clone()
w_p0 = w_p.clone()
dist.broadcast(w_p0, src=0)
assert torch.equal(w_p, w_p0), "coarse_prob_head desync!"
dist.destroy_process_group()
print(f"DDP_UNIK3D_V2_OK {{rank}}", flush=True)
"""
    )
    torch.cuda.empty_cache()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f"{devs[0]},{devs[1]}", OMP_NUM_THREADS="2")
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", f"--master_port={port}", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"DDP failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DDP_UNIK3D_V2_OK 0" in proc.stdout and "DDP_UNIK3D_V2_OK 1" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Single-view (V=1) train-only 0-GT UniK3D v2 calibration, config, zero-leakage & DDP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_true", [0.78, 1.15])
def test_calibrate_unik3d_scale_v1_train_synthetic_recovery(s_true):
    from model.vol_hero import calibrate_unik3d_scale_v1_train

    # View 1 is center context (x=0), views 0 and 2 are novel targets (x=-0.40, +0.40)
    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-0.40, 0.0, -0.10, -0.15), _pose(0.0, 0.0, 0.0, 0.0), _pose(0.40, 0.10, 0.15, 0.20)]
    )
    ctx_img = imgs_v[1:2].unsqueeze(0)
    ctx_c2w = c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / float(s_true)).unsqueeze(0)
    ctx_cm = torch.full_like(ctx_dm, 0.008)
    tgt_imgs = imgs_v[[0, 2]].unsqueeze(0)
    tgt_c2ws = c2ws_v[[0, 2]].unsqueeze(0)

    s_tr, w_cons, has_cal = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, ctx_cm, tgt_imgs, tgt_c2ws)
    assert tuple(s_tr.shape) == (1, 1)
    assert tuple(w_cons.shape) == (1, 1, 1, 128, 256)
    assert tuple(has_cal.shape) == (1,) and bool(has_cal[0].item()) is True
    rel_err = abs(float(s_tr[0, 0].item()) - s_true) / s_true
    assert rel_err < 0.02, f"Expected <2% error for s_true={s_true}, got s_tr={s_tr[0,0].item():.4f} ({rel_err*100:.2f}%)"
    assert torch.isfinite(w_cons).all() and (w_cons >= 0.0).all() and (w_cons <= 1.0).all()
    assert float(w_cons.mean().item()) > 0.4

    # Corrupt a depth patch on a finite room wall and verify photometric consistency w_cons strongly downweights it
    dm_bad = ctx_dm.clone()
    dm_bad[:, 0, :, 48:80, 108:156] *= 2.2
    _, w_cons_bad, has_cal_bad = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, dm_bad, ctx_cm, tgt_imgs, tgt_c2ws)
    assert bool(has_cal_bad[0].item()) is True
    w_clean = float(w_cons_bad[:, 0, :, 48:80, 168:216].mean().item())
    w_bad = float(w_cons_bad[:, 0, :, 54:74, 114:150].mean().item())
    assert w_bad < 0.60 * w_clean, f"Expected corrupt patch downweighted: bad={w_bad:.4f} vs clean={w_clean:.4f}"


def test_calibrate_unik3d_scale_v1_train_edge_cases():
    from model.vol_hero import calibrate_unik3d_scale_v1_train, map_unik3d_confidence

    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-0.40, 0.0, 0.0), _pose(0.0, 0.0, 0.0), _pose(0.40, 0.0, 0.1)]
    )
    ctx_img = imgs_v[1:2].unsqueeze(0)
    ctx_c2w = c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / 0.85).unsqueeze(0)
    ctx_cm = torch.full_like(ctx_dm, 0.01)
    tgt_imgs = imgs_v[[0, 2]].unsqueeze(0)
    tgt_c2ws = c2ws_v[[0, 2]].unsqueeze(0)
    _, c_norm = map_unik3d_confidence(ctx_dm, ctx_cm, conf_tau=0.02)

    # Empty targets -> fallback to s=1.0, w_cons=c_norm
    s_e, w_e, hc_e = calibrate_unik3d_scale_v1_train(
        ctx_img, ctx_c2w, ctx_dm, ctx_cm, tgt_imgs[:, :0], tgt_c2ws[:, :0]
    )
    assert bool(hc_e[0].item()) is False and float(s_e[0, 0].item()) == 1.0 and torch.allclose(w_e, c_norm, atol=1e-6)

    # depth_m=None -> fallback to ones
    s_n, w_n, hc_n = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, None, None, tgt_imgs, tgt_c2ws)
    assert bool(hc_n[0].item()) is False and float(s_n[0, 0].item()) == 1.0 and torch.all(w_n == 1.0)

    # Zero-baseline identical poses -> fallback
    tgt_c2w_same = ctx_c2w.repeat(1, 2, 1, 1)
    s_zb, w_zb, hc_zb = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, ctx_cm, tgt_imgs, tgt_c2w_same)
    assert bool(hc_zb[0].item()) is False and float(s_zb[0, 0].item()) == 1.0 and torch.allclose(w_zb, c_norm, atol=1e-6)

    # All-zero depth_m -> fallback
    s_z0, w_z0, hc_z0 = calibrate_unik3d_scale_v1_train(
        ctx_img, ctx_c2w, torch.zeros_like(ctx_dm), ctx_cm, tgt_imgs, tgt_c2ws
    )
    assert bool(hc_z0[0].item()) is False and float(s_z0[0, 0].item()) == 1.0 and float(w_z0.abs().max().item()) == 0.0

    # Partial NaN & all-NaN conf_m -> finite, no crash
    cm_pnan = ctx_cm.clone()
    cm_pnan[:, :, :, :20, :20] = float("nan")
    s_pn, w_pn, hc_pn = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, cm_pnan, tgt_imgs, tgt_c2ws)
    assert bool(hc_pn[0].item()) is True and torch.isfinite(s_pn).all() and torch.isfinite(w_pn).all()
    assert float(w_pn[:, :, :, :20, :20].abs().max().item()) == 0.0

    cm_anan = torch.full_like(ctx_cm, float("nan"))
    s_an, w_an, hc_an = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, cm_anan, tgt_imgs, tgt_c2ws)
    assert bool(hc_an[0].item()) is False and float(s_an[0, 0].item()) == 1.0 and torch.isfinite(w_an).all()


def test_s1_unik3d_v2_config_and_registration():
    config = pytest.importorskip("mmengine.config")
    import_models()
    rel = "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py"
    abs_path = os.path.join(REPO_ROOT, rel)
    src = Path(abs_path).read_text()
    assert src.index("_base_") < src.index("import os")
    assert rel in PLUS_ENTRIES["plus_mp3d_single_256"]["configs"]

    cfg = config.Config.fromfile(abs_path)
    assert cfg.exp_name == "cylindersplat_plus_mp3d_single_256x512"
    assert cfg.model.type == "OmniGaussianCylTriPlane"
    assert cfg.model.use_unik3d_prior is True and cfg.model.use_unik3d_self_cal is True
    assert cfg.model.depth_supervision == "unik3d_v2"
    assert math.isclose(cfg.model.unik3d_deadzone, 0.12, abs_tol=1e-9)
    assert math.isclose(cfg.model.unik3d_decay_frac, 0.35, abs_tol=1e-9)
    assert math.isclose(cfg.model.unik3d_decay_floor, 0.15, abs_tol=1e-9)
    assert math.isclose(cfg.model.w_pix_sparse, 1.0e-4, rel_tol=1e-9)
    assert math.isclose(cfg.model.w_s_uni_reg, 0.05, rel_tol=1e-9)
    assert cfg.max_epochs == 18 and cfg.max_train_steps == 10008 and cfg.seed == 1111
    assert cfg.dataset_params.batch_size_train == 9
    assert cfg.load_gt_depth_train is False and cfg.dataset_params.load_gt_depth_train is False
    assert cfg.dataset_params.skip_mono_cube is False and cfg.dataset_params.skip_unused_depths is False
    assert cfg.dataset_params.fix_opengl_pose is True
    assert math.isclose(cfg.lr, 1.061e-3, rel_tol=1e-6)
    sw = switches.apply(cfg, [])
    assert sw["ddp_forward"] is True and sw["pixel_branch_low_lr"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_v1_train_log_scale_uni_grad_and_strict_zero_leakage(monkeypatch):
    import model.omni_gs_cyl_triplane as og_mod
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    torch.manual_seed(1111)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None,
        use_unik3d_prior=True,
        use_unik3d_self_cal=True,
        depth_supervision="unik3d_v2",
        unik3d_deadzone=0.12,
        w_pix_sparse=1.0e-4,
        w_s_uni_reg=0.05,
        w_lpips=0.0,
    ).to(dev)

    # Geometrically exact 256x512 room views with s_true=0.78, ctx=[1], out=[0,1,2], ctx_depth_gt=None
    s_true = 0.78
    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-0.40, 0.0, -0.10, -0.15), _pose(0.0, 0.0, 0.0, 0.0), _pose(0.40, 0.10, 0.15, 0.20)],
        h=256,
        w=512,
        device=str(dev),
    )
    ctx_c2w = c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / s_true).unsqueeze(0)
    ctx_cm = torch.full_like(ctx_dm, 0.008)
    fov = torch.full((1, 3), math.pi / 2.0, dtype=torch.float32, device=dev)
    batch_v1 = {
        "inputs": {"rgb": imgs_v[1:2].unsqueeze(0)},
        "inputs_pix": {"c2w": ctx_c2w, "depth_m": ctx_dm, "conf_m": ctx_cm},
        "inputs_vol": {"w2i": torch.inverse(ctx_c2w)},
        "outputs": {
            "rgb": imgs_v.unsqueeze(0),
            "c2w": c2ws_v.unsqueeze(0),
            "fovx": fov,
            "fovy": fov,
            "depth": None,
            "depth_m": None,
            "depth_gt": None,
            "mask_gt": None,
        },
        "scene": ["m3d_0.5"],
    }

    # 1. V=1 train step: recovers s_train ~ 0.78 and produces finite non-zero log_scale_uni.grad moving s_uni toward s_train
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, *_ = m(batch_v1, split="train", iter=0, iter_end=10008)
    assert torch.isfinite(loss)
    assert terms["train/has_cal_frac"] == 1.0
    assert abs(terms["train/s_cal"] - s_true) / s_true < 0.02
    assert terms["train/loss_s_uni"] > 0.02
    loss.backward()
    g_uni = m.vol_net.log_scale_uni.grad
    assert g_uni is not None and torch.isfinite(g_uni).all() and float(g_uni.abs().item()) > 0.0
    # s_uni starts at 1.0 > s_train (~0.78), so dL/d(log_scale_uni) > 0 pulls s_uni DOWN toward s_train
    assert float(g_uni.item()) > 0.0, f"Expected positive grad pulling s_uni=1.0 toward s_train={terms['train/s_cal']:.3f}, got {g_uni.item()}"

    # 2. STRICT ZERO-LEAKAGE: val, forward_test, and V=2 train MUST NEVER call calibrate_unik3d_scale_v1_train
    def _forbid(*args, **kwargs):
        raise AssertionError("calibrate_unik3d_scale_v1_train must NEVER be called in val/test or V>=2!")

    monkeypatch.setattr(og_mod, "calibrate_unik3d_scale_v1_train", _forbid)
    m.eval()
    with torch.no_grad():
        _, terms_val, *_ = m(batch_v1, split="val", iter=0, iter_end=10008)
        assert terms_val["val/has_cal_frac"] == 0.0
        assert "val/loss_s_uni" not in terms_val
        preds, _ = m.forward_test(batch_v1, render_mode="fuse")
        assert torch.isfinite(preds["img"]).all() and torch.isfinite(preds["depth"]).all()

    # V=2 train must also skip calibrate_unik3d_scale_v1_train completely
    batch_v2 = _make_batch_no_gt(bs=1, v_ctx=2, v_out=3, device=str(dev), seed=777)
    m.train()
    with torch.no_grad():
        _, terms_v2, *_ = m(batch_v2, split="train", iter=0, iter_end=10008)
    assert terms_v2["train/has_cal_frac"] == 1.0 and "train/loss_s_uni" not in terms_v2


@pytest.mark.skipif(not torch.cuda.is_available() or len(_select_idle_cuda_devices(2)) < 2, reason="Need 2 idle CUDA GPUs")
def test_cuda_2rank_nccl_ddp_v1_unik3d_v2(tmp_path):
    devs = _select_idle_cuda_devices(2)
    port = _free_port()
    script = tmp_path / "ddp_v1_unik3d_v2_smoke.py"
    script.write_text(
        f"""
import math, os, sys, torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0, {REPO_ROOT!r})
from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

dist.init_process_group(backend="nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank)
dev = torch.device(f"cuda:{{rank}}")

torch.manual_seed(1111)
m = OmniGaussianCylTriPlane(
    pansplat_ckpt=None, use_unik3d_prior=True, use_unik3d_self_cal=True,
    depth_supervision="unik3d_v2", unik3d_deadzone=0.12,
    w_pix_sparse=1.0e-4, w_s_uni_reg=0.05, w_lpips=0.0,
).to(dev)
ddp = DDP(m, device_ids=[rank], find_unused_parameters=False)
(opt,) = m.configure_optimizers(1e-3)

# Rank 0: textured room views with valid V=1 novel baselines (has_cal=True); Rank 1: zero baseline (has_cal=False) -> mixed DDP V=1 stress!
from tests.test_cylindersplat_plus_unik3d import _make_exact_room_views, _pose
if rank == 0:
    imgs_v, c2w_v, d_v = _make_exact_room_views([_pose(-0.35, 0.0, -0.08, -0.1), _pose(0.0, 0.0, 0.0), _pose(0.35, 0.08, 0.1, 0.12)], h=256, w=512, device=str(dev))
    imgs_tgt = imgs_v.unsqueeze(0)
    c2w_tgt = c2w_v.unsqueeze(0)
    imgs_ctx = imgs_tgt[:, 1:2].clone()
    c2w_ctx = c2w_tgt[:, 1:2].clone()
    d_m = (d_v[1:2] / 0.80).unsqueeze(0).clone()
    d_m[:, :, :, :8, :8] = 0.0
else:
    gen = torch.Generator(device="cpu").manual_seed(300 + rank)
    imgs_ctx = torch.rand(1, 1, 3, 256, 512, generator=gen).to(dev)
    imgs_tgt = torch.rand(1, 3, 3, 256, 512, generator=gen).to(dev)
    c2w_tgt = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1).to(dev)
    c2w_ctx = c2w_tgt[:, 1:2].clone()
    d_m = torch.full((1, 1, 1, 256, 512), 3.0, device=dev)
    d_m[:, :, :, :8, :8] = 0.0
fov = torch.full((1, 3), math.pi / 2.0, device=dev)
c_m = torch.full_like(d_m, 0.01)
batch = {{
    "inputs": {{"rgb": imgs_ctx}},
    "inputs_pix": {{"c2w": c2w_ctx, "depth_m": d_m, "conf_m": c_m}},
    "inputs_vol": {{"w2i": torch.inverse(c2w_ctx)}},
    "outputs": {{"rgb": imgs_tgt, "c2w": c2w_tgt, "fovx": fov, "fovy": fov}},
    "scene": ["m3d_0.5"],
}}
for step in range(2):
    opt.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, *_ = ddp(batch, split="train", iter=step * 500, iter_end=10008)
    assert torch.isfinite(loss), f"non-finite loss on rank {{rank}}"
    assert terms["train/has_cal_frac"] == (1.0 if rank == 0 else 0.0)
    assert "train/loss_s_uni" in terms
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused params on rank {{rank}}: {{unused}}"
    opt.step()

w = m.vol_net.log_scale_uni.detach().clone()
w0 = w.clone()
dist.broadcast(w0, src=0)
assert torch.equal(w, w0), "log_scale_uni desync!"
w_p = m.vol_net.coarse_prob_head.weight.detach().clone()
w_p0 = w_p.clone()
dist.broadcast(w_p0, src=0)
assert torch.equal(w_p, w_p0), "coarse_prob_head desync!"
dist.destroy_process_group()
print(f"DDP_V1_UNIK3D_V2_OK {{rank}}", flush=True)
"""
    )
    torch.cuda.empty_cache()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f"{devs[0]},{devs[1]}", OMP_NUM_THREADS="2")
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", f"--master_port={port}", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"DDP V=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DDP_V1_UNIK3D_V2_OK 0" in proc.stdout and "DDP_V1_UNIK3D_V2_OK 1" in proc.stdout


# ---------------------------------------------------------------------------
# 7. Zero-touch GT, V=1 calibration gating, degenerate self-cal, bin ceiling & deadzone regressions
# ---------------------------------------------------------------------------


class _TrackingDict(dict):
    """Mapping subclass recording every key access via [], get(), in, pop(), setdefault()."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accessed = []

    def __getitem__(self, key):
        self.accessed.append(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accessed.append(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.accessed.append(key)
        return super().__contains__(key)

    def pop(self, key, *args):
        self.accessed.append(key)
        return super().pop(key, *args)

    def setdefault(self, key, default=None):
        self.accessed.append(key)
        return super().setdefault(key, default)


def test_zero_touch_gt_tracking_dict_and_all_4_mp3d_loaders(tmp_path, monkeypatch):
    """Verify 0 GT accesses in get_data(for_test=False) and all 4 MP3D loaders skip depth.png when load_gt_depth=False."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    # Part A: TrackingDict on inputs_pix & outputs under unik3d_v2 & unik3d
    for sup_mode in ("unik3d_v2", "unik3d"):
        m = OmniGaussianCylTriPlane(
            pansplat_ckpt=None,
            use_unik3d_prior=True,
            use_unik3d_self_cal=True,
            depth_supervision=sup_mode,
            w_lpips=0.0,
        )
        base = _make_batch_no_gt(bs=1, v_ctx=2, v_out=3, h=256, w=512, device="cpu", seed=123, textured=False)
        # Populate real GT tensors so any touch would be recorded
        td_pix = _TrackingDict(
            {
                **base["inputs_pix"],
                "depth_gt": torch.ones(1, 2, 1, 256, 512),
                "mask_gt": torch.ones(1, 2, 1, 256, 512, dtype=torch.bool),
            }
        )
        td_out = _TrackingDict(
            {
                **base["outputs"],
                "depth_gt": torch.ones(1, 3, 1, 256, 512),
                "mask_gt": torch.ones(1, 3, 1, 256, 512, dtype=torch.bool),
            }
        )
        tracked_batch = {**base, "inputs_pix": td_pix, "outputs": td_out}

        gd_tr = m.get_data(tracked_batch, for_test=False)
        assert "depth_gt" not in td_pix.accessed and "mask_gt" not in td_pix.accessed
        assert "depth_gt" not in td_out.accessed and "mask_gt" not in td_out.accessed
        assert gd_tr["ctx_depth_gt"] is None and gd_tr["ctx_mask_gt"] is None
        assert gd_tr["depth_gt"] is None and gd_tr["mask_gt"] is None

        # Eval (for_test=True): STILL 0 accesses on inputs_pix, reads outputs GT for eval metrics
        td_pix.accessed.clear()
        td_out.accessed.clear()
        gd_ev = m.get_data(tracked_batch, for_test=True)
        assert "depth_gt" not in td_pix.accessed and "mask_gt" not in td_pix.accessed
        assert gd_ev["ctx_depth_gt"] is None and gd_ev["ctx_mask_gt"] is None
        assert "depth_gt" in td_out.accessed and "mask_gt" in td_out.accessed
        assert gd_ev["depth_gt"] is not None and gd_ev["mask_gt"] is not None

    # Positive control: depth_supervision="gt" DOES access GT keys in get_data(for_test=False)
    m_gt = OmniGaussianCylTriPlane(pansplat_ckpt=None, depth_supervision="gt", w_lpips=0.0)
    td_pix_gt = _TrackingDict(
        {
            **base["inputs_pix"],
            "depth_gt": torch.ones(1, 2, 1, 256, 512),
            "mask_gt": torch.ones(1, 2, 1, 256, 512, dtype=torch.bool),
        }
    )
    td_out_gt = _TrackingDict(
        {
            **base["outputs"],
            "depth_gt": torch.ones(1, 3, 1, 256, 512),
            "mask_gt": torch.ones(1, 3, 1, 256, 512, dtype=torch.bool),
        }
    )
    gd_gt = m_gt.get_data({**base, "inputs_pix": td_pix_gt, "outputs": td_out_gt}, for_test=False)
    assert "depth_gt" in td_pix_gt.accessed and "depth_gt" in td_out_gt.accessed
    assert gd_gt["ctx_depth_gt"] is not None and gd_gt["depth_gt"] is not None

    # Part B: All 4 MP3D dataloaders NEVER open depth.png when load_gt_depth=False (even if depth.png is missing)
    opened_paths = []
    orig_open = Image.open

    def _spy_open(fp, *a, **kw):
        opened_paths.append(str(fp))
        return orig_open(fp, *a, **kw)

    monkeypatch.setattr(Image, "open", _spy_open)

    specs = [
        ("data.mp3d_dataloader_double_256", "png_render_train_1024x512_seq_len_3_m3d_dist_0.5", (256, 512), 2),
        ("data.mp3d_dataloader_single_256", "png_render_train_1024x512_seq_len_3_m3d_dist_0.5", (256, 512), 1),
        ("data.mp3d_dataloader_double_512", "png_render_train_1024x512_seq_len_3_m3d_dist_0.5", (512, 1024), 2),
        ("data.mp3d_dataloader_single_512", "png_render_train_1024x512_seq_len_3_m3d_dist_0.5", (512, 1024), 1),
    ]
    for mod_name, folder_name, (hh, ww), n_ctx in specs:
        mod = importlib.import_module(mod_name)
        root = tmp_path / mod_name.replace(".", "_")
        scene_dir = root / folder_name / "scene_000"
        for vi in range(3):
            vdir = scene_dir / f"{vi:02d}"
            vdir.mkdir(parents=True)
            # Small valid RGB/depth_anywhere/depth_metric/depth_conf, deliberately NO depth.png
            Image.new("RGB", (64, 32), color=(40 * vi, 80, 120)).save(vdir / "rgb.png")
            Image.new("L", (64, 32), color=90).save(vdir / "depth_anywhere.png")
            np.save(vdir / "depth_metric.npy", np.full((1, 32, 64), 3.0, dtype=np.float32))
            np.save(vdir / "depth_conf.npy", np.full((1, 32, 64), 0.01, dtype=np.float32))
            np.savetxt(vdir / "tran.txt", np.array([0.5 * (vi - 1), 0.0, 0.0], dtype=np.float32))
            np.savetxt(vdir / "rot.txt", np.eye(3, dtype=np.float32))
        monkeypatch.setattr(mod, "roots", [root])

        for bad in (1, 0, "false", None):
            with pytest.raises(ValueError, match="load_gt_depth must be a bool"):
                mod.DatasetMP3D(stage="train", load_gt_depth=bad)

        opened_paths.clear()
        ds = mod.DatasetMP3D(stage="train", load_gt_depth=False)
        item = ds[0]
        assert not any(p.endswith("depth.png") for p in opened_paths), f"{mod_name} opened depth.png: {opened_paths}"
        assert "depth_gt" not in item["inputs_pix"] and "mask_gt" not in item["inputs_pix"]
        assert "depth_gt" not in item["outputs"] and "mask_gt" not in item["outputs"]
        assert tuple(item["inputs"]["rgb"].shape) == (n_ctx, 3, hh, ww)
        # Verify factory accepts load_gt_depth=False cleanly
        dl = mod.load_MP3D_data(1, stage="train", load_gt_depth=False)
        assert dl.dataset.load_gt_depth is False

    # Part C: All 4 MP3D 0-GT CylinderSplat+ configs set load_gt_depth_train=False and fix_opengl_pose=True
    config = pytest.importorskip("mmengine.config")
    for rel in (
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py",
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py",
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py",
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_512x1024.py",
    ):
        cfg = config.Config.fromfile(os.path.join(REPO_ROOT, rel))
        assert cfg.load_gt_depth_train is False, rel
        assert cfg.dataset_params.load_gt_depth_train is False, rel
        assert cfg.dataset_params.fix_opengl_pose is True, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v1_train_cal_strictly_gated_on_training_and_split(monkeypatch):
    """eval();m(b), eval();m(b,'train'), and train();m(b,'val') ALL produce 0 calls to calibrate_unik3d_scale_v1_train."""
    import model.omni_gs_cyl_triplane as og_mod
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None,
        use_unik3d_prior=True,
        use_unik3d_self_cal=True,
        depth_supervision="unik3d_v2",
        w_lpips=0.0,
    ).to(dev)
    batch_v1 = _make_batch_no_gt(bs=1, v_ctx=1, v_out=3, h=256, w=512, device=str(dev), seed=202)

    calls = [0]
    orig_fn = og_mod.calibrate_unik3d_scale_v1_train

    def _spy(*a, **kw):
        calls[0] += 1
        return orig_fn(*a, **kw)

    monkeypatch.setattr(og_mod, "calibrate_unik3d_scale_v1_train", _spy)

    # 1. model.eval(); model(batch) -> 0 calls and "val/*" log keys
    m.eval()
    with torch.no_grad():
        _, terms_eval_default, *_ = m(batch_v1)
    assert calls[0] == 0
    assert any(k.startswith("val/") for k in terms_eval_default)
    assert not any(k.startswith("train/") for k in terms_eval_default)

    # 2. model.eval(); model(batch, split="train") -> 0 calls
    m.eval()
    with torch.no_grad():
        m(batch_v1, split="train")
    assert calls[0] == 0

    # 3. model.train(); model(batch, split="val") -> 0 calls
    m.train()
    with torch.no_grad():
        _, terms_tr_val, *_ = m(batch_v1, split="val")
    assert calls[0] == 0
    assert any(k.startswith("val/") for k in terms_tr_val)

    # 4. Positive control: model.train(); model(batch) -> 1 call and "train/*" log keys
    m.train()
    with torch.no_grad():
        _, terms_tr_def, *_ = m(batch_v1)
    assert calls[0] == 1
    assert any(k.startswith("train/") for k in terms_tr_def)


def test_degenerate_self_cal_pure_color_and_white_noise_rejected():
    """Pure-color constant-depth scenes and uncorrelated white noise return has_cal=False, s_cal=1.0."""
    from model.vol_hero.unik3d_self_cal import calibrate_unik3d_scale_v1_train, calibrate_unik3d_scale_v2

    h, w = 128, 256
    c2w_v2 = torch.stack([_pose(-0.25, 0.0, 0.0), _pose(0.25, 0.0, 0.0)], dim=0).unsqueeze(0)  # 0.5m baseline
    c2w_v1_ctx = _pose(0.0, 0.0, 0.0).view(1, 1, 4, 4)
    c2w_v1_tgt = torch.stack([_pose(-0.5, 0.0, 0.0), _pose(0.5, 0.0, 0.0)], dim=0).unsqueeze(0)

    # Pure-color (0.5) + constant depth (4.0m) degenerate input
    rgb_const_v2 = torch.full((1, 2, 3, h, w), 0.5, dtype=torch.float32)
    dm_const_v2 = torch.full((1, 2, 1, h, w), 4.0, dtype=torch.float32)
    cm_const_v2 = torch.full_like(dm_const_v2, 0.01)
    s2, _, hc2 = calibrate_unik3d_scale_v2(
        rgb_const_v2, c2w_v2, dm_const_v2, cm_const_v2,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0,
    )
    assert bool(hc2[0].item()) is False and float(s2[0, 0].item()) == 1.0

    rgb_const_ctx = torch.full((1, 1, 3, h, w), 0.5, dtype=torch.float32)
    dm_const_ctx = torch.full((1, 1, 1, h, w), 4.0, dtype=torch.float32)
    cm_const_ctx = torch.full_like(dm_const_ctx, 0.01)
    rgb_const_tgt = torch.full((1, 2, 3, h, w), 0.5, dtype=torch.float32)
    s1, _, hc1 = calibrate_unik3d_scale_v1_train(
        rgb_const_ctx, c2w_v1_ctx, dm_const_ctx, cm_const_ctx, rgb_const_tgt, c2w_v1_tgt,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0,
    )
    assert bool(hc1[0].item()) is False and float(s1[0, 0].item()) == 1.0

    # Uncorrelated white noise -> also rejected for both V=2 and V=1
    gen = torch.Generator(device="cpu").manual_seed(303)
    rgb_rand_v2 = torch.rand(1, 2, 3, h, w, generator=gen)
    s2_r, _, hc2_r = calibrate_unik3d_scale_v2(
        rgb_rand_v2, c2w_v2, dm_const_v2, cm_const_v2,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0,
    )
    assert bool(hc2_r[0].item()) is False and float(s2_r[0, 0].item()) == 1.0

    rgb_rand_ctx = torch.rand(1, 1, 3, h, w, generator=gen)
    rgb_rand_tgt = torch.rand(1, 2, 3, h, w, generator=gen)
    s1_r, _, hc1_r = calibrate_unik3d_scale_v1_train(
        rgb_rand_ctx, c2w_v1_ctx, dm_const_ctx, cm_const_ctx, rgb_rand_tgt, c2w_v1_tgt,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0,
    )
    assert bool(hc1_r[0].item()) is False and float(s1_r[0, 0].item()) == 1.0

    # Margin parameter validation
    for bad in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="min_cost_margin"):
            calibrate_unik3d_scale_v2(rgb_const_v2, c2w_v2, dm_const_v2, cm_const_v2, min_cost_margin=bad)
        with pytest.raises(ValueError, match="min_rel_margin"):
            calibrate_unik3d_scale_v1_train(
                rgb_const_ctx, c2w_v1_ctx, dm_const_ctx, cm_const_ctx, rgb_const_tgt, c2w_v1_tgt, min_rel_margin=bad
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_v1_degenerate_self_cal_zero_l_s_uni_loss_and_grad():
    """CUDA V=1: pure-color constant-depth batch yields has_cal=False, exact 0.0 l_s_uni, and 0 l_s_uni grad."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)

    h, w = 256, 512
    c2w_tgt = torch.stack([_pose(-0.5, 0.0, 0.0), _pose(0.0, 0.0, 0.0), _pose(0.5, 0.0, 0.0)], dim=0).unsqueeze(0).to(dev)
    c2w_ctx = c2w_tgt[:, 1:2].clone()
    fov = torch.full((1, 3), math.pi / 2.0, dtype=torch.float32, device=dev)
    batch_flat = {
        "inputs": {"rgb": torch.full((1, 1, 3, h, w), 0.5, dtype=torch.float32, device=dev)},
        "inputs_pix": {
            "c2w": c2w_ctx,
            "depth_m": torch.full((1, 1, 1, h, w), 4.0, dtype=torch.float32, device=dev),
            "conf_m": torch.full((1, 1, 1, h, w), 0.01, dtype=torch.float32, device=dev),
        },
        "inputs_vol": {"w2i": torch.inverse(c2w_ctx)},
        "outputs": {
            "rgb": torch.full((1, 3, 3, h, w), 0.5, dtype=torch.float32, device=dev),
            "c2w": c2w_tgt,
            "fovx": fov,
            "fovy": fov,
        },
        "scene": ["m3d_0.5"],
    }

    torch.manual_seed(1111)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None,
        use_unik3d_prior=True,
        use_unik3d_self_cal=True,
        self_cal_s_min=0.40,
        self_cal_s_max=1.80,
        self_cal_n_scales=41,
        self_cal_log_space=True,
        self_cal_d_max=60.0,
        depth_supervision="unik3d_v2",
        w_s_uni_reg=0.0,
        w_lpips=0.0,
    ).to(dev)
    # Set s_uni = 0.88 != 1.0 so an unmasked l_s_uni pulling toward 1.0 would yield huge loss & ~-255.7 grad at w=1000
    with torch.no_grad():
        m.vol_net.log_scale_uni.fill_(math.log(0.88))

    grads = {}
    for w_reg in (0.0, 1000.0):
        m.w_s_uni_reg = w_reg
        m.train()
        m.zero_grad(set_to_none=True)
        loss, terms, *_ = m(batch_flat, split="train", iter=0, iter_end=10000)
        assert terms["train/has_cal_frac"] == 0.0
        assert terms["train/loss_s_uni"] == 0.0
        assert terms["train/s_cal"] == pytest.approx(0.88, rel=1e-3)
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"Unused params: {unused}"
        grads[w_reg] = float(m.vol_net.log_scale_uni.grad.detach().item())

    # Exact zero contribution from l_s_uni (tiny <1e-4 CUDA atomic jitter vs ~255.7 if unmasked)
    assert abs(grads[1000.0] - grads[0.0]) < 1e-4, f"l_s_uni leaked grad: w=0 -> {grads[0.0]}, w=1000 -> {grads[1000.0]}"


def test_coarse_bin_ceiling_clamp_and_full_100m_stage_b():
    """Stage-A target clamps at d_c_max (39.1437m) while Stage-B retains full 100m supervision."""
    from model.vol_hero.losses_vol import compute_vol_unik3d_v2_depth_loss

    h_out, w_out = 64, 128
    r_coarse, rho_min, rho_max, deadzone = 64, 0.5, 100.0, 0.12
    inv_lo, inv_hi = 1.0 / rho_max, 1.0 / rho_min
    inv_c_min = inv_lo + 0.5 * (inv_hi - inv_lo) / float(r_coarse)
    d_c_max = 1.0 / inv_c_min
    assert d_c_max == pytest.approx(39.143731, rel=1e-5)

    c2w_ctx = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4)
    c_mid = torch.zeros(1, 3, dtype=torch.float32)
    r_mid = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    s_cal = torch.ones(1, 1, dtype=torch.float32)

    for bad_rc in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="r_coarse"):
            compute_vol_unik3d_v2_depth_loss(
                torch.full((1, 1, 32, 64), inv_c_min),
                torch.full((1, 1, h_out, w_out), inv_c_min),
                c_mid, r_mid,
                torch.full((1, 1, 1, h_out, w_out), 50.0),
                None, c2w_ctx, s_cal,
                rho_min=rho_min, rho_max=rho_max, deadzone=deadzone, r_coarse=bad_rc,
            )

    for d_true in (40.0, 45.0, 60.0, 90.0):
        dm = torch.full((1, 1, 1, h_out, w_out), d_true, dtype=torch.float32)

        # Case 1: d_c == d_c_max and d_f == d_true -> exact 0.0 loss & 0.0 grad on BOTH inv_c and inv_f
        inv_c = torch.full((1, 1, h_out // 2, w_out // 2), inv_c_min, dtype=torch.float32, requires_grad=True)
        inv_f = torch.full((1, 1, h_out, w_out), 1.0 / d_true, dtype=torch.float32, requires_grad=True)
        loss_zero = compute_vol_unik3d_v2_depth_loss(
            inv_c, inv_f, c_mid, r_mid, dm, None, c2w_ctx, s_cal,
            rho_min=rho_min, rho_max=rho_max, deadzone=deadzone, r_coarse=r_coarse,
        )
        assert float(loss_zero.item()) == 0.0, f"Expected 0.0 at {d_true}m, got {loss_zero.item()}"
        loss_zero.backward()
        assert float(inv_c.grad.abs().max().item()) == 0.0
        assert float(inv_f.grad.abs().max().item()) == 0.0

        # Case 2: d_c == d_c_max and d_f == d_c_max -> Stage-A stays 0-grad while Stage-B keeps full 100m supervision
        inv_c2 = torch.full((1, 1, h_out // 2, w_out // 2), inv_c_min, dtype=torch.float32, requires_grad=True)
        inv_f2 = torch.full((1, 1, h_out, w_out), inv_c_min, dtype=torch.float32, requires_grad=True)
        loss_sb = compute_vol_unik3d_v2_depth_loss(
            inv_c2, inv_f2, c_mid, r_mid, dm, None, c2w_ctx, s_cal,
            rho_min=rho_min, rho_max=rho_max, deadzone=deadzone, r_coarse=r_coarse,
        )
        expected_sb = max(0.0, abs(math.log(d_c_max / d_true)) - deadzone)
        assert float(loss_sb.item()) == pytest.approx(expected_sb, abs=1e-5), f"d_true={d_true}"
        loss_sb.backward()
        assert float(inv_c2.grad.abs().max().item()) == 0.0
        if expected_sb > 0.0:
            # inv_f2 = 1/d_c_max > 1/d_true -> positive grad pushes inv_f2 DOWN (depth UP toward d_true)
            assert float(inv_f2.grad.max().item()) > 0.0 and (inv_f2.grad >= 0.0).all()
        else:
            assert float(inv_f2.grad.abs().max().item()) == 0.0


def test_ray_box_exact_geometry_and_deadzone_ratio_bounds():
    """Exact 6-wall analytic ray-box intersection and deadzone=0.12 ratio bounds [exp(-0.12), exp(0.12)]."""
    from model.vol_hero.cyl_ops import build_unit_rays_mid
    from model.vol_hero.losses_vol import compute_deadzone_metric_unik3d_loss

    bounds = ((-16.0, 16.0), (-5.0, 12.0), (-18.0, 18.0))
    poses = [_pose(-1.6, 0.0, -0.2, -0.1), _pose(0.0, 0.0, 0.0, 0.0), _pose(1.6, 0.1, 0.25, 0.15)]
    _, c2ws, depths = _make_exact_room_views(poses, h=64, w=128, room_bounds=bounds, max_depth=100.0)
    assert float(depths.min().item()) < 5.2
    assert float(depths.max().item()) > 25.0  # strictly NOT clamped at 12.0m

    # Every hit point must lie strictly on one of the 6 box faces (proving both + and - ray components are exact)
    dirs, _, _ = build_unit_rays_mid(64, 128, device="cpu", dtype=torch.float32)
    lo = torch.tensor([b[0] for b in bounds], dtype=torch.float32)
    hi = torch.tensor([b[1] for b in bounds], dtype=torch.float32)
    for vi in range(len(poses)):
        dw = torch.einsum("ij,hwj->hwi", c2ws[vi, :3, :3], dirs)
        pw = c2ws[vi, :3, 3].view(1, 1, 3) + dw * depths[vi, 0].unsqueeze(-1)
        assert (pw >= lo - 1e-4).all() and (pw <= hi + 1e-4).all()
        dist_to_face = torch.minimum((pw - lo).abs(), (hi - pw).abs()).amin(dim=-1)
        assert float(dist_to_face.max().item()) < 1e-4
        # Verify ALL 6 walls (lo_x, hi_x, lo_y, hi_y, lo_z, hi_z) are actually hit
        for ax in range(3):
            assert bool(((pw[..., ax] - lo[ax]).abs() < 1e-3).any().item())
            assert bool(((pw[..., ax] - hi[ax]).abs() < 1e-3).any().item())

    # Exact deadzone=0.12 multiplicative ratio bounds [exp(-0.12), exp(0.12)]
    u = torch.full((1, 1, 1, 8, 8), 5.0)
    w = torch.ones_like(u)
    assert compute_deadzone_metric_unik3d_loss(u * math.exp(0.119), u, w, deadzone=0.12).item() == 0.0
    assert compute_deadzone_metric_unik3d_loss(u * math.exp(-0.119), u, w, deadzone=0.12).item() == 0.0
    assert compute_deadzone_metric_unik3d_loss(u * math.exp(0.13), u, w, deadzone=0.12).item() == pytest.approx(0.01, abs=1e-5)
    assert compute_deadzone_metric_unik3d_loss(u * math.exp(-0.13), u, w, deadzone=0.12).item() == pytest.approx(0.01, abs=1e-5)
