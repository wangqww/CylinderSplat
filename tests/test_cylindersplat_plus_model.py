"""Comprehensive CPU + CUDA + 2-rank NCCL DDP + Latency test suite for CylinderSplat+ (OmniGaussianCylTriPlane).

Covers core model invariants:
1. LOC budgets (`cyl_triplane_net.py <= 465`, `omni_gs_cyl_triplane.py <= 560`), param counts,
   AST & module purity (ZERO 3D U-Net / `CylUNet3D*` / `AvgPool3d`, zero stride>1 convs, zero `F.pad`).
2. Cylinder coordinate round-trip & V-agnostic matching volume math identities (`V=1, 2, 3`).
3. UniK3D `depth_conf` verified sign (higher conf_m = higher uncertainty -> lower c_norm in [0, 1]),
   `depth_m <= 0.1` zero/NaN/Inf safety, toggleable `use_unik3d_prior`, learnable `log_scale_uni`.
4. Scale-invariant UniK3D loss invariance to global depth scaling (`1.22x` MP3D bias), empty-mask DDP safety,
   and strict zero GT depth reads in `depth_supervision="unik3d"`.
5. Bounded `vMF [10, 250]` (init 80, `wd=0.0` in `lr_scalars`), T1 tangent init `~0.65 * cell`, `w_lpips=0.045`.
6. CylinderSplat+ MP3D 256x512 configs (`cylindersplat_plus_mp3d_{double,single}_256x512.py`), `_base_` before
   `import os`, `fix_opengl_pose=True`, `switches.apply`, `PLUS_ENTRIES`, 3-group AdamW, optional strict 196-key
   PanSplat backbone load when `CYLINDERSPLAT_PANSPLAT_CKPT` is set.
7. CUDA FP32 & BF16 forward+backward for `V=1` single-view, `V=2` two-view, `V=3` multi-view,
   both `depth_supervision="gt"` and `"unik3d"` (`0` unused params!).
8. `forward_test` zero GT depth leakage (`V=2` and `V=1`, `fuse`/`vol_only`/`pix_only`).
9. Real 2-rank NCCL DDP `torchrun` (`find_unused_parameters=False`, GT & UniK3D supervision).
10. CUDA `B=1` inference latency sanity check for `OmniGaussianCylTriPlane`.
"""

import ast
import inspect
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT, import_models, load_by_path
from tests.test_entries_table import train_module
from tools import switches

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F

ENTRIES_TABLE = load_by_path("configs/entries.py", "cylindersplat_plus_entries_model")
PLUS_ENTRIES = ENTRIES_TABLE.PLUS_ENTRIES

CYL_PLUS_256_CONFIGS = (
    (
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py",
        "plus_mp3d_double_256",
        7,
        9.354e-4,
    ),
    (
        "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py",
        "plus_mp3d_single_256",
        9,
        1.061e-3,
    ),
)
PANSPLAT_CKPT = os.environ.get("CYLINDERSPLAT_PANSPLAT_CKPT", "")


def _make_batch(bs: int = 1, v_ctx: int = 2, v_out: int = 3, h: int = 256, w: int = 512, device: str = "cpu", seed: int = 1111):
    """Build synthetic V-agnostic batch (V_ctx=1 -> ctx at tgt[1]; V_ctx=2 -> tgt[0,-1]; V_ctx=3 -> tgt[0,1,2])."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    imgs_ctx = torch.rand(bs, v_ctx, 3, h, w, generator=gen).to(device)
    imgs_tgt = torch.rand(bs, v_out, 3, h, w, generator=gen).to(device)

    xs_out = torch.linspace(-0.25, 0.25, v_out)
    c2w_tgt = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(bs, v_out, 1, 1)
    for vi in range(v_out):
        c2w_tgt[:, vi, 0, 3] = xs_out[vi]
    if v_ctx == 1:
        ctx_sel = [v_out // 2]
    elif v_ctx == 2:
        ctx_sel = [0, v_out - 1]
    else:
        ctx_sel = list(range(min(v_ctx, v_out)))
    c2w_ctx = c2w_tgt[:, ctx_sel].clone()
    if len(ctx_sel) < v_ctx:
        extra = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(bs, v_ctx - len(ctx_sel), 1, 1)
        extra[:, :, 2, 3] = 0.2
        c2w_ctx = torch.cat((c2w_ctx, extra), dim=1)
    c2w_ctx, c2w_tgt = c2w_ctx.to(device), c2w_tgt.to(device)

    fov = torch.full((bs, v_out), math.pi / 2.0, dtype=torch.float32, device=device)
    rows = torch.linspace(0.0, math.pi, h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)
    cols = torch.linspace(0.0, 2.0 * math.pi, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)
    depth_base = (2.2 + 0.8 * torch.sin(rows) + 0.3 * torch.cos(2.0 * cols)).clamp(0.6, 10.0)
    depth_gt_ctx = depth_base.expand(bs, v_ctx, 1, h, w).clone()
    mask_gt_ctx = torch.ones((bs, v_ctx, 1, h, w), dtype=torch.bool, device=device)
    # Realistic UniK3D: +22% scale bias + ~5% zeros + realistic uncertainty conf_m (~0.01)
    depth_m_ctx = (depth_gt_ctx * 1.22).clone()
    depth_m_ctx[:, :, :, :12, :16] = 0.0
    conf_m_ctx = (0.006 + 0.025 * torch.rand(bs, v_ctx, 1, h, w, generator=gen)).to(device)
    depth_gt_tgt = depth_base.expand(bs, v_out, 1, h, w).clone()
    mask_gt_tgt = torch.ones((bs, v_out, 1, h, w), dtype=torch.bool, device=device)

    return {
        "inputs": {"rgb": imgs_ctx},
        "inputs_pix": {
            "c2w": c2w_ctx,
            "depth_gt": depth_gt_ctx,
            "mask_gt": mask_gt_ctx,
            "depth_m": depth_m_ctx,
            "conf_m": conf_m_ctx,
        },
        "inputs_vol": {"w2i": torch.inverse(c2w_ctx)},
        "outputs": {
            "rgb": imgs_tgt,
            "c2w": c2w_tgt,
            "fovx": fov,
            "fovy": fov,
            "depth": depth_gt_tgt.clone(),
            "depth_m": (depth_gt_tgt * 1.22).clone(),
            "conf_m": torch.full((bs, v_out, 1, h, w), 0.01, device=device),
            "depth_gt": depth_gt_tgt,
            "mask_gt": mask_gt_tgt,
        },
        "scene": ["m3d_0.5"] * bs,
    }


_CACHED_IDLE_GPUS: list[int] | None = None


def _select_idle_cuda_devices(min_needed: int = 2) -> list[int]:
    global _CACHED_IDLE_GPUS
    n_vis = torch.cuda.device_count()
    if n_vis < min_needed:
        return []
    if _CACHED_IDLE_GPUS is None:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
            _CACHED_IDLE_GPUS = list(range(n_vis))
        else:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                rows = sorted((int(p.split(",")[1].strip()), int(p.split(",")[0].strip())) for p in out.strip().splitlines() if p.strip())
                _CACHED_IDLE_GPUS = [idx for mem, idx in rows if idx < n_vis and mem < 4000]
            except Exception:
                _CACHED_IDLE_GPUS = list(range(n_vis))
    return _CACHED_IDLE_GPUS[:min_needed]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. LOC budgets, AST / module purity (ZERO 3D U-Net), param counts, biases
# ---------------------------------------------------------------------------


def test_loc_budgets_zero_3d_unet_and_param_counts():
    net_path = os.path.join(REPO_ROOT, "model", "vol_hero", "cyl_triplane_net.py")
    wrap_path = os.path.join(REPO_ROOT, "model", "omni_gs_cyl_triplane.py")
    net_src = Path(net_path).read_text()
    wrap_src = Path(wrap_path).read_text()
    net_loc, wrap_loc = len(net_src.splitlines()), len(wrap_src.splitlines())
    assert net_loc <= 465, f"cyl_triplane_net.py LOC {net_loc} > 465"
    assert wrap_loc <= 560, f"omni_gs_cyl_triplane.py LOC {wrap_loc} > 560"

    # ZERO 3D U-Net in source text & AST
    for forbidden in ("CylUNet3D", "AvgPool3d", "trilinear"):
        assert forbidden not in net_src, f"Forbidden 3D U-Net token {forbidden!r} found in cyl_triplane_net.py"
    tree = ast.parse(net_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "pad":
            raise AssertionError("F.pad must not appear in cyl_triplane_net.py (bf16 safety)")

    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m_uni = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision="gt", w_lpips=0.0)
    m_no = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=False, depth_supervision="gt", w_lpips=0.0)
    assert m_uni.vol_net.coarse_net.in_ch == 55
    assert m_no.vol_net.coarse_net.in_ch == 52
    assert m_no.vol_net.log_scale_uni is None

    # Verify ZERO 3D U-Net / AvgPool3d / stride>1 Conv inside CylTriPlaneNet
    for name, mod in m_uni.vol_net.named_modules():
        cls = type(mod).__name__
        assert "UNet3D" not in cls and cls != "AvgPool3d", f"Unexpected 3D U-Net module {name}: {cls}"
        if isinstance(mod, (nn.Conv2d, nn.Conv3d)):
            assert all(s == 1 for s in mod.stride), f"stride > 1 conv in CylTriPlaneNet: {name} stride={mod.stride}"

    # Verify head bias initializations: T1 tangent bias -0.55 (~0.65 * cell), op_bias +2.2, vMF [10, 250] init 80
    assert torch.allclose(m_uni.vol_net.t1_geom[-1].bias[2:5], torch.full((3,), -0.55))
    t1_tan_init = 0.25 + 1.10 * torch.sigmoid(m_uni.vol_net.t1_geom[-1].bias[2]).item()
    assert 0.64 < t1_tan_init < 0.67, f"Expected T1 tangent init ~0.65, got {t1_tan_init}"
    assert math.isclose(float(m_uni.vol_net.t1_app_head.bias[5].item()), 2.2, abs_tol=1e-6)
    assert math.isclose(float(m_uni.vol_net.get_vmf_beta().item()), 80.0, abs_tol=1e-4)
    assert m_uni.vol_net.vmf_beta_min == 10.0 and m_uni.vol_net.vmf_beta_max == 250.0
    sig = inspect.signature(OmniGaussianCylTriPlane.__init__).parameters
    assert math.isclose(sig["w_lpips"].default, 0.045, abs_tol=1e-9) and math.isclose(sig["w_ssim"].default, 0.04, abs_tol=1e-9)

    n_total = sum(p.numel() for p in m_uni.parameters() if p.requires_grad)
    assert 7_000_000 < n_total < 8_200_000, f"Unexpected param count: {n_total}"


# ---------------------------------------------------------------------------
# 2. Cylinder geometry, V-agnostic matching identities, UniK3D conf sign & safety
# ---------------------------------------------------------------------------


def test_cylinder_grid_roundtrip_and_v_agnostic_matching():
    from model.vol_hero.cyl_ops import project_and_sample_erp
    from model.vol_hero.cyl_triplane_net import CylTriPlaneNet, _compute_mid_frame_v

    net = CylTriPlaneNet(use_unik3d_prior=True, use_pix_lite=False)
    # Midpoint frame exactness at V=1
    ang = 0.4
    r0 = torch.tensor([[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]])
    c2w1 = torch.eye(4).view(1, 1, 4, 4).clone()
    c2w1[0, 0, :3, :3], c2w1[0, 0, :3, 3] = r0, torch.tensor([1.2, -0.3, 0.7])
    c_mid, r_mid, _, t_m2c = _compute_mid_frame_v(c2w1)
    assert torch.allclose(c_mid[0], c2w1[0, 0, :3, 3], atol=1e-6)
    assert torch.allclose(r_mid[0], r0, atol=1e-6)
    assert torch.allclose(t_m2c[0, 0], torch.eye(4), atol=1e-5)

    # Cylinder ray-query grid zero-phase round-trip check
    # Check an equatorial ray (row=32 -> phi ~ pi/2) at rho closest to 2.0m (u_r=0.5, u_z=0.5)
    pts_cyl = net.pts_cyl.view(64, 64, 128, 3)
    assert float(pts_cyl[0, 32, 0, 2].abs()) < 0.15  # inner radius ~0.08m
    assert float(pts_cyl[-1, 32, 0, 2].abs()) > 13.0  # outer radius ~14.7m
    # Sample a linear ramp u_r on O_rt and verify exact round-trip along rays
    o_rt = net.u_r_1d.view(1, 1, 64, 1).expand(1, 1, 64, 128).clone()
    rt_pad = torch.cat((o_rt[..., -1:], o_rt, o_rt[..., :1]), dim=-1)
    sampled_ur = F.grid_sample(rt_pad, net.coarse_net.grid_rt.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)
    sampled_ur = sampled_ur.view(64, 64, 128)
    rho_ray = (1.0 / net.inv_r_grid).view(64, 1, 1)
    true_r_xy = rho_ray * torch.sin(net.phi_c).unsqueeze(0)
    true_ur = true_r_xy / (true_r_xy + 2.0)
    in_bounds = (true_ur > 0.06) & (true_ur < 0.86)
    assert (sampled_ur[in_bounds] - true_ur[in_bounds]).abs().max().item() < 1e-5

    # V=1 matching volume analytical identities: corr_u=+1, l1_u=0, cos_tri_u=+1, abs_rel_d_u=0
    pts = net.pts_cyl[:256].unsqueeze(0)
    fm1 = torch.randn(1, 1, 64, 64, 128)
    fa1 = torch.randn(1, 1, 16, 64, 128)
    v1 = net._build_matching_volume_v(pts, t_m2c, fm1, fa1, 4, 8, 8, 8, 8, add_max=True, add_geom=True, add_unik3d=False)
    assert v1.shape == (1, 50, 4, 8, 8)
    assert torch.allclose(v1[:, :8], torch.ones_like(v1[:, :8]), atol=1e-5)
    assert torch.allclose(v1[:, 8:16], torch.zeros_like(v1[:, 8:16]), atol=1e-6)
    assert torch.allclose(v1[:, 48:49], torch.ones_like(v1[:, 48:49]), atol=1e-5)
    assert torch.allclose(v1[:, 49:50], torch.zeros_like(v1[:, 49:50]), atol=1e-6)

    # V=2 exact pairwise analytical identities (cosine corr, 0.5*L1, mean/max app, ray cos, abs_rel_d)
    c2w2 = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    c2w2[0, 0, 0, 3], c2w2[0, 1, 0, 3] = -0.25, 0.25
    _, _, _, t_m2c2 = _compute_mid_frame_v(c2w2)
    fm2, fa2 = torch.randn(1, 2, 64, 64, 128), torch.randn(1, 2, 16, 64, 128)
    v2 = net._build_matching_volume_v(pts, t_m2c2, fm2, fa2, 4, 8, 8, 8, 8, add_max=True, add_geom=True, add_unik3d=False)
    sampled, d_cam, dir_mid = project_and_sample_erp(pts, t_m2c2, torch.cat((fm2, fa2), dim=2))
    fm_s, fa_s = sampled[:, :, :64], sampled[:, :, 64:]
    g2 = F.normalize(fm_s.view(1, 2, 8, 8, 256), dim=3, eps=1e-6)
    exp_corr = (g2[:, 0] * g2[:, 1]).sum(dim=2).view(1, 8, 4, 8, 8)
    exp_l1 = (0.5 * (g2[:, 0] - g2[:, 1]).abs().mean(dim=2)).view(1, 8, 4, 8, 8)
    exp_mean_app = (0.5 * (fa_s[:, 0] + fa_s[:, 1])).view(1, 16, 4, 8, 8)
    exp_max_app = torch.maximum(fa_s[:, 0], fa_s[:, 1]).view(1, 16, 4, 8, 8)
    exp_cos = (dir_mid[:, 0] * dir_mid[:, 1]).sum(dim=-1).view(1, 1, 4, 8, 8)
    d_bar = 0.5 * (d_cam[:, 0] + d_cam[:, 1])
    exp_rel_d = (0.5 * (d_cam[:, 0] - d_cam[:, 1]).abs() / (d_bar + 1e-6)).view(1, 1, 4, 8, 8)
    assert torch.allclose(v2[:, :8], exp_corr, atol=1e-5)
    assert torch.allclose(v2[:, 8:16], exp_l1, atol=1e-5)
    assert torch.allclose(v2[:, 16:32], exp_mean_app, atol=1e-5)
    assert torch.allclose(v2[:, 32:48], exp_max_app, atol=1e-5)
    assert torch.allclose(v2[:, 48:49], exp_cos, atol=1e-5)
    assert torch.allclose(v2[:, 49:50], exp_rel_d, atol=1e-5)


def test_unik3d_conf_sign_zero_safety_and_scale_invariant_loss():
    from model.vol_hero.losses_vol import compute_scale_invariant_unik3d_loss, map_unik3d_confidence

    # Verified sign: higher depth_conf = higher error -> strictly LOWER c_norm in [0, 1]
    dm = torch.tensor([[[[2.0, 2.0, 2.0, 0.0, -1.0, float("nan")]]]])
    cm = torch.tensor([[[[0.005, 0.015, 0.060, 0.005, 0.005, 0.005]]]])
    valid, cn = map_unik3d_confidence(dm, cm, conf_tau=0.02)
    assert valid[0, 0, 0, :3].all() and not valid[0, 0, 0, 3:].any()
    assert cn[0, 0, 0, 0] > cn[0, 0, 0, 1] > cn[0, 0, 0, 2] > 0.0
    assert torch.all(cn[0, 0, 0, 3:] == 0.0)
    assert torch.isfinite(cn).all() and (cn >= 0.0).all() and (cn <= 1.0).all()

    # Scale-invariance of compute_scale_invariant_unik3d_loss: 1.22x MP3D bias -> exact 0 loss
    d_true = torch.linspace(0.8, 6.0, 64 * 64).view(1, 2, 1, 32, 64)
    d_pred = d_true.clone().requires_grad_(True)
    d_uni = d_true * 1.22
    d_uni[:, :, :, :4, :4] = 0.0  # zeros masked cleanly
    c_uni = torch.full_like(d_uni, 0.01)
    loss_exact = compute_scale_invariant_unik3d_loss(d_pred, d_uni, c_uni)
    assert loss_exact.item() < 1e-5
    loss_exact.backward()
    assert torch.isfinite(d_pred.grad).all()

    # Scale-invariant loss is invariant when scaling d_uni by arbitrary global factor (e.g. 1.22x vs 1.0x)
    d_pred2 = (d_true + 0.15 * torch.sin(d_true * 3.0)).detach().requires_grad_(True)
    l1 = compute_scale_invariant_unik3d_loss(d_pred2, d_true, c_uni, rho_max=15.0)
    l2 = compute_scale_invariant_unik3d_loss(d_pred2, d_true * 1.22, c_uni, rho_max=15.0)
    assert abs(l1.item() - l2.item()) < 1e-5

    # Empty / all-zero UniK3D mask -> DDP-safe zero with zero finite grad
    d_p3 = d_true.clone().requires_grad_(True)
    l_empty = compute_scale_invariant_unik3d_loss(d_p3, torch.zeros_like(d_true), c_uni)
    assert l_empty.item() == 0.0
    l_empty.backward()
    assert torch.isfinite(d_p3.grad).all() and d_p3.grad.abs().max().item() == 0.0


def test_vmf_bounds_and_optimizer_groups():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, use_pix_lite=True, w_lpips=0.0)
    # Bounded vMF in [10, 250] across extreme raw values
    with torch.no_grad():
        m.vol_net.vmf_raw.fill_(-100.0)
        assert math.isclose(float(m.vol_net.get_vmf_beta().item()), 10.0, abs_tol=1e-4)
        m.vol_net.vmf_raw.fill_(100.0)
        assert math.isclose(float(m.vol_net.get_vmf_beta().item()), 250.0, abs_tol=1e-4)

    groups = m.get_optimizer_param_groups(1.0e-3)
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"lr_vol", "lr_bb", "lr_scalars"}
    assert math.isclose(by_name["lr_bb"]["lr"], 1.5e-4, rel_tol=1e-6)
    assert by_name["lr_scalars"]["weight_decay"] == 0.0
    sc_ids = {id(p) for p in by_name["lr_scalars"]["params"]}
    assert sc_ids == {id(m.vol_net.vmf_raw), id(m.vol_net.log_scale_uni)}

    # Guard against invalid depth_supervision
    with pytest.raises(ValueError, match="depth_supervision"):
        OmniGaussianCylTriPlane(pansplat_ckpt=None, depth_supervision="bad", w_lpips=0.0)


@pytest.mark.parametrize("rel,entry_name,exp_bs,exp_lr", CYL_PLUS_256_CONFIGS)
def test_configs_registration_and_switches(rel, entry_name, exp_bs, exp_lr):
    config = pytest.importorskip("mmengine.config")
    import_models()
    abs_path = os.path.join(REPO_ROOT, rel)
    src = Path(abs_path).read_text()
    assert src.index("_base_") < src.index("import os"), f"{rel}: _base_ must precede import os"
    assert rel in PLUS_ENTRIES[entry_name]["configs"]

    cfg = config.Config.fromfile(abs_path)
    assert cfg.model.type == "OmniGaussianCylTriPlane"
    assert cfg.model.use_unik3d_prior is True
    assert cfg.model.depth_supervision == "unik3d_v2"
    assert cfg.model.vmf_beta_min == 10.0 and cfg.model.vmf_beta_max == 250.0 and cfg.model.vmf_beta_init == 80.0
    assert math.isclose(cfg.model.w_lpips, 0.045, abs_tol=1e-9) and math.isclose(cfg.model.w_ssim, 0.04, abs_tol=1e-9)
    assert cfg.dataset_params.skip_mono_cube is False and cfg.dataset_params.skip_unused_depths is False
    assert cfg.dataset_params.fix_opengl_pose is True
    assert cfg.dataset_params.batch_size_train == exp_bs and cfg.max_epochs == 18 and cfg.seed == 1111
    assert math.isclose(cfg.lr, exp_lr, rel_tol=1e-6)

    sw = switches.apply(cfg, [])
    assert sw["ddp_forward"] is True and sw["pixel_branch_low_lr"] is True
    assert sw["train_shuffle"] is True and sw["prune_invisible"] is True and sw["backbone_erp_convert"] is True

    # Verify OneCycleLR per-group max_lr works with configure_optimizers
    train = train_module()
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision="unik3d_v2", w_lpips=0.0)
    (opt,) = m.configure_optimizers(cfg.lr)
    sched = train.build_onecycle_scheduler(opt, cfg, list(range(10)), 2, per_group_max_lr=True)
    max_lrs = [g["max_lr"] for g in opt.param_groups]
    assert len(max_lrs) == 3
    assert math.isclose(max_lrs[1], cfg.lr * 0.15, rel_tol=1e-6)
    assert sched.total_steps == 10 * 2 + 100


@pytest.mark.skipif(not PANSPLAT_CKPT or not os.path.isfile(PANSPLAT_CKPT), reason="CYLINDERSPLAT_PANSPLAT_CKPT not set or not found")
def test_strict_pansplat_backbone_load():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m = OmniGaussianCylTriPlane(pansplat_ckpt=PANSPLAT_CKPT, w_lpips=0.0)
    m.init_weights()
    assert m._is_init is True
    # Custom head biases preserved after init_weights
    assert torch.allclose(m.vol_net.t1_geom[-1].bias[2:5], torch.full((3,), -0.55))


# ---------------------------------------------------------------------------
# 3. CUDA tests: V=1 / V=2 / V=3 forward+backward, FP32 & BF16, 0 GT depth leak
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx,v_out", [(1, 3), (2, 3), (3, 4)])
def test_cuda_v_agnostic_forward_backward(v_ctx, v_out):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision="gt", w_lpips=0.0).to(dev)
    batch = _make_batch(bs=1, v_ctx=v_ctx, v_out=v_out, device=str(dev), seed=1111 + v_ctx)

    m.train()
    m.zero_grad(set_to_none=True)
    loss, terms, rp_fuse, _, rp_vol, *_ = m(batch, split="train")
    assert torch.isfinite(loss)
    assert tuple(rp_fuse["image"].shape) == (1, v_out, 3, 256, 512)
    assert tuple(rp_vol["image"].shape) == (1, v_out, 3, 256, 512)
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"V={v_ctx} unused params: {unused}"
    non_fin = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert non_fin == [], f"V={v_ctx} non-finite grads: {non_fin}"
    assert m.vol_net.log_scale_uni.grad.abs().item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [None, torch.bfloat16])
@pytest.mark.parametrize("depth_sup", ["gt", "unik3d"])
def test_cuda_fp32_bf16_and_zero_gt_depth_in_unik3d(amp_dtype, depth_sup):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision=depth_sup, w_lpips=0.0).to(dev)
    batch = _make_batch(bs=1, v_ctx=2, v_out=3, device=str(dev), seed=2026)

    def _run_once(b_in):
        m.train()
        m.zero_grad(set_to_none=True)
        if amp_dtype is None:
            loss, terms, *_ = m(b_in, split="train")
        else:
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                loss, terms, *_ = m(b_in, split="train")
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"Unused params ({depth_sup}, {amp_dtype}): {unused}"
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
        return float(loss.detach().item()), m.vol_net.coarse_prob_head.weight.grad.detach().clone()

    l_clean, g_clean = _run_once(batch)
    if depth_sup == "unik3d" and amp_dtype is None:
        # Corrupt inputs_pix['depth_gt'] & mask_gt with NaN / 1e9 and verify BIT-IDENTICAL loss & grad
        b_corrupt = {
            **batch,
            "inputs_pix": {
                **batch["inputs_pix"],
                "depth_gt": torch.full_like(batch["inputs_pix"]["depth_gt"], float("nan")),
                "mask_gt": torch.zeros_like(batch["inputs_pix"]["mask_gt"]),
            },
            "outputs": {
                **batch["outputs"],
                "depth_gt": None,
                "mask_gt": None,
            },
        }
        l_corrupt, g_corrupt = _run_once(b_corrupt)
        assert l_clean == l_corrupt, f"unik3d touched depth_gt! {l_clean} != {l_corrupt}"
        assert torch.isfinite(g_corrupt).all() and torch.allclose(g_clean, g_corrupt, atol=1e-5, rtol=1e-4)
        # Also verify omitting depth_gt/mask_gt keys completely works identically
        b_no_gt = {
            **batch,
            "inputs_pix": {k: v for k, v in batch["inputs_pix"].items() if k not in ("depth_gt", "mask_gt")},
            "outputs": {k: v for k, v in batch["outputs"].items() if k not in ("depth_gt", "mask_gt")},
        }
        l_no_gt, g_no_gt = _run_once(b_no_gt)
        assert l_clean == l_no_gt and torch.allclose(g_clean, g_no_gt, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx", [1, 2])
def test_cuda_forward_test_zero_gt_leakage_and_modes(v_ctx):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision="unik3d", w_lpips=0.0).to(dev).eval()
    batch = _make_batch(bs=1, v_ctx=v_ctx, v_out=3, device=str(dev), seed=3030 + v_ctx)
    b_corrupt = {
        **batch,
        "inputs_pix": {**batch["inputs_pix"], "depth_gt": torch.full_like(batch["inputs_pix"]["depth_gt"], float("nan")), "mask_gt": None},
        "outputs": {**batch["outputs"], "depth_gt": torch.full_like(batch["outputs"]["depth_gt"], 1e9), "mask_gt": None},
    }
    with torch.no_grad():
        p_clean, _ = m.forward_test(batch, render_mode="fuse")
        p_corr, _ = m.forward_test(b_corrupt, render_mode="fuse")
        for k in ("img", "depth", "gaussian"):
            assert torch.equal(p_clean[k], p_corr[k]), f"GT depth leaked into forward_test (V={v_ctx}, {k})!"
        p_vol, _ = m.forward_test(batch, render_mode="vol_only")
        p_pix, _ = m.forward_test(batch, render_mode="pix_only")
        assert p_vol["gaussian"].shape[1] == 256 * 512 + 64 * 128
        assert p_pix["gaussian"].shape[1] == v_ctx * 256 * 512
        assert p_clean["gaussian"].shape[1] == p_vol["gaussian"].shape[1] + p_pix["gaussian"].shape[1]


# ---------------------------------------------------------------------------
# 4. Real 2-rank NCCL DDP torchrun smoke test (GT & UniK3D supervision)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available() or len(_select_idle_cuda_devices(2)) < 2, reason="Need 2 idle CUDA GPUs")
def test_cuda_2rank_nccl_ddp_torchrun(tmp_path):
    devs = _select_idle_cuda_devices(2)
    port = _free_port()
    script = tmp_path / "ddp_cyl_tp_smoke.py"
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

for depth_sup in ("gt", "unik3d"):
    torch.manual_seed(1111)
    m = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision=depth_sup, w_lpips=0.0).to(dev)
    ddp = DDP(m, device_ids=[rank], find_unused_parameters=False)
    (opt,) = m.configure_optimizers(1e-3)
    gen = torch.Generator(device="cpu").manual_seed(100 + rank)
    imgs_ctx = torch.rand(1, 2, 3, 256, 512, generator=gen).to(dev)
    imgs_tgt = torch.rand(1, 3, 3, 256, 512, generator=gen).to(dev)
    c2w_tgt = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1).to(dev)
    c2w_tgt[:, 0, 0, 3], c2w_tgt[:, 2, 0, 3] = -0.25, 0.25
    c2w_ctx = c2w_tgt[:, [0, 2]].clone()
    fov = torch.full((1, 3), math.pi / 2.0, device=dev)
    d_ctx = torch.full((1, 2, 1, 256, 512), 2.5, device=dev)
    d_m = d_ctx * 1.22
    d_m[:, :, :, :8, :8] = 0.0
    c_m = torch.full_like(d_ctx, 0.01)
    batch = {{
        "inputs": {{"rgb": imgs_ctx}},
        "inputs_pix": {{"c2w": c2w_ctx, "depth_gt": d_ctx, "mask_gt": torch.ones_like(d_ctx, dtype=torch.bool), "depth_m": d_m, "conf_m": c_m}},
        "inputs_vol": {{"w2i": torch.inverse(c2w_ctx)}},
        "outputs": {{"rgb": imgs_tgt, "c2w": c2w_tgt, "fovx": fov, "fovy": fov, "depth": torch.full((1,3,1,256,512), 2.5, device=dev), "depth_m": torch.full((1,3,1,256,512), 3.0, device=dev), "depth_gt": torch.full((1,3,1,256,512), 2.5, device=dev), "mask_gt": torch.ones((1,3,1,256,512), dtype=torch.bool, device=dev)}},
        "scene": ["m3d_0.5"],
    }}
    opt.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, *_ = ddp(batch, split="train")
    assert torch.isfinite(loss), f"non-finite loss on rank {{rank}}"
    loss.backward()
    opt.step()
    # Verify exact weight sync across ranks
    w = m.vol_net.coarse_prob_head.weight.detach().clone()
    w_r0 = w.clone()
    dist.broadcast(w_r0, src=0)
    assert torch.equal(w, w_r0), f"weight desync on {{depth_sup}}"
dist.destroy_process_group()
print("DDP_CYL_TP_OK", rank)
"""
    )
    torch.cuda.empty_cache()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f"{devs[0]},{devs[1]}", OMP_NUM_THREADS="2")
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", f"--master_port={port}", str(script)],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, f"DDP failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DDP_CYL_TP_OK 0" in proc.stdout and "DDP_CYL_TP_OK 1" in proc.stdout


# ---------------------------------------------------------------------------
# 5. CUDA B=1 inference latency sanity benchmark
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_b1_latency():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    batch = _make_batch(bs=1, v_ctx=2, v_out=3, device=str(dev), seed=777)

    model = OmniGaussianCylTriPlane(pansplat_ckpt=None, use_unik3d_prior=True, w_lpips=0.0).to(dev).eval()
    n_warm, n_it = 3, 10
    with torch.no_grad():
        for _ in range(n_warm):
            model.forward_test(batch, render_mode="fuse")
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_it):
            model.forward_test(batch, render_mode="fuse")
        torch.cuda.synchronize(dev)
    ms_tp = (time.perf_counter() - t0) * 1000.0 / n_it
    print(f"\n[LATENCY B=1 V=2->3 eval fuse] CylinderSplat+={ms_tp:.2f} ms")
    assert 0.0 < ms_tp < 500.0
