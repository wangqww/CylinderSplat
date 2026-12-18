"""CPU unit tests for CylinderSplat+ Option A (coarse_hw=(128, 256)), 488/488 strict checkpoint
compatibility, optional-import guards for CUDA 12.8/PyTorch 2.7+ environments, and pano_gaussian
GCC-13/PyTorch-2.7+ source compatibility."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from configs.entries import PLUS_ENTRIES
from tests.conftest import REPO_ROOT, import_models, load_by_path
from tools import switches

torch = pytest.importorskip("torch")

MP3D_512_REL = "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py"
MP3D_256_REL = "configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py"


def test_option_a_coarse128_forward_shapes_and_losses_cpu():
    from model.vol_hero.cyl_triplane_net import CylTriPlaneNet
    from model.vol_hero.losses_vol import (
        compute_deadzone_depth_pcc_loss,
        compute_deadzone_metric_unik3d_loss,
        compute_vol_depth_loss,
        compute_vol_unik3d_depth_loss,
        compute_vol_unik3d_v2_depth_loss,
        map_unik3d_confidence,
    )

    torch.manual_seed(1111)
    net = CylTriPlaneNet(
        surf_hw=(512, 1024),
        coarse_hw=(128, 256),
        rho_min=0.5,
        rho_max=100.0,
        r0=2.5,
        z0=2.5,
        u_r_bounds=(0.03, 0.975),
        u_z_bounds=(0.05, 0.95),
        use_unik3d_prior=True,
        use_unik3d_self_cal=True,
        self_cal_s_min=0.40,
        self_cal_s_max=1.80,
        self_cal_n_scales=41,
        self_cal_log_space=True,
        self_cal_d_max=60.0,
        self_cal_w_cons_floor=0.15,
        use_pix_lite=True,
        bg_depth_cap=3.0,
        use_grad_ckpt=True,
    ).eval()

    assert net.cyl_shape == (64, 64, 128)
    assert net.coarse_hw == (128, 256)
    assert net.fine_hw == (256, 512)
    assert net.surf_hw == (512, 1024)
    assert net.coarse_to_fine_scale == 2
    assert (net.coarse_net.r_cyl, net.coarse_net.z_cyl, net.coarse_net.w_cyl) == (64, 64, 128)
    assert (net.coarse_net.h_ray, net.coarse_net.w_ray) == (128, 256)
    assert tuple(net.coarse_net.grid_zt.shape) == (64 * 128, 256, 2)
    assert tuple(net.dirs_c.shape) == (128, 256, 3)

    b, v = 1, 2
    bb_feats = {
        "trans_features": [
            torch.randn(b, v, 128, 64, 128) * 0.1,
            torch.randn(b, v, 96, 128, 256) * 0.1,
            torch.randn(b, v, 64, 256, 512) * 0.1,
            torch.randn(b, v, 32, 512, 1024) * 0.1,
        ],
        "cnn_features": [None, None, None, torch.randn(b, v, 32, 512, 1024) * 0.1],
    }
    imgs = torch.rand(b, v, 3, 512, 1024)
    c2ws = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2ws[:, 0, 0, 3] = -0.35
    c2ws[:, 1, 0, 3] = 0.35
    depth_m = torch.full((b, v, 1, 512, 1024), 3.2, dtype=torch.float32)
    conf_m = torch.full((b, v, 1, 512, 1024), 0.01, dtype=torch.float32)

    with torch.no_grad():
        out = net(bb_feats, imgs, c2ws, depth_m=depth_m, conf_m=conf_m)

    assert tuple(out["inv_rho_c"].shape) == (b, 1, 128, 256)
    assert tuple(out["inv_rho_f"].shape) == (b, 1, 256, 512)
    assert tuple(out["inv_rho_bg"].shape) == (b, 1, 128, 256)
    assert out["n_t1"] == 524288
    assert tuple(out["means"].shape) == (b, 557056, 3)
    assert tuple(out["cov6"].shape) == (b, 557056, 6)
    assert tuple(out["opacities"].shape) == (b, 557056, 1)
    assert tuple(out["sh_t1"].shape) == (b, 524288, 9, 3)
    assert tuple(out["rgb_t3"].shape) == (b, 32768, 3)
    for k in ("means", "cov6", "opacities", "sh_t1", "rgb_t3", "inv_rho_c", "inv_rho_f", "inv_rho_bg"):
        assert torch.isfinite(out[k]).all(), f"Non-finite values in out[{k!r}]"

    with torch.no_grad():
        cols = net.eval_vol_colors(out, c2ws[:, :, :3, 3])
    assert tuple(cols.shape) == (b, v, 557056, 3) and torch.isfinite(cols).all()

    inv_c = out["inv_rho_c"].detach().clone().requires_grad_(True)
    inv_f = out["inv_rho_f"].detach().clone().requires_grad_(True)
    c_mid, r_mid = out["c2w_mid"][:, :3, 3], out["c2w_mid"][:, :3, :3]
    mask_gt = torch.ones_like(depth_m, dtype=torch.bool)
    rp_d = torch.full_like(depth_m, 3.0).requires_grad_(True)
    s_cal = out["s_cal"]
    _, w_cons = map_unik3d_confidence(depth_m, conf_m, conf_tau=0.02)

    l_gt = compute_vol_depth_loss(inv_c, inv_f, c_mid, r_mid, depth_m, mask_gt, c2ws, rho_min=0.5, rho_max=100.0, dirs_ctx=net.dirs_s)
    l_u1 = compute_vol_unik3d_depth_loss(inv_c, inv_f, c_mid, r_mid, depth_m, conf_m, c2ws, ref_depth_ctx=rp_d.detach(), rho_min=0.5, rho_max=100.0, dirs_ctx=net.dirs_s)
    l_u2 = compute_vol_unik3d_v2_depth_loss(inv_c, inv_f, c_mid, r_mid, depth_m, conf_m, c2ws, s_cal, w_cons_ctx=w_cons, rho_min=0.5, rho_max=100.0, dirs_ctx=net.dirs_s, r_coarse=64, sup_c_floor=0.20)
    l_rd = compute_deadzone_metric_unik3d_loss(rp_d, depth_m, w_cons, min_depth=0.25, rho_max=100.0, deadzone=0.12)
    l_pcc = compute_deadzone_depth_pcc_loss(rp_d, depth_m, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    for name, loss_val in (("l_gt", l_gt), ("l_u1", l_u1), ("l_u2", l_u2), ("l_rd", l_rd), ("l_pcc", l_pcc)):
        assert torch.isfinite(loss_val).all(), f"{name} is not finite: {loss_val}"
    (l_gt + l_u1 + l_u2 + l_rd + l_pcc).backward()
    assert inv_c.grad is not None and torch.isfinite(inv_c.grad).all()
    assert inv_f.grad is not None and torch.isfinite(inv_f.grad).all()
    assert rp_d.grad is not None and torch.isfinite(rp_d.grad).all()


def test_mp3d_double_512_config_coarse128_and_cross_res_488_strict_load():
    config = pytest.importorskip("mmengine.config")
    import_models()
    from builder import builder

    cfg_512 = config.Config.fromfile(os.path.join(REPO_ROOT, MP3D_512_REL))
    cfg_256 = config.Config.fromfile(os.path.join(REPO_ROOT, MP3D_256_REL))
    assert MP3D_512_REL in PLUS_ENTRIES["plus_mp3d_double_512"]["configs"]
    assert tuple(cfg_512.model.coarse_hw) == (128, 256)
    assert cfg_512.max_epochs == 18 and cfg_512.max_train_steps == 22500

    ev = load_by_path("evaluate.py", "cylindersplat_evaluate_coarse128")
    assert "plus_mp3d_double_512" in ev.PLUS_EVAL_ENTRIES
    ev.check_entry("plus_mp3d_double_512", ev.PLUS_EVAL_ENTRIES["plus_mp3d_double_512"])

    m512_cfg = dict(cfg_512.model)
    m512_cfg["pansplat_ckpt"] = None
    m256_cfg = dict(cfg_256.model)
    m256_cfg["pansplat_ckpt"] = None

    m512 = builder.build(m512_cfg)
    m256 = builder.build(m256_cfg)
    assert m512.vol_net.coarse_hw == (128, 256) and m512.vol_net.coarse_to_fine_scale == 2
    assert m256.vol_net.coarse_hw == (64, 128) and m256.vol_net.coarse_to_fine_scale == 2
    assert len(m512.state_dict()) == 488 and len(m256.state_dict()) == 488

    # Cross-resolution 488/488 strict load compatibility between 256x512 (coarse 64x128) and 512x1024 (coarse 128x256)
    report = ev.compare_state_dicts(m256.state_dict(), m512.state_dict())
    assert len(report["loaded"]) == 488
    assert report["unused"] == [] and report["shape"] == [] and report["missing"] == []
    missing, unexpected = m512.load_state_dict(m256.state_dict(), strict=True)
    assert missing == [] and unexpected == []


def test_coarse_hw_backward_compatibility_and_validation():
    from model.vol_hero.cyl_triplane_net import CylTriPlaneNet

    n256 = CylTriPlaneNet(surf_hw=(256, 512), coarse_hw=None)
    assert n256.coarse_hw == (64, 128) and n256.fine_hw == (128, 256) and n256.coarse_to_fine_scale == 2
    assert n256.cyl_shape == (64, 64, 128) and (n256.coarse_net.h_ray, n256.coarse_net.w_ray) == (64, 128)

    n512_def = CylTriPlaneNet(surf_hw=(512, 1024), coarse_hw=None)
    assert n512_def.coarse_hw == (64, 128) and n512_def.fine_hw == (256, 512) and n512_def.coarse_to_fine_scale == 4

    n512_list = CylTriPlaneNet(surf_hw=(512, 1024), coarse_hw=[128, 256])
    assert n512_list.coarse_hw == (128, 256) and n512_list.coarse_to_fine_scale == 2

    for bad in (
        128, (128,), (128, 256, 1), (True, 32), (64.0, 128.0), ("64", "128"),
        (8, 16), (12, 24), (18, 36), (64, 64), (128, 128), (64, 256), (48, 96), (96, 192), (512, 1024),
    ):
        with pytest.raises(ValueError):
            CylTriPlaneNet(surf_hw=(512, 1024), coarse_hw=bad)

    with pytest.raises(ValueError):
        CylTriPlaneNet(surf_hw=(256, 512), coarse_hw=(256, 512))


def test_builder_and_switches_work_with_optional_deps_blocked():
    """Verify builder.build(...) + switches.apply(...) work when optional legacy deps are absent."""
    pytest.importorskip("mmengine")
    pytest.importorskip("pano_gaussian")

    code = f"""
import importlib.util, os, sys

BLOCKED = {{"mmcv", "mmdet", "mmdet3d", "xformers", "simple_knn", "pytorch3d"}}

class _BlockOptionalDeps:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked optional dep: {{fullname}}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockOptionalDeps())
sys.path.insert(0, {REPO_ROOT!r})

from mmengine.config import Config
from tools import switches
from builder import builder
import model

for cls_name in (
    "OmniGaussianCylinderVolume",
    "OmniGaussianCylinderVolume360LocPan2",
    "OmniGaussianCylinderPixelUniFuse",
    "OmniGaussianCylTriPlane",
):
    assert hasattr(model, cls_name), f"Expected unconditional export: {{cls_name}}"

cfg = Config.fromfile(os.path.join({REPO_ROOT!r}, {MP3D_512_REL!r}))
sw = switches.apply(cfg, [])
assert sw["backbone_erp_convert"] is True and sw["pixel_branch_low_lr"] is True

model_cfg = dict(cfg.model)
model_cfg["pansplat_ckpt"] = None
model_cfg["w_lpips"] = 0.0
net = builder.build(model_cfg)
assert type(net).__name__ == "OmniGaussianCylTriPlane"
assert net.vol_net.coarse_hw == (128, 256)
assert net.vol_net.coarse_to_fine_scale == 2
assert len(net.state_dict()) == 455
assert not (BLOCKED & set(sys.modules))
print("BLOCKED_BUILD_OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Blocked-import build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "BLOCKED_BUILD_OK" in proc.stdout


def test_optional_guards_propagate_non_optional_import_errors():
    """Verify non-ModuleNotFoundError ImportErrors and unrelated ModuleNotFoundErrors propagate."""
    pytest.importorskip("mmengine")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    code_reg = f"""
import sys, types

class _BrokenFinder:
    def __init__(self, target, exc):
        self.target = target
        self.exc = exc

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.target or fullname.startswith(self.target + "."):
            raise self.exc
        return None

sys.path.insert(0, {REPO_ROOT!r})

f_mm_abi = _BrokenFinder("mmdet3d", ImportError("simulated broken mmdet3d ABI"))
sys.meta_path.insert(0, f_mm_abi)
try:
    from builder import builder  # noqa: F401
except ImportError as exc:
    assert type(exc) is ImportError and "simulated broken mmdet3d ABI" in str(exc)
else:
    raise AssertionError("builder.builder silently swallowed non-ModuleNotFoundError ImportError")

sys.modules["builder"] = types.ModuleType("builder")
sys.modules["builder.builder"] = types.ModuleType("builder.builder")
from tools import switches
try:
    switches._registered_class("OmniGaussianCylTriPlane")
except ImportError as exc:
    assert type(exc) is ImportError and "simulated broken mmdet3d ABI" in str(exc)
else:
    raise AssertionError("tools.switches silently swallowed non-ModuleNotFoundError ImportError")
finally:
    sys.meta_path.remove(f_mm_abi)

f_mm_sub = _BrokenFinder(
    "mmdet3d",
    ModuleNotFoundError("No module named 'unrelated_subdep'", name="unrelated_subdep"),
)
sys.meta_path.insert(0, f_mm_sub)
try:
    switches._registered_class("OmniGaussianCylTriPlane")
except ModuleNotFoundError as exc:
    assert exc.name == "unrelated_subdep"
else:
    raise AssertionError("tools.switches silently swallowed unrelated ModuleNotFoundError")
finally:
    sys.meta_path.remove(f_mm_sub)

print("REG_ABI_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code_reg], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"ABI ImportError test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "REG_ABI_OK" in proc.stdout


def test_pano_gaussian_cu128_source_fixes():
    for rel in ("rasterizer_impl.h", "forward.h", "backward.h"):
        hdr = Path(REPO_ROOT, "pano_gaussian", "cuda_rasterizer", rel).read_text()
        assert "#include <cstdint>" in hdr, f"Missing #include <cstdint> in {rel}"
    cu = Path(REPO_ROOT, "pano_gaussian", "rasterize_points.cu").read_text()
    assert ".data<" not in cu
    assert "AT_ERROR(" not in cu
    assert "TORCH_CHECK(false," in cu
    assert ".data_ptr<float>()" in cu and ".data_ptr<int>()" in cu and ".data_ptr<bool>()" in cu
