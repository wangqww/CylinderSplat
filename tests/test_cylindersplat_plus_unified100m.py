"""Tests for CylinderSplat+ unified rho_max=100m, 512x1024 multi-res, log-space self-cal, conf_m handling & 8 configs."""

import json
import math
import os
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import REPO_ROOT, import_models, load_by_path
from tests.test_cylindersplat_plus_unik3d import _make_exact_room_views, _pose, _select_idle_cuda_devices
from tests.test_entries_table import (
    FAKE_CONFIG,
    SCHEDULER_BUILDERS,
    dummy_dataset_cls,
    fakes,
    plain,
    record_calls,
    train_module,
)
from tools import switches

torch = pytest.importorskip("torch")

ENTRIES_TABLE = load_by_path("configs/entries.py", "cylindersplat_plus_entries_uni100")
PLUS_ENTRIES = ENTRIES_TABLE.PLUS_ENTRIES


def _run_fake_plus(monkeypatch, tmp_path, row, args=(), config=FAKE_CONFIG):
    """Run train.main for a CylinderSplat+ PLUS_ENTRIES row with Accelerate, model and dataset stubbed."""
    train = train_module()
    entry = PLUS_ENTRIES[row]
    events = []
    FakeModel, FakeAccelerator = fakes(torch, events, entry["num_processes"], 0)
    model = FakeModel()

    def build_model(cfg, accelerator):
        events.append(("build_model", plain(cfg.model)))
        return model

    loader_stub = types.SimpleNamespace(
        get_generator=lambda seed: torch.Generator().manual_seed(seed),
        worker_init_fn=lambda worker_id: None,
        **{entry["loader"]["dataset_class"]: dummy_dataset_cls(entry["loader"]["iterable"], [])},
    )
    record_calls(monkeypatch, train, "build_dataloader", lambda a, dl: events.append(("loader", a[2], a[3], dl)))
    for name in SCHEDULER_BUILDERS.values():
        record_calls(monkeypatch, train, name, lambda a, sched, name=name: events.append(("scheduler", name, sched)))
    monkeypatch.setattr(train, "Accelerator", FakeAccelerator)
    monkeypatch.setattr(train, "set_seed", lambda seed: events.append(("set_seed", seed)))
    monkeypatch.setattr(train, "build_model", build_model)
    monkeypatch.chdir(tmp_path)

    cfg_path = tmp_path / "fake_cfg.py"
    cfg_path.write_text(textwrap.dedent(config))
    work = str(tmp_path / "runs" / row)
    train.main(
        train.parse_args(["--entry", row, "--py-config", str(cfg_path), "--work-dir", work, *args]),
        entry,
        loader_stub,
    )
    return events, work, model


def _make_batch(bs=1, v_ctx=2, v_out=3, h=512, w=1024, device="cpu", seed=1111, conf_mode="full", textured=True, s_true=0.80):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    xs_out = torch.linspace(-0.40, 0.40, v_out)
    ctx_sel = [v_out // 2] if v_ctx == 1 else [0, v_out - 1]
    if textured:
        pose_list = [_pose(float(xs_out[vi].item()), 0.06 * (vi - 1), 0.10 * (vi - 1), 0.10 * (vi - 1)) for vi in range(v_out)]
        imgs_v, c2w_v, d_true_v = _make_exact_room_views(pose_list, h=h, w=w, device=device)
        imgs_tgt = imgs_v.unsqueeze(0).expand(bs, -1, -1, -1, -1).clone()
        c2w_tgt = c2w_v.unsqueeze(0).expand(bs, -1, -1, -1).clone()
        imgs_ctx = imgs_tgt[:, ctx_sel].clone()
        c2w_ctx = c2w_tgt[:, ctx_sel].clone()
        depth_m_ctx = (d_true_v[ctx_sel] / float(s_true)).unsqueeze(0).expand(bs, -1, -1, -1, -1).clone()
    else:
        imgs_ctx = torch.rand(bs, v_ctx, 3, h, w, generator=gen).to(device)
        imgs_tgt = torch.rand(bs, v_out, 3, h, w, generator=gen).to(device)
        c2w_tgt = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(bs, v_out, 1, 1)
        for vi in range(v_out):
            c2w_tgt[:, vi, 0, 3] = xs_out[vi]
        c2w_ctx = c2w_tgt[:, ctx_sel].clone().to(device)
        c2w_tgt = c2w_tgt.to(device)
        rows = torch.linspace(0.0, math.pi, h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)
        cols = torch.linspace(0.0, 2.0 * math.pi, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)
        depth_m_ctx = (4.0 + 1.5 * torch.sin(rows) + 0.5 * torch.cos(2.0 * cols)).expand(bs, v_ctx, 1, h, w).clone()
    fov = torch.full((bs, v_out), math.pi / 2.0, dtype=torch.float32, device=device)

    conf_m_valid = None
    if conf_mode == "full":
        conf_m_ctx = (0.005 + 0.02 * torch.rand(bs, v_ctx, 1, h, w, generator=gen)).to(device)
        conf_m_valid = torch.ones(bs, v_ctx, 1, 1, 1, dtype=torch.bool, device=device)
    elif conf_mode == "missing_full":
        conf_m_ctx = torch.zeros(bs, v_ctx, 1, h, w, dtype=torch.float32, device=device)
        conf_m_valid = torch.zeros(bs, v_ctx, 1, 1, 1, dtype=torch.bool, device=device)
    elif conf_mode == "1x1":
        conf_m_ctx = torch.zeros(bs, v_ctx, 1, 1, 1, dtype=torch.float32, device=device)
    else:
        conf_m_ctx = None
    inputs_pix = {"c2w": c2w_ctx, "depth_m": depth_m_ctx, "conf_m": conf_m_ctx}
    if conf_m_valid is not None:
        inputs_pix["conf_m_valid"] = conf_m_valid
    return {
        "inputs": {"rgb": imgs_ctx},
        "inputs_pix": inputs_pix,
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
# 1. Unified 100m log-space s_cal recovery (s_true=0.55 & 1.55) + compute_w_cons=False + conf_m None/1x1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_true", [0.55, 1.55])
def test_log_space_self_cal_100m_recovery_v2_and_v1(s_true):
    from model.vol_hero.losses_vol import map_unik3d_confidence
    from model.vol_hero.unik3d_self_cal import calibrate_unik3d_scale_v1_train, calibrate_unik3d_scale_v2

    # 1. Outdoor-scale room (true depth span ~5-28m, strictly NOT clamped at 12m)
    bounds_med = ((-16.0, 16.0), (-5.0, 12.0), (-18.0, 18.0))
    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-1.6, 0.0, -0.2, -0.1), _pose(0.0, 0.0, 0.0, 0.0), _pose(1.6, 0.1, 0.25, 0.15)],
        h=128,
        w=256,
        room_bounds=bounds_med,
        max_depth=100.0,
    )
    assert float(d_true_v.min().item()) < 5.2
    assert float(d_true_v.max().item()) > 25.0

    imgs2 = imgs_v[[0, 2]].unsqueeze(0)
    c2ws2 = c2ws_v[[0, 2]].unsqueeze(0)
    dm2 = (d_true_v[[0, 2]] / float(s_true)).unsqueeze(0)
    cm2 = torch.full_like(dm2, 0.008)

    s_cal, w_cons, has_cal = calibrate_unik3d_scale_v2(
        imgs2, c2ws2, dm2, cm2,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, compute_w_cons=True,
    )
    assert bool(has_cal[0].item()) is True
    rel_err = abs(float(s_cal[0, 0].item()) - s_true) / s_true
    assert rel_err < 0.01, f"v2 5-28m log-space err {rel_err*100:.2f}% for s_true={s_true}, got {s_cal[0,0].item():.4f}"
    assert torch.isfinite(w_cons).all()

    # compute_w_cons=False must yield identical s_cal and return c_norm placeholder
    s_fast, w_fast, hc_fast = calibrate_unik3d_scale_v2(
        imgs2, c2ws2, dm2, cm2,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, compute_w_cons=False,
    )
    assert bool(hc_fast[0].item()) is True and torch.equal(s_fast, s_cal)
    _, c_norm2 = map_unik3d_confidence(dm2, cm2, conf_tau=0.02)
    assert torch.allclose(w_fast, c_norm2, atol=1e-6)

    # V=1 train-only calibration in log-space (< 1% recovery on 5-28m room)
    ctx_img = imgs_v[1:2].unsqueeze(0)
    ctx_c2w = c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / float(s_true)).unsqueeze(0)
    ctx_cm = torch.full_like(ctx_dm, 0.008)
    s_v1, w_v1, hc_v1 = calibrate_unik3d_scale_v1_train(
        ctx_img, ctx_c2w, ctx_dm, ctx_cm, imgs2, c2ws2,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, compute_w_cons=True,
    )
    assert bool(hc_v1[0].item()) is True
    rel_err_v1 = abs(float(s_v1[0, 0].item()) - s_true) / s_true
    assert rel_err_v1 < 0.01, f"v1 5-28m log-space err {rel_err_v1*100:.2f}% for s_true={s_true}, got {s_v1[0,0].item():.4f}"
    assert torch.isfinite(w_v1).all()

    # 2. Large 60m+ outdoor room (true depth span 10-66m+, NOT clamped at 12m) -> < 1% recovery for V=2 & V=1
    bounds_lg = ((-40.0, 40.0), (-10.0, 25.0), (-45.0, 45.0))
    imgs_lg, c2ws_lg, d_lg = _make_exact_room_views(
        [_pose(-3.0, 0.0, -0.4, -0.1), _pose(0.0, 0.0, 0.0, 0.0), _pose(3.0, 0.2, 0.4, 0.12)],
        h=128,
        w=256,
        room_bounds=bounds_lg,
        max_depth=100.0,
    )
    assert float(d_lg.min().item()) < 10.5
    assert float(d_lg.max().item()) > 60.0

    imgs2_lg = imgs_lg[[0, 2]].unsqueeze(0)
    c2ws2_lg = c2ws_lg[[0, 2]].unsqueeze(0)
    dm2_lg = (d_lg[[0, 2]] / float(s_true)).unsqueeze(0)
    cm2_lg = torch.full_like(dm2_lg, 0.008)
    s_v2_lg, _, hc_v2_lg = calibrate_unik3d_scale_v2(
        imgs2_lg, c2ws2_lg, dm2_lg, cm2_lg,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=100.0, compute_w_cons=False,
    )
    assert bool(hc_v2_lg[0].item()) is True
    err_v2_lg = abs(float(s_v2_lg[0, 0].item()) - s_true) / s_true
    assert err_v2_lg < 0.01, f"v2 60m+ room err {err_v2_lg*100:.2f}% for s_true={s_true}"

    dm1_lg = (d_lg[1:2] / float(s_true)).unsqueeze(0)
    s_v1_lg, _, hc_v1_lg = calibrate_unik3d_scale_v1_train(
        imgs_lg[1:2].unsqueeze(0), c2ws_lg[1:2].unsqueeze(0), dm1_lg, torch.full_like(dm1_lg, 0.008),
        imgs2_lg, c2ws2_lg,
        s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=100.0, compute_w_cons=False,
    )
    assert bool(hc_v1_lg[0].item()) is True
    err_v1_lg = abs(float(s_v1_lg[0, 0].item()) - s_true) / s_true
    assert err_v1_lg < 0.01, f"v1 60m+ room err {err_v1_lg*100:.2f}% for s_true={s_true}"


def test_conf_m_none_and_1x1_placeholder_safety():
    from model.vol_hero.unik3d_self_cal import calibrate_unik3d_scale_v1_train, calibrate_unik3d_scale_v2

    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-0.4, 0.0, 0.0), _pose(0.0, 0.0, 0.0), _pose(0.4, 0.1, 0.15)]
    )
    imgs2 = imgs_v[[0, 2]].unsqueeze(0)
    c2ws2 = c2ws_v[[0, 2]].unsqueeze(0)
    dm2 = (d_true_v[[0, 2]] / 0.80).unsqueeze(0)
    cm_1x1 = torch.zeros((1, 2, 1, 1, 1), dtype=torch.float32)

    s_none, w_none, hc_none = calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, None, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    s_1x1, w_1x1, hc_1x1 = calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, cm_1x1, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    assert bool(hc_none[0].item()) is True and bool(hc_1x1[0].item()) is True
    assert torch.equal(s_none, s_1x1) and torch.equal(w_none, w_1x1)
    assert abs(float(s_none[0, 0].item()) - 0.80) / 0.80 < 0.025

    ctx_img, ctx_c2w = imgs_v[1:2].unsqueeze(0), c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / 0.80).unsqueeze(0)
    s1_n, w1_n, hc1_n = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, None, imgs2, c2ws2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    s1_p, w1_p, hc1_p = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, torch.zeros((1, 1, 1, 1, 1)), imgs2, c2ws2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    assert bool(hc1_n[0].item()) is True and torch.equal(s1_n, s1_p) and torch.equal(w1_n, w1_p)


# ---------------------------------------------------------------------------
# 2. 488-key state_dict compatibility & 512x1024 CUDA V=2 & V=1 train+backward+forward_test
# ---------------------------------------------------------------------------


def test_state_dict_488_keys_identical_between_256_and_512():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m256 = OmniGaussianCylTriPlane(pansplat_ckpt=None)
    m512 = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(512, 1024), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), use_unik3d_prior=True, use_unik3d_self_cal=True,
        self_cal_s_min=0.40, self_cal_s_max=1.80, self_cal_n_scales=41, self_cal_log_space=True,
        self_cal_d_max=60.0, depth_supervision="unik3d_v2",
    )
    sd256 = m256.state_dict()
    sd512 = m512.state_dict()
    assert len(sd256) == 488 and len(sd512) == 488
    assert list(sd256.keys()) == list(sd512.keys())
    for k in sd256:
        assert sd256[k].shape == sd512[k].shape, f"Shape mismatch on {k}: {sd256[k].shape} vs {sd512[k].shape}"
    # Strict cross-resolution weight load must succeed with 0 missing / 0 unexpected
    missing, unexpected = m512.load_state_dict(sd256, strict=True)
    assert missing == [] and unexpected == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx", [2, 1])
def test_cuda_512x1024_uni100_forward_backward_and_test(v_ctx):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(512, 1024), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), use_unik3d_prior=True, use_unik3d_self_cal=True,
        self_cal_s_min=0.40, self_cal_s_max=1.80, self_cal_n_scales=41, self_cal_log_space=True,
        self_cal_d_max=60.0, depth_supervision="unik3d_v2", use_grad_ckpt=True, use_pix_ckpt=True,
        w_lpips=0.0, camera_args=dict(resolution=[512, 1024], znear=0.1, zfar=100.0),
    ).to(dev)
    assert len(m.state_dict()) == 455  # 488 minus 33 frozen LPIPS keys when w_lpips=0.0

    batch = _make_batch(bs=1, v_ctx=v_ctx, v_out=3, h=512, w=1024, device=str(dev), seed=900 + v_ctx, conf_mode="1x1")
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, rp_fuse, *_ = m(batch, split="train", iter=0, iter_end=30000)
    assert torch.isfinite(loss)
    assert tuple(rp_fuse["image"].shape) == (1, 3, 3, 512, 1024)
    assert terms["train/has_cal_frac"] == 1.0
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused params at 512x1024 V={v_ctx}: {unused}"
    non_fin = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert non_fin == [], f"Non-finite grads at 512x1024 V={v_ctx}: {non_fin}"

    m.eval()
    with torch.no_grad():
        preds, _ = m.forward_test(batch, render_mode="fuse")
    assert tuple(preds["img"].shape) == (1, 3, 3, 512, 1024)
    assert tuple(preds["depth"].shape) == (1, 3, 512, 1024)
    assert torch.isfinite(preds["img"]).all() and torch.isfinite(preds["depth"]).all()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. All 8 CylinderSplat+ configs, entries, eval_entries, and synthetic MP3D-512 / 360Loc loaders
# ---------------------------------------------------------------------------


ALL_8_PLUS_CONFIGS = (
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py", "plus_mp3d_double_256", (256, 512), False, False),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_256x512.py", "plus_mp3d_single_256", (256, 512), True, False),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_512x1024.py", "plus_mp3d_double_512", (512, 1024), False, False),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_single_512x1024.py", "plus_mp3d_single_512", (512, 1024), True, False),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_256x512.py", "plus_loc360_double_256", (256, 512), False, True),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_256x512.py", "plus_loc360_single_256", (256, 512), True, True),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_512x1024.py", "plus_loc360_double_512", (512, 1024), False, True),
    ("configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_single_512x1024.py", "plus_loc360_single_512", (512, 1024), True, True),
)


@pytest.mark.parametrize("rel,entry_name,exp_hw,exp_v1,is_loc360", ALL_8_PLUS_CONFIGS)
def test_unified_100m_configs_and_entries(rel, entry_name, exp_hw, exp_v1, is_loc360):
    config = pytest.importorskip("mmengine.config")
    import_models()
    abs_path = os.path.join(REPO_ROOT, rel)
    src = Path(abs_path).read_text()
    assert src.index("_base_") < src.index("import os")
    for forbidden_path in ("/home/", "/data/", "/storage/"):
        assert forbidden_path not in src, f"{rel} contains hardcoded path {forbidden_path!r}"
    assert rel in PLUS_ENTRIES[entry_name]["configs"]

    cfg = config.Config.fromfile(abs_path)
    assert cfg.output_dir == "workdirs"
    assert cfg.seed == 1111
    assert tuple(cfg.resolution) == exp_hw
    assert tuple(cfg.model.surf_hw) == exp_hw
    assert cfg.model.rho_min == 0.5 and cfg.model.rho_max == 100.0
    assert cfg.model.r0 == 2.5 and cfg.model.z0 == 2.5
    assert tuple(cfg.model.u_r_bounds) == (0.03, 0.975) and tuple(cfg.model.u_z_bounds) == (0.05, 0.95)
    assert cfg.model.bg_depth_cap == pytest.approx(3.0)
    assert cfg.camera_args.znear == pytest.approx(0.1) and cfg.camera_args.zfar == pytest.approx(100.0)
    assert cfg.model.use_unik3d_prior is True and cfg.model.use_unik3d_conf is True and cfg.model.use_unik3d_self_cal is True
    assert cfg.model.self_cal_s_min == 0.40 and cfg.model.self_cal_s_max == 1.80
    assert cfg.model.self_cal_n_scales == 41 and cfg.model.self_cal_log_space is True
    assert cfg.model.self_cal_d_max == 60.0 and cfg.model.self_cal_w_cons_floor == pytest.approx(0.15)
    assert cfg.model.depth_supervision == "unik3d_v2"
    assert cfg.model.unik3d_deadzone == pytest.approx(0.12)
    assert cfg.model.unik3d_decay_frac == pytest.approx(0.35) and cfg.model.unik3d_decay_floor == pytest.approx(0.15)
    assert cfg.model.unik3d_clamp_near is True
    assert cfg.model.unik3d_sup_c_floor == pytest.approx(0.20)
    assert cfg.model.w_rd_pcc == pytest.approx(0.025)
    assert cfg.model.rd_pcc_deadzone == pytest.approx(0.08)
    sw = switches.apply(cfg, [])
    assert sw["ddp_forward"] is True and sw["pixel_branch_low_lr"] is True
    if is_loc360:
        assert sw["loc360_interleave"] is True and cfg.dataset_params.skip_unused_depths is True
        assert cfg.dataset_params.num_workers == 1
        assert PLUS_ENTRIES[entry_name]["validation"] is None
        assert PLUS_ENTRIES[entry_name]["loader"]["num_workers"] == 1
    else:
        assert cfg.load_gt_depth_train is False and cfg.dataset_params.load_gt_depth_train is False
        assert cfg.dataset_params.skip_mono_cube is False and cfg.dataset_params.skip_unused_depths is False
        assert cfg.dataset_params.fix_opengl_pose is True
        if exp_hw == (256, 512):
            assert cfg.dataset_params.batch_size_train == (9 if exp_v1 else 7)
            assert cfg.lr == pytest.approx(1.061e-3 if exp_v1 else 9.354e-4)
            assert cfg.max_epochs == 18
            assert cfg.max_train_steps == (10008 if exp_v1 else 12870)
            assert cfg.save_freq == (1112 if exp_v1 else 1430)
            assert cfg.val_freq == (1112 if exp_v1 else 1430)
            assert cfg.model.use_grad_ckpt is False and cfg.model.use_pix_ckpt is False
            assert cfg.model.use_lpips_checkpoint is True and cfg.model.lpips_chunk_size == 0
    if exp_hw == (512, 1024) and not is_loc360:
        # Option A (coarse_hw=(128, 256)): MP3D-512 double 18 ep (B16) and single 18 ep (B24, w_pix_sparse=1e-3)
        assert tuple(cfg.model.coarse_hw) == (128, 256)
        assert cfg.model.use_grad_ckpt is (not exp_v1)
        assert cfg.model.use_pix_ckpt is False
        assert cfg.model.lpips_chunk_size == 2
        assert cfg.max_epochs == 18
        assert cfg.dataset_params.batch_size_train == (6 if exp_v1 else 4)
        assert cfg.lr == pytest.approx(8.660254e-4 if exp_v1 else 7.071e-4, rel=1e-5)
        assert cfg.max_train_steps == (15012 if exp_v1 else 22500)
        assert cfg.save_freq == (1668 if exp_v1 else 2500)
        assert cfg.val_freq == (1668 if exp_v1 else 2500)
    elif exp_hw == (512, 1024) and is_loc360:
        assert cfg.model.use_pix_ckpt is False
        assert cfg.model.use_lpips_checkpoint is True
        assert cfg.model.use_grad_ckpt is (not exp_v1)
        assert cfg.model.lpips_chunk_size == (3 if exp_v1 else 2)
        assert cfg.dataset_params.batch_size_train == (3 if exp_v1 else 4)
        assert cfg.lr == pytest.approx(6.124e-4 if exp_v1 else 7.071068e-4, rel=1e-5)
        assert cfg.max_epochs == 16
        assert cfg.max_train_steps == (17344 if exp_v1 else 13008)
        assert cfg.save_freq == (2168 if exp_v1 else 1626)
        assert cfg.val_freq == (2168 if exp_v1 else 1626)
        # Option A coarse_hw=(128, 256) only on the double (trained) loc360 config
        if exp_v1:
            assert getattr(cfg.model, "coarse_hw", None) is None
        else:
            assert tuple(cfg.model.coarse_hw) == (128, 256)
    if exp_v1:
        assert math.isclose(cfg.model.w_pix_sparse, 1e-3 if (exp_hw == (512, 1024) and not is_loc360) else 1e-4, rel_tol=1e-9)
        assert math.isclose(cfg.model.w_s_uni_reg, 0.05, rel_tol=1e-9)


def test_eval_entries_and_synthetic_loaders(tmp_path, monkeypatch):
    ev = load_by_path("evaluate.py", "cylindersplat_evaluate_uni100")
    eval_table = load_by_path("configs/eval_entries.py", "cylindersplat_eval_entries_uni100")
    plus_eval = getattr(ev, "PLUS_EVAL_ENTRIES", eval_table.PLUS_EVAL_ENTRIES)
    for row in (
        "plus_mp3d_double_256",
        "plus_mp3d_single_256",
        "plus_mp3d_double_512",
        "plus_mp3d_single_512",
        "loc360_single_256",
        "loc360_single_256_da",
        "loc360_double_512",
        "loc360_double_512_da",
        "loc360_single_512",
        "loc360_single_512_da",
    ):
        assert row in plus_eval
        ev.check_entry(row, plus_eval[row])
    for mp3d_row in ("plus_mp3d_double_256", "plus_mp3d_single_256", "plus_mp3d_double_512", "plus_mp3d_single_512"):
        assert plus_eval[mp3d_row]["loader_kwargs"] == {"fix_opengl_pose": True}
        assert plus_eval[mp3d_row]["sample_weighted"] is True

    # Synthetic MP3D single 512x1024 fixture
    import data.mp3d_dataloader_single_512 as mp3d_s512

    scene_dir = tmp_path / "mp3d" / "png_render_train_1024x512_seq_len_3_m3d_dist_0.5" / "s000"
    for vi in range(3):
        vdir = scene_dir / f"{vi:02d}"
        vdir.mkdir(parents=True)
        Image.new("RGB", (1024, 512), color=(40 * vi, 80, 120)).save(vdir / "rgb.png")
        Image.new("L", (1024, 512), color=100).save(vdir / "depth_anywhere.png")
        Image.fromarray(np.full((512, 1024), 2500, dtype=np.uint16)).save(vdir / "depth.png")
        np.save(vdir / "depth_metric.npy", np.full((1, 512, 1024), 3.0, dtype=np.float32))
        np.save(vdir / "depth_conf.npy", np.full((1, 512, 1024), 0.01, dtype=np.float32))
        np.savetxt(vdir / "tran.txt", np.array([0.5 * (vi - 1), 0.0, 0.0]))
        np.savetxt(vdir / "rot.txt", np.eye(3))
    monkeypatch.setattr(mp3d_s512, "roots", [tmp_path / "mp3d"])
    ds_m = mp3d_s512.DatasetMP3D(stage="train")
    assert len(ds_m) == 1
    item_m = ds_m[0]
    assert tuple(item_m["inputs"]["rgb"].shape) == (1, 3, 512, 1024)
    assert tuple(item_m["outputs"]["rgb"].shape) == (3, 3, 512, 1024)
    assert tuple(item_m["inputs_pix"]["depth_m"].shape) == (1, 1, 512, 1024)
    assert tuple(item_m["inputs_pix"]["conf_m"].shape) == (1, 1, 512, 1024)
    assert "cube_image" not in item_m["inputs_pix"]

    # Synthetic 360Loc single 256x512 fixture (test skip_unused_depths without & with *_conf.npy, plus interleave)
    import data.loc360_dataloader_double_all_512 as loc_base
    import data.loc360_dataloader_single_256 as loc_s256

    seq_dir = tmp_path / "loc360" / "concourse" / "mapping" / "daytime_360_0"
    (seq_dir / "image").mkdir(parents=True)
    (seq_dir / "depth_metric").mkdir(parents=True)
    poses = {}
    for fi in range(12):
        fname = f"{fi:04d}.jpg"
        Image.new("RGB", (512, 256), color=(10 * fi, 60, 100)).save(seq_dir / "image" / fname)
        np.save(seq_dir / "depth_metric" / f"{fi:04d}_depth.npy", np.full((1, 256, 512), 5.0, dtype=np.float32))
        mat = np.eye(4, dtype=np.float32)
        mat[0, 3] = 0.4 * fi
        poses[fname] = mat.tolist()
    (seq_dir / "camera_pose.json").write_text(json.dumps(poses))
    monkeypatch.setattr(loc_base, "LOC360_ROOT", tmp_path / "loc360")

    ds_l = loc_s256.Dataset360Loc(stage="train", interleave=True, skip_unused_depths=True, skip_rays=True)
    ds_l.times_per_scene = 2
    s_no_conf = next(iter(ds_l))
    assert tuple(s_no_conf["inputs"]["rgb"].shape) == (1, 3, 256, 512)
    assert tuple(s_no_conf["outputs"]["rgb"].shape) == (3, 3, 256, 512)
    assert tuple(s_no_conf["inputs_pix"]["depth_m"].shape) == (1, 1, 256, 512)
    assert tuple(s_no_conf["inputs_pix"]["conf_m"].shape) == (1, 1, 256, 512)
    assert torch.all(s_no_conf["inputs_pix"]["conf_m"] == 0)
    assert tuple(s_no_conf["inputs_pix"]["conf_m_valid"].shape) == (1, 1, 1, 1)
    assert not torch.any(s_no_conf["inputs_pix"]["conf_m_valid"])

    # Now write *_conf.npy on disk and verify skip_unused_depths loads real context conf
    for fi in range(12):
        np.save(seq_dir / "depth_metric" / f"{fi:04d}_conf.npy", np.full((1, 256, 512), 0.015, dtype=np.float32))
    ds_l2 = loc_s256.Dataset360Loc(stage="train", interleave=False, skip_unused_depths=True, skip_rays=True)
    ds_l2.times_per_scene = 2
    s_with_conf = next(iter(ds_l2))
    assert tuple(s_with_conf["inputs_pix"]["conf_m"].shape) == (1, 1, 256, 512)
    assert torch.all(s_with_conf["inputs_pix"]["conf_m_valid"])


def test_loc360_512_v2_and_v1_loaders_entries_and_conf_handling(tmp_path, monkeypatch):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    ev = load_by_path("evaluate.py", "cylindersplat_evaluate_loc360_512")
    eval_table = load_by_path("configs/eval_entries.py", "cylindersplat_eval_entries_loc360_512")
    plus_eval = getattr(ev, "PLUS_EVAL_ENTRIES", eval_table.PLUS_EVAL_ENTRIES)
    for row in ("loc360_double_512", "loc360_single_512"):
        assert row in plus_eval
        ev.check_entry(row, plus_eval[row])
    assert plus_eval["loc360_double_512"]["loader"] == ("data.loc360_dataloader_512", "load_360Loc_data_512")
    assert plus_eval["loc360_single_512"]["loader"] == ("data.loc360_dataloader_single_512", "load_360Loc_single_512")

    import data.loc360_dataloader_512 as loc_v2_512
    import data.loc360_dataloader_double_all_512 as loc_base
    import data.loc360_dataloader_single_256 as loc_s256
    import data.loc360_dataloader_single_512 as loc_s512

    assert issubclass(loc_s512.Dataset360Loc, loc_s256.Dataset360Loc)
    assert issubclass(loc_s512.Dataset360Loc, loc_base.Dataset360Loc)
    assert (loc_s512.pano_height, loc_s512.pano_width) == (512, 1024)

    # Synthetic 360Loc 512x1024 layout:
    # - train (concourse): .png files with .jpg pose keys, (1, 512, 1024) *_depth.npy, NO *_conf.npy
    # - val (atrium): .png files with .jpg pose keys, (1, 512, 1024) *_depth.npy + *_conf.npy + depthanywhere PNG
    loc_root = tmp_path / "loc360_512"
    train_seq = loc_root / "concourse" / "mapping" / "daytime_360_1"
    val_seq = loc_root / "atrium" / "mapping" / "daytime_360_0"
    for seq_dir, with_val_files in ((train_seq, False), (val_seq, True)):
        (seq_dir / "image").mkdir(parents=True)
        (seq_dir / "depth_metric").mkdir(parents=True)
        if with_val_files:
            (seq_dir / "depthanywhere").mkdir(parents=True)
        poses = {}
        for fi in range(12):
            pose_key = f"{fi:04d}.jpg"
            Image.new("RGB", (1024, 512), color=(15 * fi, 70, 120)).save(seq_dir / "image" / f"{fi:04d}.png")
            np.save(seq_dir / "depth_metric" / f"{fi:04d}_depth.npy", np.full((1, 512, 1024), 6.5, dtype=np.float32))
            if with_val_files:
                np.save(seq_dir / "depth_metric" / f"{fi:04d}_conf.npy", np.full((1, 512, 1024), 0.012, dtype=np.float32))
                Image.new("L", (1024, 512), color=90).save(seq_dir / "depthanywhere" / f"{fi:04d}_depth_anywhere.png")
            mat = np.eye(4, dtype=np.float32)
            mat[0, 3] = 0.5 * fi
            poses[pose_key] = mat.tolist()
        (seq_dir / "camera_pose.json").write_text(json.dumps(poses))
    monkeypatch.setattr(loc_base, "LOC360_ROOT", loc_root)

    # Lightweight CPU model to verify get_data() maps missing conf_m_valid -> None and keeps full atrium conf_m
    model = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(512, 1024), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), use_unik3d_prior=True, use_unik3d_self_cal=True,
        depth_supervision="unik3d_v2", w_lpips=0.0, camera_args=dict(resolution=[512, 1024], znear=0.1, zfar=100.0),
    )

    for ds_mod, n_ctx, n_tgt in ((loc_v2_512, 2, 4), (loc_s512, 1, 3)):
        # Train fast-path: interleave + skip_unused_depths + skip_rays with missing *_conf.npy
        ds_tr = ds_mod.Dataset360Loc(stage="train", interleave=True, skip_unused_depths=True, skip_rays=True)
        ds_tr.times_per_scene = 2
        s_tr = next(iter(ds_tr))
        assert tuple(s_tr["inputs"]["rgb"].shape) == (n_ctx, 3, 512, 1024)
        assert tuple(s_tr["outputs"]["rgb"].shape) == (n_tgt, 3, 512, 1024)
        assert tuple(s_tr["inputs_pix"]["depth_m"].shape) == (n_ctx, 1, 512, 1024)
        assert tuple(s_tr["inputs_pix"]["conf_m"].shape) == (n_ctx, 1, 512, 1024)
        assert torch.all(s_tr["inputs_pix"]["conf_m"] == 0)
        assert tuple(s_tr["inputs_pix"]["conf_m_valid"].shape) == (n_ctx, 1, 1, 1)
        assert not torch.any(s_tr["inputs_pix"]["conf_m_valid"])
        assert tuple(s_tr["inputs_pix"]["rays_o"].shape) == (n_ctx, 1, 1, 3)
        batch_tr = torch.utils.data.default_collate([s_tr])
        gd_tr = model.get_data(batch_tr, for_test=False)
        assert gd_tr["ctx_conf_m"] is None
        assert tuple(gd_tr["ctx_depth_m"].shape) == (1, n_ctx, 1, 512, 1024)

        # Val (atrium) path: real *_conf.npy present + full depth_metric & depth_anywhere
        ds_val = ds_mod.Dataset360Loc(stage="val")
        ds_val.times_per_scene = 2
        s_val = next(iter(ds_val))
        assert tuple(s_val["inputs"]["rgb"].shape) == (n_ctx, 3, 512, 1024)
        assert tuple(s_val["outputs"]["rgb"].shape) == (n_tgt, 3, 512, 1024)
        assert tuple(s_val["inputs_pix"]["depth_m"].shape) == (n_ctx, 1, 512, 1024)
        assert tuple(s_val["inputs_pix"]["conf_m"].shape) == (n_ctx, 1, 512, 1024)
        assert torch.all(s_val["inputs_pix"]["conf_m_valid"])
        assert tuple(s_val["outputs"]["depth"].shape) == (n_tgt, 1, 512, 1024)
        batch_val = torch.utils.data.default_collate([s_val])
        gd_val = model.get_data(batch_val, for_test=True)
        assert gd_val["ctx_conf_m"] is not None
        assert tuple(gd_val["ctx_conf_m"].shape) == (1, n_ctx, 1, 512, 1024)

        ds_da = ds_mod.Dataset360Loc(stage="val", pcc_reference="depth_anywhere")
        ds_da.times_per_scene = 2
        s_da = next(iter(ds_da))
        assert tuple(s_da["outputs"]["depth"].shape) == (n_tgt, 1, 512, 1024)

    # Verify load_360Loc_single_512_da refuses stage="train" and uses num_workers=1
    with pytest.raises(ValueError, match="evaluation loader"):
        loc_s512.load_360Loc_single_512_da(1, stage="train")
    dl_s512_da = loc_s512.load_360Loc_single_512_da(1, stage="val")
    assert dl_s512_da.num_workers == 1 and dl_s512_da.dataset.pcc_reference == "depth_anywhere"

    # End-to-end train.py wiring on plus_loc360_double_512 & plus_loc360_single_512
    cfg_text = FAKE_CONFIG.replace(
        "dataset_params = dict(batch_size_train=2, batch_size_val=1)",
        "dataset_params = dict(batch_size_train=2, batch_size_val=1, skip_unused_depths=True, skip_rays=True)",
    )
    for row in ("plus_loc360_double_512", "plus_loc360_single_512"):
        row_dir = tmp_path / row
        row_dir.mkdir()
        events, _, _ = _run_fake_plus(
            monkeypatch,
            row_dir,
            row,
            ["--switch", "loc360_interleave=true", "--max-steps", "1"],
            config=cfg_text,
        )
        loaders = {ev_item[1]: ev_item[3] for ev_item in events if ev_item[0] == "loader"}
        assert loaders["train"].num_workers == 1 and loaders["val"].num_workers == 1
        assert loaders["train"].dataset.kwargs == {
            "stage": "train",
            "interleave": True,
            "skip_unused_depths": True,
            "skip_rays": True,
        }
        assert loaders["val"].dataset.kwargs == {"stage": "val"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx,v_out", [(2, 4), (1, 3)])
def test_cuda_loc360_512x1024_forward_backward_and_test(v_ctx, v_out):
    """360Loc 512x1024 V=2 (4 targets, ctx=[0,3], nov=[1,2]) & V=1 (3 targets, ctx=[1], nov=[0,2]) on CUDA."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(512, 1024), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), use_unik3d_prior=True, use_unik3d_conf=True,
        use_unik3d_self_cal=True, self_cal_s_min=0.40, self_cal_s_max=1.80, self_cal_n_scales=41,
        self_cal_log_space=True, self_cal_d_max=60.0, self_cal_w_cons_floor=0.15,
        depth_supervision="unik3d_v2", unik3d_clamp_near=True, bg_depth_cap=3.0,
        w_pix_sparse=(1e-4 if v_ctx == 1 else 1e-3), w_s_uni_reg=0.05,
        use_grad_ckpt=True, use_pix_ckpt=(v_ctx == 1), lpips_chunk_size=(1 if v_ctx == 1 else 2),
        w_lpips=0.0, camera_args=dict(resolution=[512, 1024], znear=0.1, zfar=100.0),
    ).to(dev)

    # Train batch mirrors 360Loc 512x1024 train (missing *_conf.npy -> full-res zeros + conf_m_valid=False -> None)
    batch_tr = _make_batch(bs=1, v_ctx=v_ctx, v_out=v_out, h=512, w=1024, device=str(dev), seed=950 + v_ctx, conf_mode="missing_full")
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, rp_fuse, *_ = m(batch_tr, split="train", iter=0, iter_end=13000)
    assert torch.isfinite(loss)
    assert tuple(rp_fuse["image"].shape) == (1, v_out, 3, 512, 1024)
    assert terms["train/has_cal_frac"] == 1.0
    if v_ctx == 1:
        assert "train/loss_s_uni" in terms and math.isfinite(terms["train/loss_s_uni"])
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused params at 360Loc 512x1024 V={v_ctx}: {unused}"
    non_fin = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert non_fin == [], f"Non-finite grads at 360Loc 512x1024 V={v_ctx}: {non_fin}"

    # Eval batch mirrors atrium val (*_conf.npy present at full 512x1024)
    batch_val = _make_batch(bs=1, v_ctx=v_ctx, v_out=v_out, h=512, w=1024, device=str(dev), seed=960 + v_ctx, conf_mode="full")
    m.eval()
    with torch.no_grad():
        preds, _ = m.forward_test(batch_val, render_mode="fuse")
    assert tuple(preds["img"].shape) == (1, v_out, 3, 512, 1024)
    assert tuple(preds["depth"].shape) == (1, v_out, 512, 1024)
    assert torch.isfinite(preds["img"]).all() and torch.isfinite(preds["depth"]).all()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. 360Loc Robustness: use_unik3d_conf, w_cons_floor, clamp_near_nadir, bg_depth_cap=3.0 & 488-key compat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v_ctx", [2, 1])
def test_use_unik3d_conf_toggle_in_get_data(v_ctx):
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    m_def = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, use_unik3d_prior=True, depth_supervision="unik3d_v2", w_lpips=0.0,
    )
    m_off = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, use_unik3d_prior=True, use_unik3d_conf=False, depth_supervision="unik3d_v2", w_lpips=0.0,
    )
    assert m_def.use_unik3d_conf is True and m_off.use_unik3d_conf is False

    batch = _make_batch(bs=1, v_ctx=v_ctx, v_out=3, h=256, w=512, device="cpu", seed=77 + v_ctx, conf_mode="full")
    for for_test in (False, True):
        gd_def = m_def.get_data(batch, for_test=for_test)
        gd_off = m_off.get_data(batch, for_test=for_test)
        assert gd_def["ctx_conf_m"] is not None
        assert torch.equal(gd_def["ctx_conf_m"], batch["inputs_pix"]["conf_m"])
        assert gd_off["ctx_conf_m"] is None
        assert gd_off["ctx_depth_m"] is not None and torch.equal(gd_off["ctx_depth_m"], gd_def["ctx_depth_m"])


def test_w_cons_floor_preserves_dynamic_pixels_and_legacy_bit_identity():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane
    from model.vol_hero.cyl_triplane_net import CylTriPlaneNet
    from model.vol_hero.losses_vol import map_unik3d_confidence
    from model.vol_hero.unik3d_self_cal import calibrate_unik3d_scale_v1_train, calibrate_unik3d_scale_v2

    imgs_v, c2ws_v, d_true_v = _make_exact_room_views(
        [_pose(-0.4, 0.0, 0.0), _pose(0.0, 0.0, 0.0), _pose(0.4, 0.1, 0.15)], h=128, w=256
    )
    imgs2 = imgs_v[[0, 2]].unsqueeze(0).clone()
    c2ws2 = c2ws_v[[0, 2]].unsqueeze(0)
    dm2 = (d_true_v[[0, 2]] / 0.85).unsqueeze(0).clone()
    # Inject zero-consistency moving-operator nadir strip (0.38m + contrasting RGB) and invalid 0.0m pixels
    dm2[:, 0, :, 104:124, 64:192] = 0.38
    imgs2[:, 0, :, 104:124, 64:192] = 1.0 - imgs2[:, 0, :, 104:124, 64:192]
    dm2[:, 0, :, :8, :16] = 0.0
    cm2 = torch.full_like(dm2, 0.010)

    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, cm2, w_cons_floor=bad)
        with pytest.raises(ValueError):
            calibrate_unik3d_scale_v1_train(imgs_v[1:2].unsqueeze(0), c2ws_v[1:2].unsqueeze(0), dm2[:, :1], cm2[:, :1], imgs2, c2ws2, w_cons_floor=bad)
        with pytest.raises(ValueError):
            CylTriPlaneNet(self_cal_w_cons_floor=bad, use_pix_lite=False)
        with pytest.raises(ValueError):
            OmniGaussianCylTriPlane(pansplat_ckpt=None, self_cal_w_cons_floor=bad, w_lpips=0.0)

    # V=2: default vs explicit w_cons_floor=0.0 bit-identical; w_cons_floor=0.15 keeps >= 0.15 * c_norm
    valid2, c_norm2 = map_unik3d_confidence(dm2, cm2, conf_tau=0.02)
    s_def, w_def, hc_def = calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, cm2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    s_z, w_z, hc_z = calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, cm2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, w_cons_floor=0.0)
    s_f, w_f, hc_f = calibrate_unik3d_scale_v2(imgs2, c2ws2, dm2, cm2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, w_cons_floor=0.15)
    assert bool(hc_def[0].item()) is True and torch.equal(s_def, s_z) and torch.equal(w_def, w_z) and torch.equal(hc_def, hc_z)
    assert torch.equal(s_def, s_f) and torch.equal(hc_def, hc_f)
    assert (w_f[valid2] >= 0.15 * c_norm2[valid2] - 1e-6).all()
    assert (w_f[valid2] <= c_norm2[valid2] + 1e-6).all()
    assert torch.allclose(w_f[valid2], 0.15 * c_norm2[valid2] + 0.85 * w_def[valid2], atol=1e-6)
    assert (w_f[~valid2] == 0.0).all()
    # Corrupted dynamic strip must drop near zero under floor=0.0 yet stay >= 0.15*c_norm under floor=0.15
    assert float(w_def[:, 0, :, 108:120, 80:176].mean().item()) < 0.05
    assert (w_f[:, 0, :, 108:120, 80:176] >= 0.15 * c_norm2[:, 0, :, 108:120, 80:176] - 1e-6).all()

    # V=1 train-only calibration: identical invariants
    ctx_img = imgs_v[1:2].unsqueeze(0).clone()
    ctx_c2w = c2ws_v[1:2].unsqueeze(0)
    ctx_dm = (d_true_v[1:2] / 0.85).unsqueeze(0).clone()
    ctx_dm[:, 0, :, 104:124, 64:192] = 0.38
    ctx_img[:, 0, :, 104:124, 64:192] = 1.0 - ctx_img[:, 0, :, 104:124, 64:192]
    ctx_dm[:, 0, :, :8, :16] = 0.0
    ctx_cm = torch.full_like(ctx_dm, 0.010)
    valid1, c_norm1 = map_unik3d_confidence(ctx_dm, ctx_cm, conf_tau=0.02)
    s1_def, w1_def, hc1_def = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, ctx_cm, imgs2, c2ws2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0)
    s1_z, w1_z, hc1_z = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, ctx_cm, imgs2, c2ws2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, w_cons_floor=0.0)
    s1_f, w1_f, hc1_f = calibrate_unik3d_scale_v1_train(ctx_img, ctx_c2w, ctx_dm, ctx_cm, imgs2, c2ws2, s_min=0.40, s_max=1.80, n_scales=41, log_space=True, d_max=60.0, w_cons_floor=0.15)
    assert bool(hc1_def[0].item()) is True and torch.equal(s1_def, s1_z) and torch.equal(w1_def, w1_z) and torch.equal(hc1_def, hc1_z)
    assert torch.equal(s1_def, s1_f) and torch.equal(hc1_def, hc1_f)
    assert (w1_f[valid1] >= 0.15 * c_norm1[valid1] - 1e-6).all()
    assert torch.allclose(w1_f[valid1], 0.15 * c_norm1[valid1] + 0.85 * w1_def[valid1], atol=1e-6)
    assert (w1_f[~valid1] == 0.0).all()


@pytest.mark.parametrize("v_ctx", [1, 2])
def test_clamp_near_nadir_retains_close_nadir_and_pulls_80m_down(v_ctx):
    from model.vol_hero.losses_vol import compute_vol_unik3d_v2_depth_loss

    h_ctx, w_ctx = 64, 128
    c2ws = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, v_ctx, 1, 1)
    if v_ctx == 2:
        c2ws[:, 0, 0, 3], c2ws[:, 1, 0, 3] = -0.35, 0.35
    c_mid = c2ws[:, :, :3, 3].mean(dim=1)
    r_mid = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    s_cal = torch.ones((1, 1), dtype=torch.float32)

    # Only bottom nadir rows [56:64] are populated with 0.38m (< rho_min=0.50m); rest are 0.0 (invalid)
    dm = torch.zeros((1, v_ctx, 1, h_ctx, w_ctx), dtype=torch.float32)
    dm[:, :, :, 56:64, :] = 0.38
    w_cons = torch.full_like(dm, 0.15)

    # Legacy clamp_near_nadir=False drops all 0.38m <= 0.50m pixels -> zero loss & zero grad
    inv_c_off = torch.full((1, 1, 32, 64), 1.0 / 80.0, dtype=torch.float32, requires_grad=True)
    inv_f_off = torch.full((1, 1, 64, 128), 1.0 / 80.0, dtype=torch.float32, requires_grad=True)
    loss_off = compute_vol_unik3d_v2_depth_loss(
        inv_c_off, inv_f_off, c_mid, r_mid, dm, None, c2ws, s_cal,
        w_cons_ctx=w_cons, rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=False,
    )
    assert float(loss_off.item()) == 0.0
    loss_off.backward()
    assert float(inv_c_off.grad.abs().max().item()) == 0.0 and float(inv_f_off.grad.abs().max().item()) == 0.0

    # clamp_near_nadir=True retains 0.38m -> 0.501m in midpoint Z-buffer and yields negative dL/d(inv_rho)
    # so gradient descent increases inv_rho (pulling 80m prediction back down toward 0.501m)
    inv_c_on = torch.full((1, 1, 32, 64), 1.0 / 80.0, dtype=torch.float32, requires_grad=True)
    inv_f_on = torch.full((1, 1, 64, 128), 1.0 / 80.0, dtype=torch.float32, requires_grad=True)
    loss_on = compute_vol_unik3d_v2_depth_loss(
        inv_c_on, inv_f_on, c_mid, r_mid, dm, None, c2ws, s_cal,
        w_cons_ctx=w_cons, rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=True,
    )
    assert torch.isfinite(loss_on) and float(loss_on.item()) > 1.0
    loss_on.backward()
    assert torch.isfinite(inv_c_on.grad).all() and torch.isfinite(inv_f_on.grad).all()
    assert float(inv_c_on.grad[:, :, 28:, :].min().item()) < -1e-4
    assert float(inv_f_on.grad[:, :, 56:, :].min().item()) < -1e-4
    assert (inv_f_on.grad <= 0.0).all()

    # Sub-0.10m invalid depths must stay excluded even with clamp_near_nadir=True
    dm_tiny = torch.zeros_like(dm)
    dm_tiny[:, :, :, 56:64, :] = 0.08
    loss_tiny = compute_vol_unik3d_v2_depth_loss(
        inv_c_on.detach(), inv_f_on.detach(), c_mid, r_mid, dm_tiny, None, c2ws, s_cal,
        w_cons_ctx=w_cons, rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=True,
    )
    assert float(loss_tiny.item()) == 0.0


def test_bg_depth_cap_3x_bound_and_488_key_compat():
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane
    from model.vol_hero.cyl_triplane_net import CylTriPlaneNet

    m_base = OmniGaussianCylTriPlane(pansplat_ckpt=None)
    m_fix = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(512, 1024), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), use_unik3d_prior=True, use_unik3d_conf=False,
        use_unik3d_self_cal=True, self_cal_s_min=0.40, self_cal_s_max=1.80, self_cal_n_scales=41,
        self_cal_log_space=True, self_cal_d_max=60.0, self_cal_w_cons_floor=0.15,
        depth_supervision="unik3d_v2", unik3d_clamp_near=True, bg_depth_cap=3.0,
    )
    assert m_fix.bg_depth_cap == pytest.approx(3.0) and m_fix.vol_net.bg_depth_cap == pytest.approx(3.0)
    assert m_fix.self_cal_w_cons_floor == pytest.approx(0.15) and m_fix.vol_net.self_cal_w_cons_floor == pytest.approx(0.15)
    assert m_fix.use_unik3d_conf is False and m_fix.unik3d_clamp_near is True

    sd_base, sd_fix = m_base.state_dict(), m_fix.state_dict()
    assert len(sd_base) == 488 and len(sd_fix) == 488 and list(sd_base.keys()) == list(sd_fix.keys())
    missing, unexpected = m_fix.load_state_dict(sd_base, strict=True)
    assert missing == [] and unexpected == []

    # Verify bg_depth_cap=3.0 strictly caps rho_bg <= 3.0 * rho_c in CylTriPlaneNet even under extreme BG logit
    torch.manual_seed(1111)
    net_cap = CylTriPlaneNet(
        rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5, u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95),
        bg_depth_cap=3.0, use_pix_lite=False, use_unik3d_prior=False,
    ).eval()
    net_nocap = CylTriPlaneNet(
        rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5, u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95),
        bg_depth_cap=None, use_pix_lite=False, use_unik3d_prior=False,
    ).eval()
    net_nocap.load_state_dict(net_cap.state_dict(), strict=True)
    with torch.no_grad():
        net_cap.bg_depth_head[-1].bias.fill_(-20.0)
        net_nocap.bg_depth_head[-1].bias.fill_(-20.0)
        bb_feats = {
            "trans_features": [
                torch.randn(1, 2, 128, 32, 64),
                torch.randn(1, 2, 96, 64, 128),
                torch.randn(1, 2, 64, 128, 256),
                torch.randn(1, 2, 32, 256, 512),
            ],
            "cnn_features": [None, None, None, torch.randn(1, 2, 32, 256, 512)],
        }
        imgs = torch.rand(1, 2, 3, 256, 512)
        c2ws = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
        c2ws[:, 0, 0, 3], c2ws[:, 1, 0, 3] = -0.3, 0.3
        out_cap = net_cap(bb_feats, imgs, c2ws)
        out_nocap = net_nocap(bb_feats, imgs, c2ws)

    rho_c = 1.0 / out_cap["inv_rho_c"]
    rho_bg_cap = 1.0 / out_cap["inv_rho_bg"]
    rho_bg_nocap = 1.0 / out_nocap["inv_rho_bg"]
    assert (rho_bg_cap <= 3.0 * rho_c + 1e-4).all()
    assert (rho_bg_cap <= 100.0 + 1e-4).all()
    assert float((rho_bg_nocap / rho_c).max().item()) > 3.5


def test_mixed_conf_collate_get_data_conf_m_valid_handling():
    """get_data() maps all-False -> None, masks False views NaN-safely to 0.0 -> exp(0)==1.0, and validates shapes."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane
    from model.vol_hero.losses_vol import map_unik3d_confidence

    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, use_unik3d_prior=True, use_unik3d_conf=True, depth_supervision="unik3d_v2", w_lpips=0.0
    )
    batch = _make_batch(bs=2, v_ctx=2, v_out=3, h=256, w=512, device="cpu", seed=808, conf_mode="full", textured=False)

    # 1. All-False conf_m_valid (even with NaNs in conf_m) -> ctx_conf_m is None
    b_all_false = {
        **batch,
        "inputs_pix": {
            **batch["inputs_pix"],
            "conf_m": torch.full_like(batch["inputs_pix"]["conf_m"], float("nan")),
            "conf_m_valid": torch.zeros(2, 2, 1, 1, 1, dtype=torch.bool),
        },
    }
    assert m.get_data(b_all_false, for_test=False)["ctx_conf_m"] is None

    # 2. Mixed conf_m_valid: sample 0 view 0 True (0.02), sample 0 view 1 False (NaN), sample 1 both False (99.0)
    cm_mixed = torch.full((2, 2, 1, 256, 512), 99.0, dtype=torch.float32)
    cm_mixed[0, 0] = 0.02
    cm_mixed[0, 1] = float("nan")
    cmv_mixed = torch.tensor([[[[[True]]], [[[False]]]], [[[[False]]], [[[False]]]]], dtype=torch.bool)
    b_mixed = {
        **batch,
        "inputs_pix": {**batch["inputs_pix"], "conf_m": cm_mixed, "conf_m_valid": cmv_mixed},
    }
    gd_mixed = m.get_data(b_mixed, for_test=False)
    cm_out = gd_mixed["ctx_conf_m"]
    assert cm_out is not None and torch.isfinite(cm_out).all()
    assert torch.allclose(cm_out[0, 0], torch.full((1, 256, 512), 0.02))
    assert torch.all(cm_out[0, 1] == 0.0) and torch.all(cm_out[1] == 0.0)
    # Downstream map_unik3d_confidence(..., conf_tau=0.02) gives exact exp(-0/0.02) == 1.0 on False views
    _, c_norm = map_unik3d_confidence(gd_mixed["ctx_depth_m"], cm_out, conf_tau=0.02)
    assert torch.allclose(c_norm[0, 1], torch.ones_like(c_norm[0, 1]), atol=1e-6)
    assert torch.allclose(c_norm[1], torch.ones_like(c_norm[1]), atol=1e-6)
    assert torch.allclose(c_norm[0, 0], torch.full_like(c_norm[0, 0], math.exp(-1.0)), atol=1e-6)

    # 3. Also accepts compact (B, V) and (B, V, 1) boolean masks
    b_bv = {
        **batch,
        "inputs_pix": {**batch["inputs_pix"], "conf_m": cm_mixed, "conf_m_valid": cmv_mixed.view(2, 2)},
    }
    assert torch.equal(m.get_data(b_bv, for_test=False)["ctx_conf_m"], cm_out)

    # 4. Invalid conf_m_valid type or shape raises ValueError
    with pytest.raises(ValueError, match="conf_m_valid"):
        m.get_data({**batch, "inputs_pix": {**batch["inputs_pix"], "conf_m_valid": [True, False]}}, for_test=False)
    with pytest.raises(ValueError, match="conf_m_valid"):
        m.get_data(
            {**batch, "inputs_pix": {**batch["inputs_pix"], "conf_m_valid": torch.ones(2, 3, 1, 1, 1, dtype=torch.bool)}},
            for_test=False,
        )


# ---------------------------------------------------------------------------
# 5. Unified Release: sup_c_floor=0.20, deadzone 1-PCC, & 8-config parity
# ---------------------------------------------------------------------------


def test_sup_c_floor_restores_high_uncertainty_nadir_and_legacy_bit_identical():
    """sup_c_floor=0.20 restores Z-buffer & l_rd coverage on conf_m=0.08 (c_norm=0.018),
    keeps invalid pixels masked out, leaves default 0.0 bit-identical, and never alters conf_in to CylTriPlaneNet."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane
    from model.vol_hero.losses_vol import (
        apply_unik3d_sup_c_floor,
        compute_deadzone_metric_unik3d_loss,
        compute_vol_unik3d_v2_depth_loss,
        map_unik3d_confidence,
    )

    h_ctx, w_ctx = 64, 128
    c2ws = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    c2ws[:, 0, 0, 3], c2ws[:, 1, 0, 3] = -0.30, 0.30
    c_mid = c2ws[:, :, :3, 3].mean(dim=1)
    r_mid = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    s_cal = torch.ones((1, 1), dtype=torch.float32)

    # Upper rows: confident static scene at 4.0m (conf_m=0.005 -> c_norm=0.779);
    # Bottom nadir rows [56:64]: 360Loc moving operator at 0.45m with conf_m=0.08 -> c_norm=0.0183 (< 0.05) & w_cons=0.0027;
    # Top rows [0:4]: invalid dm=0.0.
    dm = torch.full((1, 2, 1, h_ctx, w_ctx), 4.0, dtype=torch.float32)
    dm[:, :, :, 56:64, :] = 0.45
    dm[:, :, :, :4, :] = 0.0
    cm = torch.full_like(dm, 0.005)
    cm[:, :, :, 56:64, :] = 0.08
    valid_2d, c_norm = map_unik3d_confidence(dm, cm, conf_tau=0.02)
    assert float(c_norm[:, :, :, 56:64, :].mean().item()) == pytest.approx(math.exp(-4.0), abs=1e-4)
    w_cons = torch.where(valid_2d, c_norm, torch.zeros_like(c_norm))
    w_cons[:, :, :, 56:64, :] = 0.15 * c_norm[:, :, :, 56:64, :]  # ~0.00275

    # Invalid sup_c_floor validation
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            compute_vol_unik3d_v2_depth_loss(
                torch.full((1, 1, 32, 64), 0.25), torch.full((1, 1, 64, 128), 0.25),
                c_mid, r_mid, dm, cm, c2ws, s_cal, w_cons_ctx=w_cons, sup_c_floor=bad,
            )
        with pytest.raises(ValueError):
            apply_unik3d_sup_c_floor(w_cons, dm, cm, sup_c_floor=bad)
        with pytest.raises(ValueError):
            OmniGaussianCylTriPlane(pansplat_ckpt=None, unik3d_sup_c_floor=bad, w_lpips=0.0)

    # Prediction sits at 4.0m everywhere (inside ±12% deadzone for the 4.0m upper shell even with ±0.30m baseline,
    # yet way too far vs the 0.45m->0.501m nadir operator).
    inv_c_base = torch.full((1, 1, 32, 64), 1.0 / 4.0, dtype=torch.float32)
    inv_f_base = torch.full((1, 1, 64, 128), 1.0 / 4.0, dtype=torch.float32)

    # 1. Legacy default vs explicit sup_c_floor=0.0: bit-identical, and high-uncertainty nadir drops out (zero loss/grad)
    ic_def, if_def = inv_c_base.clone().requires_grad_(True), inv_f_base.clone().requires_grad_(True)
    ic_z, if_z = inv_c_base.clone().requires_grad_(True), inv_f_base.clone().requires_grad_(True)
    l_def = compute_vol_unik3d_v2_depth_loss(
        ic_def, if_def, c_mid, r_mid, dm, cm, c2ws, s_cal, w_cons_ctx=w_cons,
        rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=True,
    )
    l_z = compute_vol_unik3d_v2_depth_loss(
        ic_z, if_z, c_mid, r_mid, dm, cm, c2ws, s_cal, w_cons_ctx=w_cons,
        rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=True, sup_c_floor=0.0,
    )
    assert torch.equal(l_def, l_z) and float(l_def.item()) == 0.0
    l_def.backward()
    assert float(ic_def.grad.abs().max().item()) == 0.0 and float(if_def.grad.abs().max().item()) == 0.0

    # 2. sup_c_floor=0.20 restores nadir into valid_z & midpoint Z-buffer -> strong loss & negative grad pulling 4m down
    ic_f, if_f = inv_c_base.clone().requires_grad_(True), inv_f_base.clone().requires_grad_(True)
    l_fl = compute_vol_unik3d_v2_depth_loss(
        ic_f, if_f, c_mid, r_mid, dm, cm, c2ws, s_cal, w_cons_ctx=w_cons,
        rho_min=0.5, rho_max=100.0, deadzone=0.12, clamp_near_nadir=True, sup_c_floor=0.20,
    )
    assert torch.isfinite(l_fl) and float(l_fl.item()) > 0.2
    l_fl.backward()
    assert torch.isfinite(ic_f.grad).all() and torch.isfinite(if_f.grad).all()
    assert float(ic_f.grad[:, :, 24:, :].min().item()) < -1e-4
    assert float(if_f.grad[:, :, 48:, :].min().item()) < -1e-4
    assert (ic_f.grad <= 0.0).all() and (if_f.grad <= 0.0).all()
    # Invalid top rows [0:4] must remain unsupervised (zero grad) even with sup_c_floor=0.20
    assert float(if_f.grad[:, :, :2, :].abs().max().item()) == 0.0

    # 3. apply_unik3d_sup_c_floor + l_rd: bit-identical at 0.0; floors conf_m=0.08 nadir to 0.20 while preserving invalid=0
    w_rd_0 = apply_unik3d_sup_c_floor(w_cons, dm, cm, sup_c_floor=0.0)
    assert w_rd_0 is w_cons
    w_rd_20 = apply_unik3d_sup_c_floor(w_cons, dm, cm, sup_c_floor=0.20)
    assert torch.allclose(w_rd_20[:, :, :, 56:64, :], torch.full_like(w_rd_20[:, :, :, 56:64, :], 0.20), atol=1e-6)
    assert torch.allclose(w_rd_20[:, :, :, 8:52, :], w_cons[:, :, :, 8:52, :], atol=1e-6)
    assert torch.all(w_rd_20[~valid_2d] == 0.0)

    pred_rd_0 = dm.clamp(min=0.5).clone()
    pred_rd_0[:, :, :, 56:64, :] = 80.0
    pred_rd_0.requires_grad_(True)
    pred_rd_20 = pred_rd_0.detach().clone().requires_grad_(True)
    l_rd_0 = compute_deadzone_metric_unik3d_loss(pred_rd_0, dm, w_rd_0, min_depth=0.25, rho_max=100.0, deadzone=0.12)
    l_rd_20 = compute_deadzone_metric_unik3d_loss(pred_rd_20, dm, w_rd_20, min_depth=0.25, rho_max=100.0, deadzone=0.12)
    l_rd_0.backward()
    l_rd_20.backward()
    assert float(l_rd_20.item()) > 40.0 * float(l_rd_0.item())
    assert float(pred_rd_20.grad[:, :, :, 56:64, :].mean().item()) > 40.0 * float(pred_rd_0.grad[:, :, :, 56:64, :].mean().item())

    # 4. conf_in passed to CylTriPlaneNet is NEVER modified by unik3d_sup_c_floor
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, use_unik3d_prior=True, use_unik3d_conf=True, depth_supervision="unik3d_v2",
        unik3d_sup_c_floor=0.20, w_lpips=0.0,
    )
    batch = _make_batch(bs=1, v_ctx=2, v_out=3, h=256, w=512, device="cpu", seed=505, conf_mode="full", textured=False)
    batch["inputs_pix"]["conf_m"][:, :, :, 224:, :] = 0.08
    gd = m.get_data(batch, for_test=False)
    assert torch.equal(gd["ctx_conf_m"], batch["inputs_pix"]["conf_m"])


def test_compute_deadzone_depth_pcc_loss_invariants_and_nadir_pullback():
    """Deadzone 1-PCC gives exact 0 + 0 grad inside deadzone, strong corrective grad on 5% nadir
    80m explosion, affine/scale invariance, close-nadir retention, and finite safe behavior on empty/flat edge cases."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane
    from model.vol_hero.losses_vol import compute_deadzone_depth_pcc_loss

    h, w = 64, 128
    rows = torch.linspace(0.0, math.pi, h, dtype=torch.float32).view(1, 1, 1, h, 1)
    cols = torch.linspace(0.0, 2.0 * math.pi, w, dtype=torch.float32).view(1, 1, 1, 1, w)
    # Realistic 0.35m..14m panorama with close nadir rows [60:64] (~5% pixels) at 0.35m..0.50m
    ref = (5.0 + 4.5 * torch.sin(rows) + 2.0 * torch.cos(2.0 * cols)).expand(1, 2, 1, h, w).clone()
    ref[:, :, :, 60:64, :] = 0.40

    # 1. Exact 0.0 loss + exact 0.0 grad when PCC >= 1 - dz (both exact match and mild noise with PCC ~ 0.96 >= 0.92)
    p_exact = ref.clone().requires_grad_(True)
    l_exact = compute_deadzone_depth_pcc_loss(p_exact, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert float(l_exact.item()) == 0.0
    l_exact.backward()
    assert torch.isfinite(p_exact.grad).all() and float(p_exact.grad.abs().max().item()) == 0.0

    gen = torch.Generator().manual_seed(1111)
    p_mild = (ref + 0.45 * torch.randn(ref.shape, generator=gen)).clamp(min=0.30).detach().requires_grad_(True)
    l_mild = compute_deadzone_depth_pcc_loss(p_mild, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert float(l_mild.item()) == 0.0
    l_mild.backward()
    assert torch.isfinite(p_mild.grad).all() and float(p_mild.grad.abs().max().item()) == 0.0

    # 2. Strong corrective grad when a ~5% nadir patch (3 rows of 64 = 4.7%) jumps from 0.40m to 80m
    p_expl = ref.clone()
    p_expl[:, :, :, 61:64, :] = 80.0
    p_expl.requires_grad_(True)
    l_expl = compute_deadzone_depth_pcc_loss(p_expl, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert torch.isfinite(l_expl) and float(l_expl.item()) > 0.50
    l_expl.backward()
    assert torch.isfinite(p_expl.grad).all()
    # Gradient descent subtracts lr * grad -> positive grad on 80m nadir pulls it strictly DOWN
    assert float(p_expl.grad[:, :, :, 61:64, :].min().item()) > 0.0
    assert float(p_expl.grad[:, :, :, 61:64, :].sum().item()) > 1e-3

    # 3. Exact affine / scale invariance (stays strictly inside [min_depth, rho_max])
    p_base = (ref * 1.1 + 1.5 * torch.sin(3.0 * cols)).clamp(min=0.5, max=30.0)
    p_base[:, :, :, 58:64, :] = 25.0  # ensure PCC < 0.92 so loss is strictly positive
    l_ref = compute_deadzone_depth_pcc_loss(p_base, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert float(l_ref.item()) > 0.10
    l_aff_p = compute_deadzone_depth_pcc_loss(2.5 * p_base + 3.0, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    l_aff_r = compute_deadzone_depth_pcc_loss(p_base, 1.8 * ref + 1.0, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert float(l_aff_p.item()) == pytest.approx(float(l_ref.item()), abs=1e-5)
    assert float(l_aff_r.item()) == pytest.approx(float(l_ref.item()), abs=1e-5)

    # 4. Close-range 0.10..0.50m nadir pixels ARE retained (moving ref=0.30 -> 0.05 excludes them & changes loss)
    ref_close = ref.clone()
    ref_close[:, :, :, 61:64, :] = 0.30
    ref_inval = ref.clone()
    ref_inval[:, :, :, 61:64, :] = 0.05  # <= 0.1 -> excluded
    l_close = compute_deadzone_depth_pcc_loss(p_expl.detach(), ref_close, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    l_inval = compute_deadzone_depth_pcc_loss(p_expl.detach(), ref_inval, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert float(l_close.item()) > 0.50 and float(l_inval.item()) == 0.0

    # 5. Edge cases: None ref, empty mask (ref=0 / ref=NaN / < min_valid), constant ref -> exact 0 + 0 finite grad
    for ref_edge in (
        None,
        torch.zeros_like(ref),
        torch.full_like(ref, float("nan")),
        torch.full_like(ref, 4.0),  # constant ref (var_r == 0)
    ):
        p_e = p_base.clone().requires_grad_(True)
        l_e = compute_deadzone_depth_pcc_loss(p_e, ref_edge, min_depth=0.25, rho_max=100.0, deadzone=0.08)
        assert float(l_e.item()) == 0.0
        l_e.backward()
        assert torch.isfinite(p_e.grad).all() and float(p_e.grad.abs().max().item()) == 0.0

    # Flat constant pred (var_p == 0) with non-constant ref -> finite positive loss (1 - dz) & finite non-zero grad
    p_flat = torch.full_like(ref, 5.0, requires_grad=True)
    l_flat = compute_deadzone_depth_pcc_loss(p_flat, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert torch.isfinite(l_flat) and float(l_flat.item()) == pytest.approx(0.92, abs=1e-5)
    l_flat.backward()
    assert torch.isfinite(p_flat.grad).all() and float(p_flat.grad.abs().max().item()) > 0.0

    # NaN in pred masked cleanly without leaking NaN into grad
    p_nan = p_expl.detach().clone()
    p_nan[:, :, :, 0, 0] = float("nan")
    p_nan.requires_grad_(True)
    l_nan = compute_deadzone_depth_pcc_loss(p_nan, ref, min_depth=0.25, rho_max=100.0, deadzone=0.08)
    assert torch.isfinite(l_nan) and float(l_nan.item()) > 0.50
    l_nan.backward()
    assert torch.isfinite(p_nan.grad).all() and float(p_nan.grad[:, :, :, 0, 0].abs().max().item()) == 0.0

    # Validation checks
    for bad_dz in (-0.01, 2.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            compute_deadzone_depth_pcc_loss(p_base, ref, deadzone=bad_dz)
        with pytest.raises(ValueError):
            OmniGaussianCylTriPlane(pansplat_ckpt=None, rd_pcc_deadzone=bad_dz, w_lpips=0.0)
    for bad_w in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            OmniGaussianCylTriPlane(pansplat_ckpt=None, w_rd_pcc=bad_w, w_lpips=0.0)


def test_all_8_uni100_configs_identical_hparams_488_keys_and_strict_cross_res_load():
    """Verify all 8 CylinderSplat+ configs share identical unified hyperparams, exact 488 state_dict keys,
    strict=True cross-resolution weight load, and default 15m backward compatibility."""
    config = pytest.importorskip("mmengine.config")
    from builder import builder as model_builder
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    import_models()
    unified_keys = (
        "rho_min", "rho_max", "r0", "z0", "u_r_bounds", "u_z_bounds", "bg_depth_cap",
        "use_unik3d_prior", "use_unik3d_conf", "use_unik3d_self_cal",
        "self_cal_s_min", "self_cal_s_max", "self_cal_n_scales", "self_cal_log_space",
        "self_cal_d_max", "self_cal_w_cons_floor", "depth_supervision",
        "unik3d_deadzone", "unik3d_decay_frac", "unik3d_decay_floor",
        "unik3d_clamp_near", "unik3d_sup_c_floor", "w_rd_pcc", "rd_pcc_deadzone",
    )
    ref_hparams = None
    ref_sd = None
    built_models = {}
    for rel, *_ in ALL_8_PLUS_CONFIGS:
        cfg = config.Config.fromfile(os.path.join(REPO_ROOT, rel))
        switches.apply(cfg, [])
        hparams = {k: cfg.model[k] for k in unified_keys}
        hparams["znear"], hparams["zfar"], hparams["seed"] = cfg.camera_args.znear, cfg.camera_args.zfar, cfg.seed
        if ref_hparams is None:
            ref_hparams = hparams
        else:
            assert hparams == ref_hparams, f"Unified hyperparam drift in {rel}: {hparams} != {ref_hparams}"

        m_cfg = dict(cfg.model)
        m_cfg["pansplat_ckpt"] = None
        m = model_builder.build(m_cfg)
        sd = m.state_dict()
        assert len(sd) == 488, f"{rel}: expected 488 keys, got {len(sd)}"
        if ref_sd is None:
            ref_sd = sd
        else:
            assert list(sd.keys()) == list(ref_sd.keys()), f"state_dict key mismatch in {rel}"
            for k in ref_sd:
                assert sd[k].shape == ref_sd[k].shape, f"Shape mismatch on {k} in {rel}"
            missing, unexpected = m.load_state_dict(ref_sd, strict=True)
            assert missing == [] and unexpected == []
        built_models[rel] = m

    # Cross-res strict load from 512x1024 back into 256x512
    sd_512 = built_models["configs/OmniScene/cylindersplat_plus/cylindersplat_plus_loc360_double_512x1024.py"].state_dict()
    missing, unexpected = built_models["configs/OmniScene/cylindersplat_plus/cylindersplat_plus_mp3d_double_256x512.py"].load_state_dict(
        sd_512, strict=True
    )
    assert missing == [] and unexpected == []

    # Default model arguments preserve 15m backward compatibility
    m_def = OmniGaussianCylTriPlane(pansplat_ckpt=None, w_lpips=0.0)
    assert m_def.rho_max == 15.0
    assert m_def.unik3d_sup_c_floor == 0.0
    assert m_def.w_rd_pcc == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("v_ctx", [2, 1])
def test_cuda_final_frozen_uni100_non_decaying_rd_pcc_and_zero_gt(v_ctx):
    """End-to-end CUDA test of unified hyperparams: non-decaying w_rd_pcc * l_rd_pcc,
    logged loss_rd_pcc, 0 unused params, finite grads, and strict 0-GT invariance."""
    from model.omni_gs_cyl_triplane import OmniGaussianCylTriPlane

    dev = torch.device(f"cuda:{_select_idle_cuda_devices(1)[0]}")
    torch.cuda.set_device(dev)
    torch.manual_seed(1111)
    m = OmniGaussianCylTriPlane(
        pansplat_ckpt=None, surf_hw=(256, 512), rho_min=0.5, rho_max=100.0, r0=2.5, z0=2.5,
        u_r_bounds=(0.03, 0.975), u_z_bounds=(0.05, 0.95), bg_depth_cap=3.0,
        use_unik3d_prior=True, use_unik3d_conf=True, use_unik3d_self_cal=True,
        self_cal_s_min=0.40, self_cal_s_max=1.80, self_cal_n_scales=41, self_cal_log_space=True,
        self_cal_d_max=60.0, self_cal_w_cons_floor=0.15, depth_supervision="unik3d_v2",
        unik3d_deadzone=0.12, unik3d_decay_frac=0.35, unik3d_decay_floor=0.15,
        unik3d_clamp_near=True, unik3d_sup_c_floor=0.20, w_rd_pcc=0.025, rd_pcc_deadzone=0.08,
        w_pix_sparse=(1e-4 if v_ctx == 1 else 1e-3), w_s_uni_reg=0.05,
        w_lpips=0.0, camera_args=dict(resolution=[256, 512], znear=0.1, zfar=100.0),
    ).to(dev)
    batch = _make_batch(bs=1, v_ctx=v_ctx, v_out=3, h=256, w=512, device=str(dev), seed=606 + v_ctx, conf_mode="full")

    # Forward + backward with bf16 autocast -> 0 unused params, finite grads, loss_rd_pcc logged
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss, terms, *_ = m(batch, split="train", iter=0, iter_end=10000)
    assert torch.isfinite(loss)
    assert "train/loss_rd_pcc" in terms and math.isfinite(terms["train/loss_rd_pcc"]) and terms["train/loss_rd_pcc"] >= 0.0
    loss.backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused params in unified 100m V={v_ctx}: {unused}"
    non_fin = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert non_fin == [], f"Non-finite grads in unified 100m V={v_ctx}: {non_fin}"

    # Verify w_rd_pcc * l_rd_pcc is strictly NON-DECAYING at both iter=0 (uni_decay=1.0) and iter=10000 (uni_decay=0.15)
    m.eval()
    with torch.no_grad():
        for it in (0, 10000):
            m.w_rd_pcc = 0.025
            l_on, t_on, *_ = m(batch, split="val", iter=it, iter_end=10000)
            m.w_rd_pcc = 0.0
            l_off, t_off, *_ = m(batch, split="val", iter=it, iter_end=10000)
            assert "val/loss_rd_pcc" in t_on and "val/loss_rd_pcc" not in t_off
            assert float((l_on - l_off).item()) == pytest.approx(0.025 * t_on["val/loss_rd_pcc"], abs=1e-5)

    # Strict 0-GT: corrupting depth_gt/mask_gt gives bit-identical forward loss
    m.w_rd_pcc = 0.025
    b_corrupt = {
        **batch,
        "inputs_pix": {**batch["inputs_pix"], "depth_gt": torch.full((1, v_ctx, 1, 256, 512), float("nan"), device=dev)},
        "outputs": {**batch["outputs"], "depth_gt": torch.full((1, 3, 1, 256, 512), 1e9, device=dev)},
    }
    with torch.no_grad():
        l_clean, t_clean, *_ = m(batch, split="val", iter=0, iter_end=10000)
        l_corr, t_corr, *_ = m(b_corrupt, split="val", iter=0, iter_end=10000)
        assert float(l_clean.item()) == float(l_corr.item())
        assert t_clean["val/loss_rd_pcc"] == t_corr["val/loss_rd_pcc"]
    torch.cuda.empty_cache()
