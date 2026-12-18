"""Cyl-TriPlane: V-Agnostic True Unified Midpoint Cylindrical Tri-Plane Gaussian Network (V >= 1).

Stage A: Smooth contracted cylinder (64x64x128) -> CylTriPlaneCoarseNet (ZERO 3D U-Net: 1x CylConv3d
  stem -> 3 cylindrical 2D planes -> 3x AvgPool2d 2D U-Nets + 3L Cross-Plane Attention -> FP32 2D ray
  query + add/mul fusion + 4k mono_prior -> 1x CylConv3d refine) -> main-peak & 2nd-peak BG.
Stage B: V-agnostic fine thin-shell (R_fine=12, 128x256, 45->24 ch).
Stage C: V-agnostic 2-Tier Pure Volume (T1 256x512 SH deg=2, tangent [0.25,1.35] init ~0.65; T3 64x128 DC BG).
Stage D: V-agnostic 9-cue Pix-Lite + bounded continuous 3D ray-angle vMF ([10, 250], init 80).
"""
import math, numbers
from typing import Dict, Optional, Tuple
import torch, torch.nn as nn, torch.nn.functional as F
from torch import Tensor
from .cyl_ops import CylConv2d, CylConv3d, CylResBlock3d, build_cyl_zbuf, build_unit_rays_mid, circular_upsample_2d, project_and_sample_erp, query_occ_from_zbuf
from .losses_vol import map_unik3d_confidence
from .sh_cov_utils import SH_C0, _safe_normalize, build_covariance_world_wxyz, build_sph_tangent_frames, eval_sh_deg2
from .unik3d_self_cal import calibrate_unik3d_scale_v2

def _check_int(name: str, val, div: int = 1, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val or val % div != 0: raise ValueError(f"{name}: {val!r}")
    return int(val)
def _check_real(name: str, val) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real) or not math.isfinite(float(val)): raise ValueError(f"{name}: {val!r}")
    return float(val)
def _compute_mid_frame_v(c2w_ctx: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Canonical midpoint frame for ANY V >= 1 (V=1 -> exact (c_0, R_0); V>=2 -> SO(3) polar mean)."""
    if c2w_ctx.ndim != 4 or c2w_ctx.shape[1] < 1 or c2w_ctx.shape[2:] != (4, 4):
        raise ValueError(f"Expected c2w_ctx [B, V>=1, 4, 4], got {tuple(c2w_ctx.shape)}")
    with torch.cuda.amp.autocast(enabled=False):
        c2w = c2w_ctx.float()
        b, v, c_mid, r_all = c2w.shape[0], c2w.shape[1], c2w[:, :, :3, 3].mean(dim=1), c2w[:, :, :3, :3]
        if v == 1: r_mid = r_all[:, 0]
        else:
            same = (r_all - r_all[:, :1]).abs().amax(dim=(1, 2, 3)) <= 1e-5
            u, _, vh = torch.linalg.svd(r_all.mean(dim=1))
            d = torch.eye(3, device=c2w.device).unsqueeze(0).repeat(b, 1, 1)
            d[:, 2, 2] = torch.where(torch.linalg.det(torch.matmul(u, vh)) < 0.0, -torch.ones(b, device=c2w.device), torch.ones(b, device=c2w.device))
            r_mid = torch.where(same.view(-1, 1, 1), r_all[:, 0], torch.matmul(torch.matmul(u, d), vh))
        t_mid2w = torch.eye(4, device=c2w.device, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)
        t_mid2w[:, :3, :3], t_mid2w[:, :3, 3] = r_mid, c_mid
        t_mid2cam = torch.matmul(torch.inverse(c2w), t_mid2w.unsqueeze(1))
    return c_mid, r_mid, t_mid2w, t_mid2cam
def _sph_to_pts(rho: Tensor, theta: Tensor, phi: Tensor) -> Tensor:
    sp = torch.sin(phi)
    return torch.cat((-rho * sp * torch.sin(theta), -rho * torch.cos(phi), -rho * sp * torch.cos(theta)), dim=1).permute(0, 2, 3, 1)
def _decode_scales_rot(rho: Tensor, sin_p: Tensor, h: int, w: int, mult: Tensor, rot_raw: Tensor, scale_max: float, lead: Tuple[int, ...]) -> Tuple[Tensor, Tensor]:
    c_phi = rho * (math.pi / h)
    c_th = (rho * sin_p * (2.0 * math.pi / w)).clamp(min=0.25 * c_phi)
    sc = (scale_max * torch.tanh((torch.cat((c_th, c_phi, 0.5 * c_phi), dim=1) * mult) / scale_max)).permute(0, 2, 3, 1).reshape(*lead, 3)
    return sc, F.normalize(rot_raw.permute(0, 2, 3, 1).reshape(*lead, 4) + rot_raw.new_tensor([1.0, 0.0, 0.0, 0.0]), dim=-1)
def _blend_vis_rgb_v(hal_logit: Tensor, c_hal_raw: Tensor, occ_v: Tensor, alpha_occ: Tensor, rgb_re: Tensor) -> Tensor:
    b, v, _, h, w = occ_v.shape
    vw = F.softmax(torch.cat((-alpha_occ * occ_v.clamp(min=0.0), hal_logit.unsqueeze(1)), dim=1), dim=1)
    return ((vw[:, :v] * rgb_re.view(b, v, 3, h, w)).sum(dim=1) + vw[:, v] * torch.sigmoid(c_hal_raw)).permute(0, 2, 3, 1).reshape(b, h * w, 3)
def _conv2d(ic: int, oc: int, circular_w: bool, gn: int = 8, act: bool = True) -> nn.Module:
    if circular_w: return CylConv2d(ic, oc, k=3, stride=1, gn=gn, act=act)
    return nn.Sequential(*([nn.Conv2d(ic, oc, 3, padding=1, bias=(gn == 0))] + ([nn.GroupNorm(min(gn, oc), oc)] if gn > 0 else []) + ([nn.GELU()] if act else [])))

class _PlaneRes2d(nn.Module):
    def __init__(self, ch: int, circular_w: bool):
        super().__init__()
        self.c1, self.c2, self.act = _conv2d(ch, ch, circular_w, act=True), _conv2d(ch, ch, circular_w, act=False), nn.GELU()
    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.c2(self.c1(x)))

class _PlaneUNet2D(nn.Module):
    """Phase-aligned 2D U-Net (exact AvgPool2d(2); circular-W for P_zt/P_rt, standard 2D for P_rz)."""
    def __init__(self, c0: int, circular_w: bool):
        super().__init__()
        c1, c2 = c0 * 2, c0 * 4
        self.circular_w = bool(circular_w)
        self.enc0 = _PlaneRes2d(c0, circular_w)
        self.down1, self.enc1 = nn.Sequential(nn.AvgPool2d(2), _conv2d(c0, c1, circular_w)), _PlaneRes2d(c1, circular_w)
        self.down2, self.enc2 = nn.Sequential(nn.AvgPool2d(2), _conv2d(c1, c2, circular_w)), _PlaneRes2d(c2, circular_w)
        self.dec1_fuse, self.dec1 = _conv2d(c2 + c1, c1, circular_w), _PlaneRes2d(c1, circular_w)
        self.dec0_fuse, self.dec0 = _conv2d(c1 + c0, c0, circular_w), _PlaneRes2d(c0, circular_w)
    def _up(self, x: Tensor) -> Tensor:
        return circular_upsample_2d(x, 2) if self.circular_w else F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        e0 = self.enc0(x)
        e1 = self.enc1(self.down1(e0))
        return e0, e1, self.enc2(self.down2(e1))
    def decode(self, b2: Tensor, e1: Tensor, e0: Tensor) -> Tensor:
        return self.dec0(self.dec0_fuse(torch.cat((self._up(self.dec1(self.dec1_fuse(torch.cat((self._up(b2), e1), dim=1)))), e0), dim=1)))

class CylTriPlaneCoarseNet(nn.Module):
    """True Cylindrical Tri-Plane Coarse Protagonist (ZERO 3D U-Net!)."""
    def __init__(
        self, in_ch: int = 55, r_cyl: int = 64, z_cyl: int = 64, w_cyl: int = 128, r_ray: int = 64, h_ray: int = 64,
        w_ray: int = 128, base_ch: int = 32, tpv_layers: int = 3, tpv_heads: int = 4, m4_ch: int = 64,
        rho_min: float = 0.5, rho_max: float = 15.0, r0: float = 2.0, z0: float = 2.0,
        u_r_bounds: Tuple[float, float] = (0.04, 0.88), u_z_bounds: Tuple[float, float] = (0.10, 0.90), use_checkpoint: bool = False,
    ):
        super().__init__()
        for k, v in (("r_cyl", r_cyl), ("z_cyl", z_cyl), ("w_cyl", w_cyl), ("r_ray", r_ray), ("h_ray", h_ray), ("w_ray", w_ray)):
            _check_int(k, v, div=4)
        c0 = _check_int("base_ch", base_ch, div=8)
        c2 = c0 * 4
        _check_int("tpv_layers", tpv_layers)
        if c2 % _check_int("tpv_heads", tpv_heads) != 0:
            raise ValueError(f"tpv_heads ({tpv_heads}) must divide 4*base_ch ({c2})")
        self.in_ch, self.base_ch, self.use_checkpoint = int(in_ch), c0, bool(use_checkpoint)
        self.r_cyl, self.z_cyl, self.w_cyl, self.r_ray, self.h_ray, self.w_ray = r_cyl, z_cyl, w_cyl, r_ray, h_ray, w_ray
        self.stem3d = CylConv3d(in_ch, c0, k=3)
        self.proj_zt, self.proj_rt, self.proj_rz = nn.Conv2d(2 * c0, c0, 1), nn.Conv2d(2 * c0, c0, 1), nn.Conv2d(2 * c0, c0, 1)
        self.unet_zt, self.unet_rt, self.unet_rz = _PlaneUNet2D(c0, True), _PlaneUNet2D(c0, True), _PlaneUNet2D(c0, False)
        n_tok = (z_cyl // 4) * (w_cyl // 4) + (r_cyl // 4) * (w_cyl // 4) + (r_cyl // 4) * (z_cyl // 4)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tok, c2) * 0.02)
        enc_l = nn.TransformerEncoderLayer(d_model=c2, nhead=tpv_heads, dim_feedforward=c2 * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.cross_attn = nn.TransformerEncoder(enc_l, num_layers=tpv_layers, enable_nested_tensor=False)
        self.mono_prior_head, self.refine3d = nn.Conv2d(m4_ch, r_ray, 1), CylConv3d(2 * c0 + 1, c0, k=3)
        # Exact zero-phase continuous 2D ray-to-cylinder query grids (non-persistent)
        inv_min, inv_max = 1.0 / float(rho_max), 1.0 / float(rho_min)
        rho_ray = (1.0 / (inv_min + (inv_max - inv_min) * ((torch.arange(r_ray, dtype=torch.float32) + 0.5) / float(r_ray)))).view(r_ray, 1, 1)
        _, theta_c, phi_c = build_unit_rays_mid(h_ray, w_ray, device="cpu")
        r_xy, y_ray = rho_ray * torch.sin(phi_c).unsqueeze(0), -rho_ray * torch.cos(phi_c).unsqueeze(0)
        g_r = 2.0 * (r_xy / (r_xy + float(r0)) - u_r_bounds[0]) / (u_r_bounds[1] - u_r_bounds[0]) - 1.0
        g_z = 2.0 * (0.5 + 0.5 * y_ray / (y_ray.abs() + float(z0)) - u_z_bounds[0]) / (u_z_bounds[1] - u_z_bounds[0]) - 1.0
        g_th = 2.0 * ((theta_c / (2.0 * math.pi)).unsqueeze(0).expand(r_ray, h_ray, w_ray) * float(w_cyl) + 1.0) / float(w_cyl + 2) - 1.0
        self.register_buffer("grid_zt", torch.stack((g_th, g_z), dim=-1).reshape(r_ray * h_ray, w_ray, 2), persistent=False)
        self.register_buffer("grid_rt", torch.stack((g_th, g_r), dim=-1).reshape(r_ray * h_ray, w_ray, 2), persistent=False)
        self.register_buffer("grid_rz", torch.stack((g_z, g_r), dim=-1).reshape(r_ray * h_ray, w_ray, 2), persistent=False)

    def _run(self, fn, *args: Tensor) -> Tensor:
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False) if (self.use_checkpoint and self.training and torch.is_grad_enabled()) else fn(*args)

    def forward(self, vol_cyl: Tensor, m4_mean: Tensor) -> Tensor:
        x0 = self._run(self.stem3d, vol_cyl)
        b = x0.shape[0]
        e0_zt, e1_zt, e2_zt = self.unet_zt.encode(self.proj_zt(torch.cat((x0.mean(dim=2), x0.amax(dim=2)), dim=1)))
        e0_rt, e1_rt, e2_rt = self.unet_rt.encode(self.proj_rt(torch.cat((x0.mean(dim=3), x0.amax(dim=3)), dim=1)))
        e0_rz, e1_rz, e2_rz = self.unet_rz.encode(self.proj_rz(torch.cat((x0.mean(dim=4), x0.amax(dim=4)), dim=1)))
        c2, n_zt, n_rt = e2_zt.shape[1], e2_zt.shape[2] * e2_zt.shape[3], e2_rt.shape[2] * e2_rt.shape[3]
        tok = self.cross_attn(torch.cat((e2_zt.flatten(2).transpose(1, 2), e2_rt.flatten(2).transpose(1, 2), e2_rz.flatten(2).transpose(1, 2)), dim=1) + self.pos_embed)
        o_zt = self.unet_zt.decode(tok[:, :n_zt].transpose(1, 2).view(b, c2, e2_zt.shape[2], e2_zt.shape[3]), e1_zt, e0_zt)
        o_rt = self.unet_rt.decode(tok[:, n_zt : n_zt + n_rt].transpose(1, 2).view(b, c2, e2_rt.shape[2], e2_rt.shape[3]), e1_rt, e0_rt)
        o_rz = self.unet_rz.decode(tok[:, n_zt + n_rt :].transpose(1, 2).view(b, c2, e2_rz.shape[2], e2_rz.shape[3]), e1_rz, e0_rz)
        c, dt = o_zt.shape[1], o_zt.dtype
        with torch.cuda.amp.autocast(enabled=False):
            f_zt = F.grid_sample(torch.cat((o_zt[..., -1:], o_zt, o_zt[..., :1]), dim=-1).float(), self.grid_zt.float().unsqueeze(0).expand(b, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
            f_rt = F.grid_sample(torch.cat((o_rt[..., -1:], o_rt, o_rt[..., :1]), dim=-1).float(), self.grid_rt.float().unsqueeze(0).expand(b, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
            f_rz = F.grid_sample(o_rz.float(), self.grid_rz.float().unsqueeze(0).expand(b, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
            mono_p = F.softmax(self.mono_prior_head(m4_mean.float()), dim=1).unsqueeze(1)
        shp = (b, c, self.r_ray, self.h_ray, self.w_ray)
        f_zt, f_rt, f_rz = f_zt.view(*shp).to(dt), f_rt.view(*shp).to(dt), f_rz.view(*shp).to(dt)
        return self._run(self.refine3d, torch.cat((f_zt + f_rt + f_rz, f_zt * f_rt + f_rt * f_rz + f_zt * f_rz, mono_p.to(dt)), dim=1))

class FineThinShellNet(nn.Module):
    """Stage B: 3-layer 3D cylindrical thin-shell refinement network (R_fine x 128 x 256)."""

    def __init__(self, in_ch: int = 45, hidden_ch: int = 24, gn: int = 8, use_checkpoint: bool = False):
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.net = nn.Sequential(
            CylConv3d(in_ch, hidden_ch, k=3, stride=1, gn=gn, act=True),
            CylResBlock3d(hidden_ch, gn=gn),
            CylConv3d(hidden_ch, hidden_ch, k=3, stride=1, gn=gn, act=True),
        )
        self.prob_head = nn.Conv3d(hidden_ch, 1, 1)

    def forward(self, vol_f_in: Tensor) -> Tuple[Tensor, Tensor]:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            v_fine = torch.utils.checkpoint.checkpoint(self.net, vol_f_in, use_reentrant=False)
        else:
            v_fine = self.net(vol_f_in)
        logits_f = self.prob_head(v_fine).squeeze(1)
        return v_fine, logits_f


class CylTriPlaneNet(nn.Module):
    """V-Agnostic True Cylindrical Tri-Plane Gaussian Network (V >= 1) + UniK3D Prior & Pix-Lite."""
    def __init__(
        self, rho_min: float = 0.5, rho_max: float = 15.0, base_ch: int = 32, r_coarse: int = 64,
        r_fine: int = 12, tpv_layers: int = 3, tpv_heads: int = 4, use_unik3d_prior: bool = True,
        use_unik3d_self_cal: bool = False, self_cal_s_min: float = 0.50, self_cal_s_max: float = 1.35, self_cal_n_scales: int = 35,
        use_pix_lite: bool = True, vmf_beta_min: float = 10.0, vmf_beta_max: float = 250.0, vmf_beta_init: float = 80.0,
        bg_depth_cap: Optional[float] = None, use_grad_ckpt: bool = False, use_pix_ckpt: bool = False, r0: float = 2.0, z0: float = 2.0, conf_tau: float = 0.02,
        surf_hw: Tuple[int, int] = (256, 512), u_r_bounds: Tuple[float, float] = (0.04, 0.88), u_z_bounds: Tuple[float, float] = (0.10, 0.90),
        self_cal_log_space: bool = False, self_cal_d_max: float = 12.0, self_cal_w_cons_floor: float = 0.0,
        coarse_hw: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.rho_min, self.rho_max = _check_real("rho_min", rho_min), _check_real("rho_max", rho_max)
        if not (0.0 < self.rho_min < self.rho_max): raise ValueError(f"Require 0 < rho_min < rho_max, got ({self.rho_min}, {self.rho_max})")
        self.inv_rho_min, self.inv_rho_max, self.scale_max = 1.0 / self.rho_max, 1.0 / self.rho_min, 0.35
        c0 = _check_int("base_ch", base_ch, div=8)
        self.base_ch, self.r_coarse, self.r_fine = c0, _check_int("r_coarse", r_coarse, div=4), _check_int("r_fine", r_fine, min_val=2)
        self.tpv_layers, self.tpv_heads = _check_int("tpv_layers", tpv_layers), _check_int("tpv_heads", tpv_heads)
        self.use_unik3d_prior, self.use_unik3d_self_cal, self.use_pix_lite = bool(use_unik3d_prior), bool(use_unik3d_self_cal), bool(use_pix_lite)
        self.self_cal_s_min, self.self_cal_s_max, self.self_cal_n_scales = _check_real("self_cal_s_min", self_cal_s_min), _check_real("self_cal_s_max", self_cal_s_max), _check_int("self_cal_n_scales", self_cal_n_scales, min_val=2)
        self.self_cal_log_space, self.self_cal_d_max, self.self_cal_w_cons_floor = bool(self_cal_log_space), _check_real("self_cal_d_max", self_cal_d_max), _check_real("self_cal_w_cons_floor", self_cal_w_cons_floor)
        if not (0.0 < self.self_cal_s_min < self.self_cal_s_max) or self.self_cal_d_max <= 0.1 or not (0.0 <= self.self_cal_w_cons_floor <= 1.0): raise ValueError(f"Invalid self_cal bounds: ({self.self_cal_s_min}, {self.self_cal_s_max}, {self.self_cal_d_max}, {self.self_cal_w_cons_floor})")
        self._log_scale_bound = 0.95 if (self.self_cal_s_min < 0.50 or self.self_cal_s_max > 1.35) else 0.7
        self.use_grad_ckpt, self.use_pix_ckpt = bool(use_grad_ckpt), bool(use_pix_ckpt)
        self.r0, self.z0, self.conf_tau = _check_real("r0", r0), _check_real("z0", z0), _check_real("conf_tau", conf_tau)
        self.vmf_beta_min, self.vmf_beta_max, self.vmf_beta_init = _check_real("vmf_beta_min", vmf_beta_min), _check_real("vmf_beta_max", vmf_beta_max), _check_real("vmf_beta_init", vmf_beta_init)
        if not (0.0 < self.vmf_beta_min < self.vmf_beta_init < self.vmf_beta_max): raise ValueError(f"Require 0 < vmf_beta_min < vmf_beta_init < vmf_beta_max, got ({vmf_beta_min}, {vmf_beta_init}, {vmf_beta_max})")
        self.bg_depth_cap: Optional[float] = None if bg_depth_cap is None else _check_real("bg_depth_cap", bg_depth_cap)
        if self.bg_depth_cap is not None and self.bg_depth_cap <= 1.0: raise ValueError(f"bg_depth_cap must be > 1.0, got {bg_depth_cap!r}")
        if not isinstance(surf_hw, (tuple, list)) or len(surf_hw) != 2: raise ValueError(f"surf_hw: {surf_hw!r}")
        hs, ws = _check_int("surf_hw[0]", int(surf_hw[0]), div=128, min_val=128), _check_int("surf_hw[1]", int(surf_hw[1]), div=256, min_val=256)
        if (hs // 128) != (ws // 256): raise ValueError(f"surf_hw {(hs, ws)} must maintain 1:2 aspect ratio")
        for bn, bv in (("u_r_bounds", u_r_bounds), ("u_z_bounds", u_z_bounds)):
            if not isinstance(bv, (tuple, list)) or len(bv) != 2 or not (0.0 < _check_real(bn, bv[0]) < _check_real(bn, bv[1]) < 1.0): raise ValueError(f"{bn}: {bv!r}")
        if coarse_hw is None:
            hc, wc = 64, 128
        else:
            if not isinstance(coarse_hw, (tuple, list)) or len(coarse_hw) != 2:
                raise ValueError(f"coarse_hw: {coarse_hw!r}")
            hc = _check_int("coarse_hw[0]", coarse_hw[0], div=4, min_val=16)
            wc = _check_int("coarse_hw[1]", coarse_hw[1], div=4, min_val=16)
            if wc != 2 * hc or (hs // 2) % hc != 0 or (ws // 2) % wc != 0 or ((hs // 2) // hc) != ((ws // 2) // wc):
                raise ValueError(f"coarse_hw {(hc, wc)} incompatible with surf_hw {(hs, ws)}")
        self.cyl_shape, self.coarse_hw, self.fine_hw, self.surf_hw, self.coarse_to_fine_scale = (64, 64, 128), (hc, wc), (hs // 2, ws // 2), (hs, ws), ((hs // 2) // hc)
        self.u_r_bounds, self.u_z_bounds = (float(u_r_bounds[0]), float(u_r_bounds[1])), (float(u_z_bounds[0]), float(u_z_bounds[1]))
        # Stage A: Feature adapters + True Cylindrical Tri-Plane CoarseNet (ZERO 3D U-Net)
        self.f8_to_f16 = nn.Sequential(nn.AvgPool2d(2), CylConv2d(128, 64, k=3))
        self.adapt_f4 = nn.Sequential(CylConv2d(288, 64, k=3), CylConv2d(64, 64, k=1, gn=0, act=False))
        self.adapt_f4_app = nn.Conv2d(64, 16, 1)
        self.log_scale_uni: Optional[nn.Parameter] = nn.Parameter(torch.zeros(1, dtype=torch.float32)) if self.use_unik3d_prior else None
        self.coarse_net = CylTriPlaneCoarseNet(
            in_ch=(55 if self.use_unik3d_prior else 52), r_cyl=64, z_cyl=64, w_cyl=128, r_ray=self.r_coarse, h_ray=hc, w_ray=wc,
            base_ch=c0, tpv_layers=self.tpv_layers, tpv_heads=self.tpv_heads, m4_ch=64, rho_min=self.rho_min, rho_max=self.rho_max,
            r0=self.r0, z0=self.z0, u_r_bounds=self.u_r_bounds, u_z_bounds=self.u_z_bounds, use_checkpoint=self.use_grad_ckpt)
        self.coarse_prob_head = nn.Conv3d(c0, 1, 1)
        self.adapt_f2 = nn.Sequential(CylConv2d(64, 32, k=3), CylConv2d(32, 32, k=1, gn=0, act=False))
        self.f2_app_proj, self.coarse_to_fine_feat = nn.Conv2d(32, 16, 1), nn.Conv2d(c0, 16, 1)
        self.fine_net3d = FineThinShellNet(in_ch=45, hidden_ch=24, gn=8, use_checkpoint=self.use_grad_ckpt)
        self.t1_geom = nn.Sequential(CylConv2d(33, 32, k=3), CylConv2d(32, 32, k=3), nn.Conv2d(32, 9, 1))
        self.f1_vis_proj, self.t1_app_cnn = nn.Conv2d(32, 16, 1), nn.Sequential(CylConv2d(50, 48, k=3), CylConv2d(48, 48, k=3))
        self.t1_app_head, self.t1_sh_head, self.occ_vis_strength = nn.Conv2d(48, 6, 1), nn.Conv2d(48, 27, 1), nn.Parameter(torch.tensor(4.0))
        bg_d_ch = 2 * c0 + 3
        self.bg_depth_head, self.bg_gs_head = nn.Sequential(CylConv2d(bg_d_ch, 32, k=3), nn.Conv2d(32, 1, 1)), nn.Sequential(CylConv2d(bg_d_ch + 8, 40, k=3), nn.Conv2d(40, 12, 1))
        if self.use_pix_lite:
            self.pix_enc64, self.pix_dec128 = CylConv2d(105, 48, k=3), CylConv2d(121, 32, k=3)
            self.pix_dec256, self.pix_head = nn.Sequential(CylConv2d(105, 32, k=3), CylConv2d(32, 32, k=3)), nn.Conv2d(32, 14, 1)
            p0 = (self.vmf_beta_init - self.vmf_beta_min) / (self.vmf_beta_max - self.vmf_beta_min)
            self.vmf_raw: Optional[nn.Parameter] = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32))
        else:
            self.pix_enc64 = self.pix_dec128 = self.pix_dec256 = self.pix_head = self.vmf_raw = None
        self._init_heads()
        for name, (h, w) in (("c", self.coarse_hw), ("f", self.fine_hw), ("s", self.surf_hw)):
            dirs, theta, phi = build_unit_rays_mid(h, w, device="cpu")
            for k, t in ((f"dirs_{name}", dirs), (f"theta_{name}", theta), (f"phi_{name}", phi), (f"R_sph_{name}", build_sph_tangent_frames(h, w, device="cpu"))):
                self.register_buffer(k, t, persistent=False)
        self.register_buffer("inv_r_grid", self.inv_rho_min + (self.inv_rho_max - self.inv_rho_min) * ((torch.arange(self.r_coarse, dtype=torch.float32) + 0.5) / float(self.r_coarse)), persistent=False)
        self.register_buffer("sh_band_scales", torch.tensor([1.0] + [0.5] * 3 + [0.25] * 5, dtype=torch.float32).view(1, 1, 9, 1), persistent=False)
        rc, zc, wc = self.cyl_shape
        u_r = self.u_r_bounds[0] + (self.u_r_bounds[1] - self.u_r_bounds[0]) * ((torch.arange(rc, dtype=torch.float32) + 0.5) / float(rc))
        u_z = self.u_z_bounds[0] + (self.u_z_bounds[1] - self.u_z_bounds[0]) * ((torch.arange(zc, dtype=torch.float32) + 0.5) / float(zc))
        th, s_z = (2.0 * math.pi) * ((torch.arange(wc, dtype=torch.float32) + 0.5) / float(wc)), 2.0 * u_z - 1.0
        rr, yy, tt = torch.meshgrid(self.r0 * u_r / (1.0 - u_r), self.z0 * s_z / (1.0 - s_z.abs()), th, indexing="ij")
        self.register_buffer("pts_cyl", torch.stack((-rr * torch.sin(tt), yy, -rr * torch.cos(tt)), dim=-1).reshape(-1, 3), persistent=False)
        self.register_buffer("u_r_1d", u_r.view(1, 1, rc, 1, 1), persistent=False)
        self.register_buffer("u_z_1d", u_z.view(1, 1, 1, zc, 1), persistent=False)

    def _init_heads(self) -> None:
        for layer in (self.t1_sh_head, self.bg_depth_head[-1]): nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        for layer in (self.t1_geom[-1], self.t1_app_head, self.bg_gs_head[-1]): nn.init.normal_(layer.weight, std=0.01); nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.t1_geom[-1].bias[2:5] = -0.55; self.t1_app_head.bias[1], self.t1_app_head.bias[5] = -2.5, 2.2
            self.bg_gs_head[-1].bias[0], self.bg_gs_head[-1].bias[4:7], self.bg_gs_head[-1].bias[11] = -1.0, -0.3, -2.5
            if self.pix_head is not None:
                nn.init.normal_(self.pix_head.weight, std=0.005); nn.init.zeros_(self.pix_head.bias)
                self.pix_head.weight[:6].zero_(); self.pix_head.bias[6:9], self.pix_head.bias[13] = -0.8, -4.5

    def get_vmf_beta(self) -> Tensor:
        if self.vmf_raw is None: raise RuntimeError("get_vmf_beta called while use_pix_lite=False")
        return self.vmf_beta_min + (self.vmf_beta_max - self.vmf_beta_min) * torch.sigmoid(self.vmf_raw.float())
    def get_unik3d_scale(self) -> Tensor:
        if self.log_scale_uni is None: raise RuntimeError("get_unik3d_scale called while use_unik3d_prior=False")
        return torch.exp(self.log_scale_uni.float().clamp(-self._log_scale_bound, self._log_scale_bound))
    def _build_matching_volume_v(
        self, pts_mid: Tensor, t_mid2cam: Tensor, feat_match: Tensor, feat_app: Tensor, d0: int, d1: int, d2: int,
        g_corr: int = 8, g_l1: int = 8, add_max: bool = False, add_geom: bool = False,
        depth_m: Optional[Tensor] = None, conf_m: Optional[Tensor] = None, add_unik3d: bool = False, s_uni_override: Optional[Tensor] = None,
    ) -> Tensor:
        b, n, v, cm = pts_mid.shape[0], pts_mid.shape[1], feat_match.shape[1], feat_match.shape[2]
        sampled, d_cam, dir_mid = project_and_sample_erp(pts_mid, t_mid2cam, torch.cat((feat_match, feat_app), dim=2))
        fm, fa = sampled[:, :, :cm], sampled[:, :, cm:]
        g_v = F.normalize(fm.view(b, v, g_corr, cm // g_corr, n), dim=3, eps=1e-6)
        g_l1_v = g_v.reshape(b, v, g_l1, cm // g_l1, n)
        parts = [2.0 * (g_v.mean(dim=1) ** 2).sum(dim=2) - 1.0, (g_l1_v - g_l1_v.mean(dim=1, keepdim=True)).abs().mean(dim=(1, 3)), fa.mean(dim=1)] + ([fa.amax(dim=1)] if add_max else [])
        if add_geom:
            d_bar = d_cam.mean(dim=1, keepdim=True)
            parts.extend(((2.0 * (dir_mid.mean(dim=1) ** 2).sum(dim=-1) - 1.0).unsqueeze(1).to(sampled.dtype),
                          ((d_cam - d_bar).abs().mean(dim=1) / (d_bar.squeeze(1) + 1e-6)).unsqueeze(1).to(sampled.dtype)))
        if add_unik3d:
            with torch.cuda.amp.autocast(enabled=False):
                s_uni = self.get_unik3d_scale()
                s_eff = s_uni if s_uni_override is None else (s_uni_override.float().view(b, 1, 1) + 0.0 * s_uni)
                if depth_m is not None:
                    d_cap = max(50.0, self.rho_max)
                    val_2d, c_2d = map_unik3d_confidence(depth_m, conf_m, conf_tau=self.conf_tau)
                    u_s, _, _ = project_and_sample_erp(pts_mid, t_mid2cam, torch.cat((torch.where(val_2d, depth_m.float().clamp(min=0.1, max=d_cap), torch.zeros_like(depth_m, dtype=torch.float32)), val_2d.float(), c_2d), dim=2))
                    v_den = u_s[:, :, 1]
                    vf = ((v_den > 0.5) & torch.isfinite(u_s[:, :, 0]) & torch.isfinite(u_s[:, :, 2])).float()
                    d_uni, c_nv = (u_s[:, :, 0] / v_den.clamp(min=0.5)).clamp(min=0.1), (u_s[:, :, 2] / v_den.clamp(min=0.5)).clamp(0.0, 1.0) * vf
                    delta_v = torch.clamp(1.0 / d_cam.clamp(min=0.1) - 1.0 / (s_eff * d_uni), -1.0, 1.0) * vf
                    uni_3 = torch.stack(((c_nv * torch.exp(-0.5 * (delta_v / 0.20) ** 2)).mean(dim=1), delta_v.mean(dim=1), c_nv.mean(dim=1)), dim=1)
                else:
                    uni_3 = pts_mid.new_zeros((b, 3, n), dtype=torch.float32) + 0.0 * s_uni
            parts.append(uni_3.to(sampled.dtype))
        return torch.cat(parts, dim=1).view(b, -1, d0, d1, d2)
    def _run_t1_app(self, app_in: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.t1_app_cnn(app_in)
        return self.t1_app_head(h), self.t1_sh_head(h)
    def _run_pix_unet(self, f4: Tensor, f2: Tensor, f1: Tensor, c1: Tensor, cues: Tensor) -> Tensor:
        c128 = F.avg_pool2d(cues, kernel_size=2, stride=2)
        h64 = self.pix_enc64(torch.cat((f4, F.avg_pool2d(c128, kernel_size=2, stride=2)), dim=1))
        return self.pix_dec256(torch.cat((circular_upsample_2d(self.pix_dec128(torch.cat((circular_upsample_2d(h64, 2), f2, c128), dim=1)), 2), f1, c1, cues), dim=1))

    def forward(self, bb_feats: Dict[str, object], imgs: Tensor, c2ws: Tensor, depth_m: Optional[Tensor] = None, conf_m: Optional[Tensor] = None) -> Dict[str, Tensor]:
        b, v, _, hs_in, ws_in = imgs.shape
        if v < 1 or (hs_in, ws_in) != self.surf_hw: raise ValueError(f"Expected imgs [B, V>=1, 3, {self.surf_hw[0]}, {self.surf_hw[1]}], got {tuple(imgs.shape)}")
        if conf_m is not None and depth_m is not None and tuple(conf_m.shape[-2:]) != tuple(depth_m.shape[-2:]): conf_m = None
        f8, f4, f2, f1 = bb_feats["trans_features"]  # type: ignore[misc]
        c1 = bb_feats["cnn_features"][3]             # type: ignore[index]
        f8_f, f4_f, hc_t = f8.flatten(0, 1), f4.flatten(0, 1), self.coarse_hw[0]
        if tuple(f4_f.shape[-2:]) == self.coarse_hw:
            m4_f = self.adapt_f4(torch.cat((circular_upsample_2d(circular_upsample_2d(self.f8_to_f16(f8_f), 2), 2), circular_upsample_2d(f8_f, 2), f4_f), dim=1))
        else:
            f16_c, _rsz = self.f8_to_f16(f8_f), lambda t: circular_upsample_2d(t, hc_t // int(t.shape[-2])) if int(t.shape[-2]) < hc_t else (t if int(t.shape[-2]) == hc_t else F.avg_pool2d(t, int(t.shape[-2]) // hc_t))
            m4_f = self.adapt_f4(torch.cat((_rsz(f16_c), _rsz(f8_f), _rsz(f4_f)), dim=1))
        m4, m4_app = m4_f.unflatten(0, (b, v)), self.adapt_f4_app(m4_f).unflatten(0, (b, v))
        c_mid, r_mid, t_mid2w, t_mid2cam = _compute_mid_frame_v(c2ws)
        s_ov, s_cal_out, w_cons_out, has_cal_out = None, None, None, None
        if self.use_unik3d_prior and self.use_unik3d_self_cal and depth_m is not None and v >= 2:
            s_raw, w_cons_out, has_cal_out = calibrate_unik3d_scale_v2(imgs, c2ws, depth_m, conf_m, s_min=self.self_cal_s_min, s_max=self.self_cal_s_max, n_scales=self.self_cal_n_scales, conf_tau=self.conf_tau, log_space=self.self_cal_log_space, d_max=self.self_cal_d_max, w_cons_floor=self.self_cal_w_cons_floor, compute_w_cons=self.training)
            s_ov = torch.where(has_cal_out.view(b, 1), s_raw, self.get_unik3d_scale().view(1, 1).expand(b, 1))
            s_cal_out = s_ov.detach()
        elif self.use_unik3d_prior:
            s_cal_out, has_cal_out = self.get_unik3d_scale().detach().view(1, 1).expand(b, 1), imgs.new_zeros((b,), dtype=torch.bool)
        rc_c, zc_c, wc_c = self.cyl_shape
        vol_m = self._build_matching_volume_v(self.pts_cyl.unsqueeze(0).expand(b, -1, -1), t_mid2cam, m4, m4_app, rc_c, zc_c, wc_c, 8, 8, add_max=True, add_geom=True, depth_m=(depth_m if self.use_unik3d_prior else None), conf_m=(conf_m if self.use_unik3d_prior else None), add_unik3d=self.use_unik3d_prior, s_uni_override=s_ov)
        v_coarse = self.coarse_net(torch.cat((vol_m, self.u_r_1d.expand(b, 1, rc_c, zc_c, wc_c).to(vol_m.dtype), self.u_z_1d.expand(b, 1, rc_c, zc_c, wc_c).to(vol_m.dtype)), dim=1), m4.mean(dim=1))
        rc, (hc, wc) = self.r_coarse, self.coarse_hw
        logits_c, step_c = self.coarse_prob_head(v_coarse).squeeze(1), (self.inv_rho_max - self.inv_rho_min) / float(rc)
        with torch.cuda.amp.autocast(enabled=False):
            p_c, inv_r_bc = F.softmax(logits_c.float(), dim=1), self.inv_r_grid.float().view(1, rc, 1, 1)
            inv_rho_c = (p_c * inv_r_bc).sum(dim=1, keepdim=True)
            std_c = torch.sqrt(((p_c * (inv_r_bc - inv_rho_c) ** 2).sum(dim=1, keepdim=True)).clamp(min=1e-6))
            inv_c_det = inv_rho_c.detach()
            p_behind = p_c.detach() * torch.sigmoid(((inv_c_det - 2.0 * step_c) - inv_r_bc) / (0.5 * step_c))
            p_bg_mass = p_behind.sum(dim=1, keepdim=True)
            inv_rho_bg_vol = torch.minimum(((p_behind * inv_r_bc).sum(dim=1, keepdim=True) + 1e-4 * 0.5 * (self.inv_rho_min + inv_c_det)) / (p_bg_mass + 1e-4), inv_c_det).clamp(min=self.inv_rho_min)
            p_bg_norm = p_behind / (p_bg_mass + 1e-4)
        f_surf_c, f_bg_vol = (p_c.to(v_coarse.dtype).unsqueeze(1) * v_coarse).sum(dim=2), (p_bg_norm.to(v_coarse.dtype).unsqueeze(1) * v_coarse).sum(dim=2)
        # Stage B: V-agnostic fine thin-shell 3D volume (R_fine x fine_hw)
        rf, (hf, wf), s_cf = self.r_fine, self.fine_hw, self.coarse_to_fine_scale
        half_band = (2.0 * step_c + circular_upsample_2d(std_c, s_cf)).clamp(min=1.5 * step_c, max=5.0 * step_c)
        rel_off = torch.linspace(-1.0, 1.0, rf, device=imgs.device, dtype=torch.float32).view(1, rf, 1, 1)
        inv_rho_cand = (circular_upsample_2d(inv_rho_c, s_cf) + rel_off * half_band).clamp(self.inv_rho_min, self.inv_rho_max)
        pts_f = (self.dirs_f.view(1, 1, hf, wf, 3) * (1.0 / inv_rho_cand).unsqueeze(-1)).reshape(b, -1, 3)
        m2_f = self.adapt_f2(f2.flatten(0, 1))
        vol_f = self._build_matching_volume_v(pts_f, t_mid2cam, m2_f.unflatten(0, (b, v)), self.f2_app_proj(m2_f).unflatten(0, (b, v)), rf, hf, wf, 8, 4)
        fc_proj = self.coarse_to_fine_feat(circular_upsample_2d(f_surf_c, s_cf)).unsqueeze(2).expand(-1, -1, rf, -1, -1)
        v_fine, logits_f = self.fine_net3d(torch.cat((vol_f, fc_proj, rel_off.view(1, 1, rf, 1, 1).expand(b, 1, rf, hf, wf).to(vol_f.dtype)), dim=1))
        with torch.cuda.amp.autocast(enabled=False):
            p_f = F.softmax(logits_f.float(), dim=1)
            inv_rho_f = (p_f * inv_rho_cand.float()).sum(dim=1, keepdim=True)
        f_surf_f = (p_f.to(v_fine.dtype).unsqueeze(1) * v_fine).sum(dim=2)
        # Stage C: V-agnostic FP32 2-Tier Pure Volume Decoder (T1 + T3)
        hs, ws = self.surf_hw
        ckpt_c = self.use_grad_ckpt and self.training and torch.is_grad_enabled()
        to_world = lambda p: torch.einsum("bij,bnj->bni", r_mid, p) + c_mid.unsqueeze(1)
        run_c = lambda fn, x: torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False) if ckpt_c else fn(x)
        with torch.cuda.amp.autocast(enabled=False):
            inv_rho_f_f, inv_rho_c_f, f_surf_c_f, f_bg_vol_f = inv_rho_f.float(), inv_rho_c.float(), f_surf_c.float(), f_bg_vol.float()
            imgs_f, f1_f, c1_f = imgs.float(), f1.float(), c1.float()
            inv_rho_s, f_surf_s = circular_upsample_2d(inv_rho_f_f, 2), circular_upsample_2d(f_surf_f.float(), 2)
            pts_s_init = (self.dirs_s.unsqueeze(0) * (1.0 / inv_rho_s.clamp(self.inv_rho_min, self.inv_rho_max)).permute(0, 2, 3, 1)).reshape(b, -1, 3)
            zbuf_v, zb_raw = build_cyl_zbuf(pts_s_init, t_mid2cam, Hz=hs // 2, Wz=ws // 2, fill_iters=2, return_raw=True)
            occ_s, d_cam_s = query_occ_from_zbuf(pts_s_init, t_mid2cam, zbuf_v)
            occ_v, d_v = occ_s.view(b, v, 1, hs, ws), d_cam_s.view(b, v, 1, hs, ws)
            samp_s, _, _ = project_and_sample_erp(pts_s_init, t_mid2cam, torch.cat((imgs_f, f1_f, c1_f), dim=2))
            rgb_v, f1_v, c1_v = samp_s[:, :, :3].view(b, v, 3, hs, ws), samp_s[:, :, 3:35].view(b, v, 32, hs, ws), samp_s[:, :, 35:67].view(b, v, 32, hs, ws)
            c1_best = c1_v.gather(dim=1, index=occ_v.argmin(dim=1, keepdim=True).expand(-1, 1, 32, -1, -1)).squeeze(1)
            gl = run_c(self.t1_geom, torch.cat((c1_best, inv_rho_s.detach()), dim=1))
            v_prior = F.softmax(-6.0 * occ_v, dim=1)
            rgb_vis, d_bar_s = (v_prior * rgb_v).sum(dim=1), d_v.mean(dim=1, keepdim=True)
            rel_d = (d_v - d_bar_s).abs().mean(dim=1) / (d_bar_s.squeeze(1) + 1e-6)
            ap, sh_raw = run_c(self._run_t1_app, torch.cat((f_surf_s, inv_rho_s, rgb_vis, (rgb_v - rgb_vis.unsqueeze(1)).abs().mean(dim=1), self.f1_vis_proj((v_prior * f1_v).sum(dim=1)), occ_v.amin(dim=1), occ_v.mean(dim=1), rel_d), dim=1))
            rho_fin = 1.0 / (inv_rho_s + 0.05 * torch.tanh(ap[:, 0:1])).clamp(self.inv_rho_min, self.inv_rho_max)
            theta_f, phi_f = self.theta_s.view(1, 1, hs, ws) + 0.5 * (2.0 * math.pi / ws) * torch.tanh(gl[:, 0:1]), (self.phi_s.view(1, 1, hs, ws) + 0.5 * (math.pi / hs) * torch.tanh(gl[:, 1:2])).clamp(1e-3, math.pi - 1e-3)
            pts_mid_fin = _sph_to_pts(rho_fin, theta_f, phi_f).reshape(b, -1, 3)
            rgb_re, _, _ = project_and_sample_erp(pts_mid_fin, t_mid2cam, imgs_f)
            alpha_occ = self.occ_vis_strength.float().clamp(0.0, 12.0)
            sh_delta = sh_raw.permute(0, 2, 3, 1).reshape(b, -1, 9, 3) * self.sh_band_scales
            sh_t1 = sh_delta.clone()
            sh_t1[:, :, 0, :] = (_blend_vis_rgb_v(ap[:, 1:2], ap[:, 2:5], occ_v, alpha_occ, rgb_re) - 0.5) / SH_C0 + 0.5 * sh_delta[:, :, 0, :]
            scales_t1, rot_t1 = _decode_scales_rot(rho_fin, torch.sin(phi_f), hs, ws, torch.cat((0.25 + 1.10 * torch.sigmoid(gl[:, 2:4]), 0.20 + 0.60 * torch.sigmoid(gl[:, 4:5])), dim=1), gl[:, 5:9], self.scale_max, (b, hs * ws))
            op_t1, means_t1, cov_t1 = torch.sigmoid(ap[:, 5:6]).permute(0, 2, 3, 1).reshape(b, -1, 1), to_world(pts_mid_fin), build_covariance_world_wxyz(scales_t1, rot_t1, r_mid, R_tangent=self.R_sph_s)
            # Tier 3: 64x128 DC-only 2nd-peak BG
            bg_d_in = torch.cat((f_surf_c_f, f_bg_vol_f, inv_rho_c_f, inv_rho_bg_vol.float(), p_bg_mass.float()), dim=1)
            inv_bg_floor = torch.maximum(inv_rho_c_f / float(self.bg_depth_cap), inv_rho_c_f.new_full((), self.inv_rho_min)) if self.bg_depth_cap is not None else inv_rho_c_f.new_full((), self.inv_rho_min)
            prior_ratio = ((inv_rho_bg_vol.float() - inv_bg_floor) / (inv_rho_c_f - inv_bg_floor).clamp(min=1e-4)).clamp(0.02, 0.98)
            inv_rho_bg = inv_bg_floor + torch.sigmoid(torch.logit(prior_ratio) + self.bg_depth_head(bg_d_in)) * (inv_rho_c_f - inv_bg_floor).clamp(min=0.0)
            rho_bg = 1.0 / inv_rho_bg
            pts_bg_mid = (self.dirs_c.unsqueeze(0) * rho_bg.permute(0, 2, 3, 1)).reshape(b, -1, 3)
            occ_bg, _ = query_occ_from_zbuf(pts_bg_mid, t_mid2cam, zbuf_v)
            rgb_bg_p, _, _ = project_and_sample_erp(pts_bg_mid, t_mid2cam, imgs_f)
            occ_bg_v, rgb_bg_v = occ_bg.view(b, v, 1, hc, wc), rgb_bg_p.view(b, v, 3, hc, wc)
            rgb_bg_vis = (F.softmax(-6.0 * occ_bg_v, dim=1) * rgb_bg_v).sum(dim=1)
            bh = self.bg_gs_head(torch.cat((f_surf_c_f, f_bg_vol_f, inv_rho_c_f, inv_rho_bg, p_bg_mass.float(), rgb_bg_vis, (rgb_bg_v - rgb_bg_vis.unsqueeze(1)).abs().mean(dim=1), occ_bg_v.amin(dim=1), occ_bg_v.mean(dim=1)), dim=1))
            rgb_t3 = _blend_vis_rgb_v(bh[:, 0:1], bh[:, 1:4], occ_bg_v, alpha_occ, rgb_bg_p).clamp(0.0, 1.0)
            sc_bg, rot_bg = _decode_scales_rot(rho_bg, torch.sin(self.phi_c.view(1, 1, hc, wc)), hc, wc, 0.3 + 1.5 * torch.sigmoid(bh[:, 4:7]), bh[:, 7:11], self.scale_max * 1.5, (b, hc * wc))
            op_bg, means_t3, cov_t3 = torch.sigmoid(bh[:, 11:12]).permute(0, 2, 3, 1).reshape(b, -1, 1), to_world(pts_bg_mid), build_covariance_world_wxyz(sc_bg, rot_bg, r_mid, R_tangent=self.R_sph_c)
        out = {"means": torch.cat((means_t1, means_t3), dim=1), "cov6": torch.cat((cov_t1, cov_t3), dim=1), "opacities": torch.cat((op_t1, op_bg), dim=1),
               "sh_t1": sh_t1, "rgb_t3": rgb_t3, "n_t1": hs * ws, "inv_rho_c": inv_rho_c_f, "inv_rho_f": inv_rho_f_f, "inv_rho_bg": inv_rho_bg, "c2w_mid": t_mid2w, "zb_raw": zb_raw}
        if s_cal_out is not None: out["s_cal"], out["has_cal"] = s_cal_out, has_cal_out
        if w_cons_out is not None: out["w_cons"] = w_cons_out.detach()
        return out

    def eval_vol_colors(self, vol_out: Dict[str, Tensor], target_cam_pos: Tensor) -> Tensor:
        if target_cam_pos.ndim not in (2, 3) or target_cam_pos.shape[-1] != 3: raise ValueError(f"Expected target_cam_pos [B, 3] or [B, V, 3], got {tuple(target_cam_pos.shape)}")
        squeeze = target_cam_pos.ndim == 2
        cam_f, n_t1, r_mid = (target_cam_pos.float().unsqueeze(1) if squeeze else target_cam_pos.float()), int(vol_out["n_t1"]), vol_out["c2w_mid"][:, :3, :3].float()
        means_t1, sh_t1, rgb_t3 = vol_out["means"][:, :n_t1].float(), vol_out["sh_t1"].float(), vol_out["rgb_t3"].float().clamp(0.0, 1.0)
        with torch.cuda.amp.autocast(enabled=False):
            cols = [torch.cat((eval_sh_deg2(sh_t1, torch.matmul(means_t1 - cam_f[:, vi : vi + 1, :], r_mid), add_offset=True, normalize_dirs=True, clamp_min=0.0, clamp_max=1.0), rgb_t3), dim=1) for vi in range(cam_f.shape[1])]
        return cols[0] if squeeze else torch.stack(cols, dim=1)

    def forward_pix_lite(self, bb_det: Dict[str, object], imgs: Tensor, c2w_ctx: Tensor, zb_raw_det: Tensor,
                         i_vol: Tensor, d_vol: Tensor, a_vol: Tensor) -> Dict[str, Tensor]:
        """Stage D: V-agnostic 9-cue hole-safe front-anchored Pix-Lite (V >= 1, DC-only)."""
        if not self.use_pix_lite or self.pix_head is None: raise RuntimeError("forward_pix_lite called while use_pix_lite=False")
        b, v, _, hs, ws = imgs.shape
        if v < 1 or hs % 4 != 0 or ws % 4 != 0: raise ValueError(f"Expected imgs [B, V>=1, 3, H, W] with H,W%4==0, got {tuple(imgs.shape)}")
        if tuple(zb_raw_det.shape) != (b, v, 1, hs // 2, ws // 2) or tuple(i_vol.shape) != (b, v, 3, hs, ws) or tuple(d_vol.shape) != (b, v, 1, hs, ws) or tuple(a_vol.shape) != (b, v, 1, hs, ws): raise ValueError(f"Mismatched anchor shapes: zb={tuple(zb_raw_det.shape)}, i={tuple(i_vol.shape)}, d={tuple(d_vol.shape)}, a={tuple(a_vol.shape)}")
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            imgs_f, i_vol_f, d_vol_f, a_vol_f, zb_r = imgs.float(), i_vol.detach().float().clamp(0.0, 1.0), d_vol.detach().float(), a_vol.detach().float().clamp(0.0, 1.0), zb_raw_det.detach().float()
            pack_f = circular_upsample_2d(torch.cat((torch.where(zb_r < 5e3, zb_r.clamp(self.rho_min, self.rho_max), torch.zeros_like(zb_r)), (zb_r < 5e3).float()), dim=2).flatten(0, 1), 2).unflatten(0, (b, v))
            zb_den, valid_zb = pack_f[:, :, 1:2], pack_f[:, :, 1:2] > 0.25
            d_vol_safe = torch.where(a_vol_f > 0.5, (d_vol_f / a_vol_f.clamp(min=0.1)).clamp(self.rho_min, self.rho_max), torch.full_like(d_vol_f, 2.0))
            inv_d_anc = (1.015 / torch.where(valid_zb, torch.minimum((pack_f[:, :, 0:1] / zb_den.clamp(min=0.25)).clamp(self.rho_min, self.rho_max), d_vol_safe), d_vol_safe)).clamp(self.inv_rho_min, self.inv_rho_max)
            e_ctx = imgs_f - i_vol_f
            cues = torch.cat((imgs_f, e_ctx, a_vol_f, inv_d_anc, valid_zb.float()), dim=2)
        _, f4, f2, f1 = bb_det["trans_features"]  # type: ignore[misc]
        c1 = bb_det["cnn_features"][3]            # type: ignore[index]
        args = tuple(t.flatten(0, 1) for t in (f4, f2, f1, c1, cues.to(dtype=f1.dtype)))
        h256 = torch.utils.checkpoint.checkpoint(self._run_pix_unet, *args, use_reentrant=False) if (self.use_pix_ckpt and self.training and torch.is_grad_enabled()) else self._run_pix_unet(*args)
        with torch.cuda.amp.autocast(enabled=False):
            raw = self.pix_head(h256.float())
            inv_d_pix = (inv_d_anc.flatten(0, 1) + 0.35 * torch.tanh(raw[:, 0:1])).clamp(self.inv_rho_min, self.inv_rho_max)
            d_pix = 1.0 / inv_d_pix
            theta_px, phi_px, r_sph_px = (self.theta_s, self.phi_s, self.R_sph_s) if (hs, ws) == self.surf_hw else (*build_unit_rays_mid(hs, ws, device=raw.device)[1:], build_sph_tangent_frames(hs, ws, device=raw.device))
            theta_p, phi_p, c2w_f = theta_px.view(1, 1, hs, ws) + 0.5 * (2.0 * math.pi / ws) * torch.tanh(raw[:, 1:2]), (phi_px.view(1, 1, hs, ws) + 0.5 * (math.pi / hs) * torch.tanh(raw[:, 2:3])).clamp(1e-3, math.pi - 1e-3), c2w_ctx.float()
            means = (torch.einsum("bvij,bvnj->bvni", c2w_f[..., :3, :3], _sph_to_pts(d_pix, theta_p, phi_p).reshape(b, v, hs * ws, 3)) + c2w_f[..., :3, 3].unsqueeze(2)).reshape(b, v * hs * ws, 3)
            colors = (imgs.float().flatten(0, 1) + 0.25 * torch.tanh(raw[:, 3:6])).clamp(0.0, 1.0).view(b, v, 3, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, 3)
            sc, rot = _decode_scales_rot(d_pix, torch.sin(phi_p), hs, ws, 0.15 + 0.95 * torch.sigmoid(raw[:, 6:9]), raw[:, 9:13], self.scale_max, (b, v, hs * ws))
            cov6 = build_covariance_world_wxyz(sc, rot, c2w_f[..., :3, :3], R_tangent=r_sph_px).reshape(b, v * hs * ws, 6)
            op, src_pos = torch.sigmoid(raw[:, 13:14]).permute(0, 2, 3, 1).reshape(b, v * hs * ws, 1), c2w_f[:, :, :3, 3].unsqueeze(2).expand(b, v, hs * ws, 3).reshape(b, v * hs * ws, 3)
        return {"means": means, "cov6": cov6, "opacities": op, "colors": colors, "inv_d_pix": inv_d_pix.view(b, v, 1, hs, ws), "inv_d_anc": inv_d_anc, "e_ctx": e_ctx, "valid_zb": valid_zb, "src_cam_pos": src_pos}

    def compute_vmf_opacities(self, pix_out: Dict[str, Tensor], target_cam_pos: Tensor) -> Tensor:
        if target_cam_pos.ndim != 3 or target_cam_pos.shape[-1] != 3: raise ValueError(f"Expected target_cam_pos [B, V_out, 3], got {tuple(target_cam_pos.shape)}")
        with torch.cuda.amp.autocast(enabled=False):
            beta, means, src_pos, op, tgt_pos = self.get_vmf_beta(), pix_out["means"].float(), pix_out["src_cam_pos"].float(), pix_out["opacities"].float(), target_cam_pos.float()
            v_ctx = _safe_normalize(means - src_pos, eps=1e-6)
            return torch.stack([op * torch.exp(-beta * (1.0 - (_safe_normalize(means - tgt_pos[:, vi : vi + 1, :], eps=1e-6) * v_ctx).sum(dim=-1, keepdim=True)).clamp(min=0.0)) for vi in range(tgt_pos.shape[1])], dim=1)
