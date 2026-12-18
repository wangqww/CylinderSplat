"""Cyl-TriPlane panoramic Gaussian splatting wrapper (OmniGaussianCylTriPlane).

- True Cylindrical Tri-Plane coarse protagonist (ZERO 3D U-Net), natively V >= 1 (V=1, 2, 3...).
- Reuses ONLY BackboneResnet(erp_convert=True) (strict 196-key load from pansplat_ckpt).
- Toggleable UniK3D 3-ch soft prior (context depth_m/conf_m at train+test; ZERO GT depth leakage at test!).
- Toggleable depth_supervision in {'gt', 'unik3d', 'unik3d_v2', 'none'} (default CylinderSplat+ release uses 'unik3d_v2' with zero GT depth).
- Metric-aligned photo loss (w_lpips=0.045, w_ssim=0.04) and frozen LPIPS locked in .eval().
"""

from collections import OrderedDict
from collections.abc import Mapping
import math, os
from typing import Dict, List, Optional, Tuple
import imageio, numpy as np, torch, torch.nn.functional as F
from mmengine.model import BaseModule
from mmengine.registry import MODELS
from .depth_supervision import compute_depth_metrics_no_grad
from .gaussian import GaussianRenderer
from .losses import LPIPS
from .utils.benchmarker import Benchmarker
from .vol_hero import (CylTriPlaneNet, SH_C0, apply_unik3d_sup_c_floor, calibrate_unik3d_scale_v1_train,
                       compute_deadzone_depth_pcc_loss, compute_deadzone_metric_unik3d_loss,
                       compute_scale_invariant_unik3d_loss, compute_vol_depth_loss, compute_vol_unik3d_depth_loss,
                       compute_vol_unik3d_v2_depth_loss, map_unik3d_confidence)
from .vol_hero.losses_vol import (compute_deadzone_pix_depth_loss, compute_metric_aligned_photo_loss,
                                  compute_rendered_log_depth_loss)

DEFAULT_BACKBONE_CFG = dict(
    type="BackboneResnet", feature_channels=[128, 96, 64, 32],
    num_transformer_layers=6, ffn_dim_expansion=4, no_cross_attn=False, num_head=1, erp_convert=True,
)
VALID_DEPTH_SUPERVISION = ("gt", "unik3d", "unik3d_v2", "none")


def _to_dict(cfg) -> Dict:
    return {} if cfg is None else (dict(cfg) if isinstance(cfg, dict) else dict(vars(cfg)))


def _check_float(name: str, val, *, positive: bool = False) -> float:
    ok = (not isinstance(val, bool) and isinstance(val, (int, float, np.floating, np.integer))
          and math.isfinite(float(val)) and (float(val) > 0.0 if positive else float(val) >= 0.0))
    if not ok:
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}, got {val!r}")
    return float(val)


def _check_nonneg_int(name: str, val) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
        raise ValueError(f"{name} must be an int >= 0, got {val!r}")
    return int(val)


def _pack_gaussians_14(means: torch.Tensor, rgb: torch.Tensor, opacities: torch.Tensor, cov6: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        xyz, col = means.detach().float(), rgb.detach().float().clamp(0.0, 1.0)
        op = opacities.detach().float().clamp(1e-6, 1.0 - 1e-6)
        op = op.unsqueeze(-1) if op.ndim == 2 else op
        rot = xyz.new_zeros((*xyz.shape[:-1], 4))
        rot[..., 0] = 1.0
        scale = torch.sqrt(torch.stack((cov6[..., 0], cov6[..., 3], cov6[..., 5]), dim=-1).detach().float().clamp(min=1e-12))
        return torch.cat((xyz, col, op, rot, scale), dim=-1)


@MODELS.register_module()
class OmniGaussianCylTriPlane(BaseModule):
    """V-Agnostic True Cylindrical Tri-Plane panoramic Gaussian model (CylinderSplat+)."""

    pixel_branch_low_lr = False

    def __init__(
        self,
        backbone=None, pansplat_ckpt: Optional[str] = None,
        rho_min: float = 0.5, rho_max: float = 15.0, base_ch: int = 32,
        r_coarse: int = 64, r_fine: int = 12, tpv_layers: int = 3, tpv_heads: int = 4,
        use_unik3d_prior: bool = True, use_unik3d_conf: bool = True, depth_supervision: str = "gt",
        use_unik3d_self_cal: bool = False, unik3d_deadzone: float = 0.12, unik3d_clamp_near: bool = False,
        unik3d_decay_frac: float = 0.35, unik3d_decay_floor: float = 0.15, unik3d_sup_c_floor: float = 0.0,
        w_rd_pcc: float = 0.0, rd_pcc_deadzone: float = 0.08,
        self_cal_s_min: float = 0.50, self_cal_s_max: float = 1.35, self_cal_n_scales: int = 35,
        self_cal_log_space: bool = False, self_cal_d_max: float = 12.0, self_cal_w_cons_floor: float = 0.0,
        surf_hw: Tuple[int, int] = (256, 512), coarse_hw: Optional[Tuple[int, int]] = None, r0: float = 2.0, z0: float = 2.0,
        u_r_bounds: Tuple[float, float] = (0.04, 0.88), u_z_bounds: Tuple[float, float] = (0.10, 0.90),
        use_pix_lite: bool = True, vmf_beta_min: float = 10.0, vmf_beta_max: float = 250.0,
        vmf_beta_init: float = 80.0, bg_depth_cap: Optional[float] = None,
        use_grad_ckpt: bool = False, use_pix_ckpt: bool = False,
        backbone_lr_mult: float = 0.15, scalar_lr_mult: float = 1.0, weight_decay: float = 0.01,
        w_lpips: float = 0.045, w_ssim: float = 0.04, w_unik3d_pcc: float = 0.5, conf_tau: float = 0.02,
        w_pix_sparse: float = 1.0e-3, w_s_uni_reg: float = 0.05,
        use_lpips_checkpoint: bool = True, lpips_chunk_size: int = 0,
        camera_args=None, render_cfg=None, dataset_params=None, point_cloud_range=None,
        pixel_branch_low_lr: bool = False, **kwargs,
    ):
        super().__init__()
        if depth_supervision not in VALID_DEPTH_SUPERVISION: raise ValueError(f"depth_supervision must be one of {VALID_DEPTH_SUPERVISION}, got {depth_supervision!r}")
        self.pansplat_ckpt = pansplat_ckpt
        self.rho_min, self.rho_max = _check_float("rho_min", rho_min, positive=True), _check_float("rho_max", rho_max, positive=True)
        if self.rho_max <= self.rho_min: raise ValueError(f"rho_max ({self.rho_max}) must be > rho_min ({self.rho_min})")
        self.use_unik3d_prior, self.use_unik3d_conf, self.depth_supervision, self.use_pix_lite = bool(use_unik3d_prior), bool(use_unik3d_conf), str(depth_supervision), bool(use_pix_lite)
        self.use_unik3d_self_cal, self.self_cal_log_space, self.unik3d_clamp_near = bool(use_unik3d_self_cal), bool(self_cal_log_space), bool(unik3d_clamp_near)
        self.self_cal_s_min, self.self_cal_s_max = _check_float("self_cal_s_min", self_cal_s_min, positive=True), _check_float("self_cal_s_max", self_cal_s_max, positive=True)
        self.self_cal_n_scales, self.self_cal_d_max, self.self_cal_w_cons_floor = _check_nonneg_int("self_cal_n_scales", self_cal_n_scales), _check_float("self_cal_d_max", self_cal_d_max, positive=True), _check_float("self_cal_w_cons_floor", self_cal_w_cons_floor)
        if self.self_cal_w_cons_floor > 1.0: raise ValueError(f"self_cal_w_cons_floor must be in [0.0, 1.0], got {self_cal_w_cons_floor!r}")
        self.unik3d_deadzone, self.unik3d_decay_frac, self.unik3d_decay_floor = _check_float("unik3d_deadzone", unik3d_deadzone), _check_float("unik3d_decay_frac", unik3d_decay_frac, positive=True), _check_float("unik3d_decay_floor", unik3d_decay_floor)
        self.unik3d_sup_c_floor, self.w_rd_pcc, self.rd_pcc_deadzone = _check_float("unik3d_sup_c_floor", unik3d_sup_c_floor), _check_float("w_rd_pcc", w_rd_pcc), _check_float("rd_pcc_deadzone", rd_pcc_deadzone)
        if self.unik3d_decay_frac > 1.0 or self.unik3d_decay_floor > 1.0 or self.unik3d_sup_c_floor > 1.0 or self.rd_pcc_deadzone > 2.0:
            raise ValueError(f"Invalid unik3d bounds: decay=({self.unik3d_decay_frac}, {self.unik3d_decay_floor}), sup_c_floor={self.unik3d_sup_c_floor}, rd_pcc_deadzone={self.rd_pcc_deadzone}")
        self.backbone_lr_mult, self.scalar_lr_mult, self.weight_decay = _check_float("backbone_lr_mult", backbone_lr_mult, positive=True), _check_float("scalar_lr_mult", scalar_lr_mult, positive=True), _check_float("weight_decay", weight_decay)
        self.w_lpips, self.w_ssim = _check_float("w_lpips", w_lpips), _check_float("w_ssim", w_ssim)
        self.w_unik3d_pcc, self.conf_tau = _check_float("w_unik3d_pcc", w_unik3d_pcc), _check_float("conf_tau", conf_tau, positive=True)
        self.w_pix_sparse, self.w_s_uni_reg = _check_float("w_pix_sparse", w_pix_sparse), _check_float("w_s_uni_reg", w_s_uni_reg)
        self.use_lpips_checkpoint, self.lpips_chunk_size = bool(use_lpips_checkpoint), _check_nonneg_int("lpips_chunk_size", lpips_chunk_size)
        self.pixel_branch_low_lr, self.dataset_params, self.point_cloud_range = bool(pixel_branch_low_lr), dataset_params, point_cloud_range

        bb_cfg = dict(DEFAULT_BACKBONE_CFG) if backbone is None else _to_dict(backbone)
        bb_cfg.setdefault("type", "BackboneResnet"); bb_cfg.setdefault("erp_convert", True)
        self.backbone = MODELS.build(bb_cfg)

        self.vol_net = CylTriPlaneNet(
            rho_min=self.rho_min, rho_max=self.rho_max, base_ch=base_ch, r_coarse=r_coarse, r_fine=r_fine,
            tpv_layers=tpv_layers, tpv_heads=tpv_heads, use_unik3d_prior=self.use_unik3d_prior, use_unik3d_self_cal=self.use_unik3d_self_cal,
            self_cal_s_min=self.self_cal_s_min, self_cal_s_max=self.self_cal_s_max, self_cal_n_scales=self.self_cal_n_scales,
            self_cal_log_space=self.self_cal_log_space, self_cal_d_max=self.self_cal_d_max, self_cal_w_cons_floor=self.self_cal_w_cons_floor, use_pix_lite=self.use_pix_lite,
            vmf_beta_min=vmf_beta_min, vmf_beta_max=vmf_beta_max, vmf_beta_init=vmf_beta_init, bg_depth_cap=bg_depth_cap,
            use_grad_ckpt=use_grad_ckpt, use_pix_ckpt=use_pix_ckpt, r0=r0, z0=z0, conf_tau=self.conf_tau,
            surf_hw=surf_hw, coarse_hw=coarse_hw, u_r_bounds=u_r_bounds, u_z_bounds=u_z_bounds,
        )
        self.bg_depth_cap = self.vol_net.bg_depth_cap

        renderer_kwargs = dict(resolution=[int(surf_hw[0]), int(surf_hw[1])], znear=0.1, zfar=max(15.0, self.rho_max), prune_invisible=False)
        renderer_kwargs.update(_to_dict(render_cfg)); renderer_kwargs.update(_to_dict(camera_args))
        self.camera_args = renderer_kwargs
        self.renderer = GaussianRenderer(self.device, **renderer_kwargs)
        self.perceptual_loss = LPIPS().eval() if self.w_lpips > 0.0 else None
        self.benchmarker = Benchmarker()
        self._enforce_frozen_state()

    def _enforce_frozen_state(self) -> None:
        if getattr(self, "perceptual_loss", None) is not None:
            self.perceptual_loss.requires_grad_(False); self.perceptual_loss.eval()

    def _load_backbone_from_pansplat(self, ckpt_path: str) -> int:
        if not os.path.isfile(ckpt_path): raise FileNotFoundError(f"OmniGaussianCylTriPlane: PanSplat ckpt not found: {ckpt_path!r}")
        raw = torch.load(ckpt_path, map_location="cpu")
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        prefix = "encoder.backbone."
        bb_sd = OrderedDict((k[len(prefix) :], v) for k, v in sd.items() if k.startswith(prefix))
        if not bb_sd: raise RuntimeError(f"OmniGaussianCylTriPlane: checkpoint {ckpt_path!r} has 0 {prefix!r} keys")
        missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=True)
        if missing or unexpected: raise RuntimeError(f"OmniGaussianCylTriPlane: backbone mismatch (missing={len(missing)}, unexpected={len(unexpected)})")
        print(f"==> [OmniGaussianCylTriPlane] Loaded {len(bb_sd)} backbone keys from {ckpt_path}")
        return len(bb_sd)

    def init_weights(self) -> None:
        if getattr(self, "_is_init", False): return
        if self.pansplat_ckpt: self._load_backbone_from_pansplat(self.pansplat_ckpt)
        self.backbone._is_init = self.vol_net._is_init = self._is_init = True
        self._enforce_frozen_state()

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "perceptual_loss", None) is not None: self.perceptual_loss.eval()
        return self

    @property
    def device(self): return next(self.parameters()).device

    @property
    def dtype(self): return next(self.parameters()).dtype

    def extract_img_feat(self, img: torch.Tensor, viewmats: torch.Tensor, status: str = "train"):
        return self.backbone(img, None, None, None, viewmats)

    def get_optimizer_param_groups(
        self, base_lr: float, backbone_lr_mult: Optional[float] = None, scalar_lr_mult: Optional[float] = None,
    ) -> List[Dict]:
        """Return named AdamW groups: ``lr_vol``, ``lr_bb``, and ``lr_scalars`` (``vmf_raw`` + ``log_scale_uni``, wd=0)."""
        lr_val = _check_float("base_lr", base_lr, positive=True)
        bb_mult = self.backbone_lr_mult if backbone_lr_mult is None else _check_float("backbone_lr_mult", backbone_lr_mult, positive=True)
        sc_mult = self.scalar_lr_mult if scalar_lr_mult is None else _check_float("scalar_lr_mult", scalar_lr_mult, positive=True)
        self._enforce_frozen_state()

        bb_ids = {id(p) for p in self.backbone.parameters()}
        scalar_params = [p for p in (self.vol_net.vmf_raw, self.vol_net.log_scale_uni) if p is not None and p.requires_grad]
        scalar_ids = {id(p) for p in scalar_params}
        vol_params, bb_params = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in scalar_ids:
                continue
            (bb_params if id(p) in bb_ids else vol_params).append(p)

        groups: List[Dict] = [
            {"params": vol_params, "lr": lr_val, "name": "lr_vol"},
            {"params": bb_params, "lr": lr_val * bb_mult, "name": "lr_bb"},
        ]
        if scalar_params:
            groups.append({"params": scalar_params, "lr": lr_val * sc_mult, "weight_decay": 0.0, "name": "lr_scalars"})
        return groups

    def configure_optimizers(self, lr: float, weight_decay: Optional[float] = None):
        wd = self.weight_decay if weight_decay is None else _check_float("weight_decay", weight_decay)
        return [torch.optim.AdamW(self.get_optimizer_param_groups(lr), lr=float(lr), betas=(0.9, 0.999), weight_decay=wd, eps=1e-8)]

    def _extract_ctx_tensor(self, inputs_pix: Dict, key: str, exp_shape: Tuple[int, ...], dev, dtype) -> Optional[torch.Tensor]:
        raw = inputs_pix.get(key)
        if raw is None:
            return None
        if not torch.is_tensor(raw) or tuple(raw.shape) != exp_shape:
            got = tuple(raw.shape) if torch.is_tensor(raw) else type(raw).__name__
            raise ValueError(f"inputs_pix[{key!r}] shape {got} != expected {exp_shape} (ensure skip_mono_cube=False)")
        return raw.to(dev, dtype=dtype)

    def get_data(self, batch: Dict, *, for_test: bool = False) -> Dict[str, Optional[torch.Tensor]]:
        """Extract tensors; strict zero-touch on GT depth/mask when not for_test and depth_supervision!='gt'."""
        dev = self.device
        inputs_pix, outputs = batch["inputs_pix"], batch["outputs"]
        imgs, c2ws = batch["inputs"]["rgb"].to(dev, dtype=self.dtype), inputs_pix["c2w"].to(dev, dtype=torch.float32)
        exp_shape = (int(imgs.shape[0]), int(imgs.shape[1]), 1, int(imgs.shape[-2]), int(imgs.shape[-1]))
        is_pix_map = isinstance(inputs_pix, Mapping)

        ctx_depth_gt = ctx_mask_gt = None
        if not for_test and self.depth_supervision == "gt" and is_pix_map:
            ctx_depth_gt = self._extract_ctx_tensor(inputs_pix, "depth_gt", exp_shape, dev, torch.float32)
            ctx_mask_gt = self._extract_ctx_tensor(inputs_pix, "mask_gt", exp_shape, dev, torch.bool)
            if ctx_mask_gt is None and ctx_depth_gt is not None:
                ctx_mask_gt = torch.isfinite(ctx_depth_gt) & (ctx_depth_gt > self.rho_min) & (ctx_depth_gt < self.rho_max)

        ctx_depth_m = ctx_conf_m = None
        if (self.use_unik3d_prior or (not for_test and self.depth_supervision in ("unik3d", "unik3d_v2"))) and is_pix_map:
            ctx_depth_m = self._extract_ctx_tensor(inputs_pix, "depth_m", exp_shape, dev, torch.float32)
            if self.use_unik3d_conf:
                raw_cm = inputs_pix.get("conf_m")
                if raw_cm is not None and not (torch.is_tensor(raw_cm) and tuple(raw_cm.shape[-2:]) != exp_shape[-2:]):
                    ctx_conf_m = self._extract_ctx_tensor(inputs_pix, "conf_m", exp_shape, dev, torch.float32)
                raw_cmv = inputs_pix.get("conf_m_valid") if ctx_conf_m is not None else None
                if raw_cmv is not None:
                    if not torch.is_tensor(raw_cmv): raise ValueError(f"inputs_pix['conf_m_valid'] must be Tensor, got {type(raw_cmv).__name__}")
                    cmv = raw_cmv.to(dev, dtype=torch.bool)
                    if cmv.ndim in (2, 3) and tuple(cmv.shape[:2]) == exp_shape[:2] and (cmv.ndim == 2 or cmv.shape[2] == 1):
                        cmv = cmv.view(exp_shape[0], exp_shape[1], 1, 1, 1)
                    elif cmv.ndim != 5 or tuple(cmv.shape[:2]) != exp_shape[:2] or cmv.shape[2] != 1 or cmv.shape[3] not in (1, exp_shape[3]) or cmv.shape[4] not in (1, exp_shape[4]):
                        raise ValueError(f"inputs_pix['conf_m_valid'] shape {tuple(raw_cmv.shape)} incompatible with {exp_shape}")
                    ctx_conf_m = None if not bool(cmv.any().item()) else (ctx_conf_m if bool(cmv.all().item()) else torch.where(cmv, ctx_conf_m, torch.zeros_like(ctx_conf_m)))

        opt = lambda k, dt: (v.to(dev, dtype=dt) if (v := outputs.get(k)) is not None else None)
        read_tgt_gt = for_test or self.depth_supervision == "gt"
        return {
            "imgs": imgs, "c2ws": c2ws, "ctx_depth_gt": ctx_depth_gt, "ctx_mask_gt": ctx_mask_gt,
            "ctx_depth_m": ctx_depth_m, "ctx_conf_m": ctx_conf_m,
            "output_imgs": outputs["rgb"].to(dev, dtype=torch.float32), "output_c2ws": outputs["c2w"].to(dev, dtype=torch.float32),
            "output_fovxs": outputs["fovx"].to(dev, dtype=torch.float32), "output_fovys": outputs["fovy"].to(dev, dtype=torch.float32),
            "output_depths": opt("depth", torch.float32), "output_depths_m": opt("depth_m", torch.float32),
            "depth_gt": opt("depth_gt", torch.float32) if read_tgt_gt else None, "mask_gt": opt("mask_gt", torch.bool) if read_tgt_gt else None,
        }

    def _render_views(self, vol_out: Dict[str, torch.Tensor], c2w_tgt: torch.Tensor, fovx: torch.Tensor, fovy: torch.Tensor,
                      pix_out: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        cam_pos, v_out = c2w_tgt[:, :, :3, 3].float(), int(c2w_tgt.shape[1])
        colors_vol = self.vol_net.eval_vol_colors(vol_out, cam_pos)
        if pix_out is None:
            return self.renderer.render_explicit(means=vol_out["means"], colors=colors_vol, opacities=vol_out["opacities"],
                                                 cov3D_precomp=vol_out["cov6"], c2w=c2w_tgt, fovx=fovx, fovy=fovy)
        pix_op_v = self.vol_net.compute_vmf_opacities(pix_out, cam_pos)
        return self.renderer.render_explicit(
            means=torch.cat((vol_out["means"], pix_out["means"]), dim=1),
            colors=torch.cat((colors_vol, pix_out["colors"].unsqueeze(1).expand(-1, v_out, -1, -1)), dim=2),
            opacities=torch.cat((vol_out["opacities"].unsqueeze(1).expand(-1, v_out, -1, -1), pix_op_v), dim=2),
            cov3D_precomp=torch.cat((vol_out["cov6"], pix_out["cov6"]), dim=1), c2w=c2w_tgt, fovx=fovx, fovy=fovy,
        )

    def _render_pix_only(self, pix_out: Dict[str, torch.Tensor], c2w_tgt: torch.Tensor, fovx: torch.Tensor, fovy: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.renderer.render_explicit(
            means=pix_out["means"], colors=pix_out["colors"], opacities=self.vol_net.compute_vmf_opacities(pix_out, c2w_tgt[:, :, :3, 3].float()),
            cov3D_precomp=pix_out["cov6"], c2w=c2w_tgt, fovx=fovx, fovy=fovy,
        )

    def _photo_loss(self, pred: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        return compute_metric_aligned_photo_loss(
            pred, gt, self.perceptual_loss, w_lpips=self.w_lpips, w_ssim=self.w_ssim,
            use_lpips_checkpoint=self.use_lpips_checkpoint, lpips_chunk_size=self.lpips_chunk_size,
        )

    @staticmethod
    def _split_target_views(c2w_ctx: torch.Tensor, c2w_out: torch.Tensor) -> Tuple[List[int], List[int]]:
        ctx_idx, used = [], set()
        for vi in range(int(c2w_ctx.shape[1])):
            for ti in range(int(c2w_out.shape[1])):
                if ti not in used and torch.allclose(c2w_out[:, ti], c2w_ctx[:, vi], atol=1e-4, rtol=1e-4):
                    ctx_idx.append(ti); used.add(ti); break
        return ctx_idx, [ti for ti in range(int(c2w_out.shape[1])) if ti not in used]

    def _compute_depth_losses(
        self, vol_out: Dict[str, torch.Tensor], rp_vol_ctx_d: torch.Tensor, c2ws: torch.Tensor,
        data_dict: Dict[str, Optional[torch.Tensor]], pix_out: Optional[Dict[str, torch.Tensor]] = None,
        s_cal_override: Optional[torch.Tensor] = None, w_cons_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c2w_mid = vol_out["c2w_mid"]
        z_vol = vol_out["inv_rho_c"].float().sum() * 0.0 + vol_out["inv_rho_f"].float().sum() * 0.0
        z_rd = rp_vol_ctx_d.float().sum() * 0.0
        z_pix = pix_out["inv_d_pix"].float().sum() * 0.0 if pix_out is not None else z_rd
        if self.depth_supervision == "none": return z_vol, z_rd, z_pix
        if self.depth_supervision == "gt":
            ctx_d, ctx_m = data_dict["ctx_depth_gt"], data_dict["ctx_mask_gt"]
            dirs_ctx = self.vol_net.dirs_s if (ctx_d is not None and tuple(ctx_d.shape[-2:]) == tuple(self.vol_net.dirs_s.shape[:2])) else None
            l_vol_d = compute_vol_depth_loss(vol_out["inv_rho_c"], vol_out["inv_rho_f"], c2w_mid[:, :3, 3], c2w_mid[:, :3, :3],
                                             ctx_d, ctx_m, c2ws, rho_min=self.rho_min, rho_max=self.rho_max, dirs_ctx=dirs_ctx)
            l_rd = compute_rendered_log_depth_loss(rp_vol_ctx_d, ctx_d, ctx_m, min_depth=min(0.25, self.rho_min),
                                                   rho_min=self.rho_min, rho_max=self.rho_max) if (ctx_d is not None and ctx_m is not None) else z_rd
            l_pix = compute_deadzone_pix_depth_loss(pix_out["inv_d_pix"], ctx_d, rho_min=self.rho_min, rho_max=self.rho_max,
                                                    deadzone=0.02, ctx_mask_gt=ctx_m) if pix_out is not None else z_pix
            return l_vol_d, l_rd, l_pix

        if self.depth_supervision == "unik3d_v2":
            ctx_dm, ctx_cm = data_dict["ctx_depth_m"], data_dict["ctx_conf_m"]
            b_dim = int(c2ws.shape[0])
            s_cal = s_cal_override if s_cal_override is not None else vol_out.get("s_cal")
            if s_cal is None:
                s_cal = (self.vol_net.get_unik3d_scale().detach().view(1, 1).expand(b_dim, 1)
                         if self.use_unik3d_prior else c2ws.new_ones((b_dim, 1), dtype=torch.float32))
            w_cons = w_cons_override if w_cons_override is not None else vol_out.get("w_cons")
            if w_cons is None and ctx_dm is not None: _, w_cons = map_unik3d_confidence(ctx_dm, ctx_cm, conf_tau=self.conf_tau)
            dirs_ctx = self.vol_net.dirs_s if (ctx_dm is not None and tuple(ctx_dm.shape[-2:]) == tuple(self.vol_net.dirs_s.shape[:2])) else None
            l_vol_d = compute_vol_unik3d_v2_depth_loss(
                vol_out["inv_rho_c"], vol_out["inv_rho_f"], c2w_mid[:, :3, 3], c2w_mid[:, :3, :3], ctx_dm, ctx_cm, c2ws,
                s_cal, w_cons_ctx=w_cons, rho_min=self.rho_min, rho_max=self.rho_max, deadzone=self.unik3d_deadzone,
                conf_tau=self.conf_tau, dirs_ctx=dirs_ctx, clamp_near_nadir=self.unik3d_clamp_near,
                r_coarse=self.vol_net.r_coarse, sup_c_floor=self.unik3d_sup_c_floor,
            )
            dm_cal = (ctx_dm.float().detach() * s_cal.float().detach().view(b_dim, *([1] * (ctx_dm.ndim - 1)))) if ctx_dm is not None else None
            w_rd = apply_unik3d_sup_c_floor(w_cons, ctx_dm, ctx_cm, sup_c_floor=self.unik3d_sup_c_floor, conf_tau=self.conf_tau)
            l_rd = compute_deadzone_metric_unik3d_loss(rp_vol_ctx_d, dm_cal, w_rd, min_depth=min(0.25, self.rho_min), rho_max=self.rho_max, deadzone=self.unik3d_deadzone)
            if pix_out is not None:
                with torch.cuda.amp.autocast(enabled=False):
                    inv_p, inv_a = pix_out["inv_d_pix"].float(), pix_out["inv_d_anc"].detach().float()
                    l_pix = F.relu((inv_p - inv_a).abs() - 0.03 * inv_a).mean()
            else: l_pix = z_pix
            return l_vol_d, l_rd, l_pix

        # depth_supervision == "unik3d" (0 GT depth!)
        ctx_dm, ctx_cm = data_dict["ctx_depth_m"], data_dict["ctx_conf_m"]
        dirs_ctx = self.vol_net.dirs_s if (ctx_dm is not None and tuple(ctx_dm.shape[-2:]) == tuple(self.vol_net.dirs_s.shape[:2])) else None
        l_vol_d = compute_vol_unik3d_depth_loss(
            vol_out["inv_rho_c"], vol_out["inv_rho_f"], c2w_mid[:, :3, 3], c2w_mid[:, :3, :3], ctx_dm, ctx_cm, c2ws,
            ref_depth_ctx=rp_vol_ctx_d, rho_min=self.rho_min, rho_max=self.rho_max, w_pcc=self.w_unik3d_pcc, conf_tau=self.conf_tau, dirs_ctx=dirs_ctx,
        )
        l_rd = compute_scale_invariant_unik3d_loss(rp_vol_ctx_d, ctx_dm, ctx_cm, min_depth=min(0.25, self.rho_min),
                                                   rho_max=self.rho_max, w_pcc=self.w_unik3d_pcc, conf_tau=self.conf_tau)
        if pix_out is not None:
            d_pix = 1.0 / pix_out["inv_d_pix"].float().clamp(min=self.vol_net.inv_rho_min, max=self.vol_net.inv_rho_max)
            l_pix = compute_scale_invariant_unik3d_loss(d_pix, ctx_dm, ctx_cm, min_depth=min(0.25, self.rho_min),
                                                        rho_max=self.rho_max, w_pcc=self.w_unik3d_pcc, conf_tau=self.conf_tau)
        else:
            l_pix = z_pix
        return l_vol_d, l_rd, l_pix

    def forward(self, batch: Dict, split: Optional[str] = None, iter: int = 0, iter_end: int = 100000):
        split = ("train" if self.training else "val") if split is None else split
        data_dict = self.get_data(batch, for_test=False)
        imgs, c2ws = data_dict["imgs"], data_dict["c2ws"]
        out_imgs, out_c2w, out_fx, out_fy = data_dict["output_imgs"], data_dict["output_c2ws"], data_dict["output_fovxs"], data_dict["output_fovys"]
        b, v_ctx, _, hs, ws = imgs.shape
        v_out = int(out_imgs.shape[1])
        if v_out < 1 or int(out_c2w.shape[1]) != v_out:
            raise ValueError(f"Expected >= 1 target view with matching c2w, got V_out={v_out}, c2w={int(out_c2w.shape[1])}")

        bb_out = self.extract_img_feat(imgs, c2ws, status=split)
        dm_in = data_dict["ctx_depth_m"] if self.use_unik3d_prior else None
        cm_in = data_dict["ctx_conf_m"] if self.use_unik3d_prior else None
        vol_out = self.vol_net(bb_out, imgs, c2ws, depth_m=dm_in, conf_m=cm_in)

        ctx_idx, nov_idx = self._split_target_views(c2ws, out_c2w)
        all_ctx_in_targets = len(ctx_idx) == v_ctx
        rp_vol = self._render_views(vol_out, out_c2w, out_fx, out_fy)
        if all_ctx_in_targets:
            rp_vol_ctx_img, rp_vol_ctx_d, rp_vol_ctx_a = rp_vol["image"][:, ctx_idx], rp_vol["depth"][:, ctx_idx], rp_vol["alpha"][:, ctx_idx]
            gt_ctx, c2w_ctx_out, fx_ctx_out, fy_ctx_out = out_imgs[:, ctx_idx], out_c2w[:, ctx_idx], out_fx[:, ctx_idx], out_fy[:, ctx_idx]
        else:
            ctx_fov = c2ws.new_full((b, v_ctx), math.pi * 0.5)
            rp_vc = self._render_views(vol_out, c2ws, ctx_fov, ctx_fov)
            rp_vol_ctx_img, rp_vol_ctx_d, rp_vol_ctx_a = rp_vc["image"], rp_vc["depth"], rp_vc["alpha"]
            gt_ctx, c2w_ctx_out, fx_ctx_out, fy_ctx_out = imgs.float(), c2ws, ctx_fov, ctx_fov

        l_vol_ctx, terms_vol_ctx = self._photo_loss(rp_vol_ctx_img, gt_ctx)
        if nov_idx:
            gt_nov = out_imgs[:, nov_idx]
            l_vol_nov, terms_vol_nov = self._photo_loss(rp_vol["image"][:, nov_idx], gt_nov)
            l_vol_photo = 0.70 * l_vol_nov + 0.30 * l_vol_ctx
        else:
            gt_nov, l_vol_nov, terms_vol_nov, l_vol_photo = gt_ctx, l_vol_ctx, terms_vol_ctx, l_vol_ctx
        l_alpha = ((0.995 - rp_vol["alpha"].float()).clamp(min=0.0) ** 2).mean()

        if self.depth_supervision == "unik3d_v2":
            prog = min(max(float(iter) / max(float(iter_end), 1.0), 0.0), 1.0)
            uni_decay = self.unik3d_decay_floor + (1.0 - self.unik3d_decay_floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog / self.unik3d_decay_frac, 1.0)))
            w_vol_d, w_rd_d, w_pix_d = 0.06 * uni_decay, 0.025 * uni_decay, 0.05
        else:
            uni_decay, w_vol_d, w_rd_d, w_pix_d = None, 0.10, 0.05, 0.10

        s_eff_sup = w_cons_sup = has_cal_log = l_s_uni = None
        if self.depth_supervision == "unik3d_v2" and v_ctx == 1 and self.training and split == "train" and nov_idx and data_dict["ctx_depth_m"] is not None:
            s_tr, w_cons_tr, has_tr = calibrate_unik3d_scale_v1_train(
                imgs, c2ws, data_dict["ctx_depth_m"], data_dict["ctx_conf_m"], out_imgs[:, nov_idx], out_c2w[:, nov_idx],
                s_min=self.self_cal_s_min, s_max=self.self_cal_s_max, n_scales=self.self_cal_n_scales,
                conf_tau=self.conf_tau, log_space=self.self_cal_log_space, d_max=self.self_cal_d_max,
                w_cons_floor=self.self_cal_w_cons_floor,
            )
            s_fb = vol_out.get("s_cal")
            if s_fb is None:
                s_fb = self.vol_net.get_unik3d_scale().detach().view(1, 1).expand(b, 1) if self.use_unik3d_prior else c2ws.new_ones((b, 1), dtype=torch.float32)
            w_cons_fb = vol_out.get("w_cons")
            if w_cons_fb is None:
                _, w_cons_fb = map_unik3d_confidence(data_dict["ctx_depth_m"], data_dict["ctx_conf_m"], conf_tau=self.conf_tau)
            s_eff_sup, w_cons_sup, has_cal_log = torch.where(has_tr.view(b, 1), s_tr, s_fb), torch.where(has_tr.view(b, 1, 1, 1, 1), w_cons_tr, w_cons_fb), has_tr
            if self.vol_net.log_scale_uni is not None:
                with torch.cuda.amp.autocast(enabled=False):
                    b_log = self.vol_net._log_scale_bound
                    log_s_cur = self.vol_net.log_scale_uni.float().clamp(-b_log, b_log)
                    l_s_uni = ((log_s_cur - torch.log(s_tr.float().clamp(min=self.self_cal_s_min, max=self.self_cal_s_max)).detach()) ** 2)[has_tr].mean() if bool(has_tr.any().item()) else log_s_cur.sum() * 0.0

        loss_terms: Dict[str, float] = {}
        if not self.use_pix_lite:
            l_vol_d, l_rd_vol, _ = self._compute_depth_losses(vol_out, rp_vol_ctx_d, c2ws, data_dict, None, s_eff_sup, w_cons_sup)
            loss, render_pkg_fuse = l_vol_photo + w_vol_d * l_vol_d + w_rd_d * l_rd_vol + 0.01 * l_alpha, rp_vol
            for k, v in terms_vol_nov.items():
                loss_terms[f"{split}/loss_{k}"] = float(v)
        else:
            bb_det = {"trans_features": [t.detach() for t in bb_out["trans_features"]], "cnn_features": [t.detach() for t in bb_out["cnn_features"]]}
            pix_out = self.vol_net.forward_pix_lite(bb_det, imgs, c2ws, vol_out["zb_raw"].detach(), rp_vol_ctx_img.detach(), rp_vol_ctx_d.detach(), rp_vol_ctx_a.detach())
            vol_det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in vol_out.items()}
            rp_joint_nov = self._render_views(vol_out, out_c2w[:, nov_idx], out_fx[:, nov_idx], out_fy[:, nov_idx], pix_out=pix_out) if nov_idx else self._render_views(vol_out, out_c2w, out_fx, out_fy, pix_out=pix_out)
            l_joint_nov, terms_joint_nov = self._photo_loss(rp_joint_nov["image"], gt_nov if nov_idx else out_imgs)
            rp_pix_ctx = self._render_views(vol_det, c2w_ctx_out, fx_ctx_out, fy_ctx_out, pix_out=pix_out)
            l_pix_ctx, _ = self._photo_loss(rp_pix_ctx["image"], gt_ctx)
            l_photo = 0.50 * l_joint_nov + 0.50 * l_vol_photo + 0.25 * l_pix_ctx
            l_vol_d, l_rd_vol, l_pix_d = self._compute_depth_losses(vol_out, rp_vol_ctx_d, c2ws, data_dict, pix_out, s_eff_sup, w_cons_sup)
            with torch.cuda.amp.autocast(enabled=False):
                clean_mask = ((pix_out["e_ctx"].detach().float().abs().mean(dim=2, keepdim=True) < 0.04) & pix_out["valid_zb"].detach().bool()).float()
                op_map = pix_out["opacities"].float().view(b, v_ctx, 1, hs, ws)
                l_pix_sparse = (op_map * (1.0 + 4.0 * clean_mask)).mean()
            loss = l_photo + (w_vol_d * l_vol_d + w_rd_d * l_rd_vol + w_pix_d * l_pix_d) + 0.01 * l_alpha + self.w_pix_sparse * l_pix_sparse
            if all_ctx_in_targets and nov_idx:
                ctx_pos, nov_pos = {ti: i for i, ti in enumerate(ctx_idx)}, {ti: i for i, ti in enumerate(nov_idx)}
                render_pkg_fuse = {k: torch.cat([rp_pix_ctx[k][:, ctx_pos[ti] : ctx_pos[ti] + 1] if ti in ctx_pos else rp_joint_nov[k][:, nov_pos[ti] : nov_pos[ti] + 1] for ti in range(v_out)], dim=1) for k in ("image", "depth", "alpha")}
            else:
                render_pkg_fuse = rp_joint_nov
            for k, v in terms_joint_nov.items():
                loss_terms[f"{split}/loss_{k}"] = float(v)
            for k, val in (("loss_joint_nov", l_joint_nov), ("loss_pix_ctx", l_pix_ctx), ("loss_pix_depth", l_pix_d), ("loss_pix_sparse", l_pix_sparse), ("op_pix_mean", op_map.mean()), ("vmf_beta", self.vol_net.get_vmf_beta())):
                loss_terms[f"{split}/{k}"] = float(val.detach().item())
        if l_s_uni is not None: loss = loss + self.w_s_uni_reg * l_s_uni
        if self.depth_supervision == "unik3d_v2" and self.w_rd_pcc > 0.0:
            l_rd_pcc = compute_deadzone_depth_pcc_loss(rp_vol_ctx_d, data_dict["ctx_depth_m"], min_depth=min(0.25, self.rho_min), rho_max=self.rho_max, deadzone=self.rd_pcc_deadzone)
            loss = loss + self.w_rd_pcc * l_rd_pcc
            loss_terms[f"{split}/loss_rd_pcc"] = float(l_rd_pcc.detach().item())
        for k, val in (("loss_vol_nov", l_vol_nov), ("loss_vol_ctx", l_vol_ctx), ("loss_vol_depth", l_vol_d), ("loss_rd_vol", l_rd_vol), ("loss_alpha", l_alpha), ("loss_total", loss), ("occ_k", self.vol_net.occ_vis_strength)):
            loss_terms[f"{split}/{k}"] = float(val.detach().item())
        if self.use_unik3d_prior: loss_terms[f"{split}/s_uni"] = float(self.vol_net.get_unik3d_scale().detach().item())
        if self.depth_supervision == "unik3d_v2" or self.use_unik3d_self_cal:
            s_cal_log, hc_log = (s_eff_sup if s_eff_sup is not None else vol_out.get("s_cal")), (has_cal_log if has_cal_log is not None else vol_out.get("has_cal"))
            if s_cal_log is not None: loss_terms[f"{split}/s_cal"] = float(s_cal_log.float().mean().item())
            if hc_log is not None: loss_terms[f"{split}/has_cal_frac"] = float(hc_log.float().mean().item())
            if l_s_uni is not None: loss_terms[f"{split}/loss_s_uni"] = float(l_s_uni.detach().item())
            if uni_decay is not None: loss_terms[f"{split}/uni_decay"] = float(uni_decay)

        tgt_d_gt, tgt_m_gt = data_dict["depth_gt"], data_dict["mask_gt"]
        d_shape = tuple(render_pkg_fuse["depth"].shape)
        if tgt_d_gt is not None and tgt_m_gt is not None and tuple(tgt_d_gt.shape) == d_shape and tuple(tgt_m_gt.shape) == d_shape:
            for k, v in compute_depth_metrics_no_grad(render_pkg_fuse["depth"], tgt_d_gt, tgt_m_gt).items():
                loss_terms[f"{split}/{k}"] = float(v)

        return (loss, loss_terms, render_pkg_fuse, None, rp_vol, None, None, None, data_dict)

    def validation_step(self, batch: Dict, val_result_savedir: str) -> Dict[str, float]:
        _, loss_term_val, rp_fuse, rp_pix, rp_vol, gs_all, gs_pix, gs_vol, batch_data = self.forward(batch, "val")
        self.save_val_results(batch_data, rp_fuse, rp_pix, rp_vol, gs_all, gs_pix, gs_vol, val_result_savedir)
        return loss_term_val

    def forward_test(self, batch: Dict, render_mode: str = "fuse"):
        """Evaluate with ZERO GT depth leakage (works for mp3d_double_256 V=2 AND mp3d_single_256 V=1!)."""
        if render_mode not in ("fuse", "vol_only", "pix_only"):
            raise ValueError(f"Unsupported render_mode {render_mode!r}; expected 'fuse', 'vol_only', or 'pix_only'")
        if render_mode == "pix_only" and not self.use_pix_lite:
            raise ValueError("render_mode='pix_only' requires use_pix_lite=True")
        data_dict = self.get_data(batch, for_test=True)
        imgs, c2ws = data_dict["imgs"], data_dict["c2ws"]
        render_c2w, render_fovxs, render_fovys = data_dict["output_c2ws"], data_dict["output_fovxs"], data_dict["output_fovys"]
        b, v_ctx = int(imgs.shape[0]), int(imgs.shape[1])

        with self.benchmarker.time("cyl_triplane"):
            bb_out = self.extract_img_feat(imgs, c2ws, status="test")
            dm_in = data_dict["ctx_depth_m"] if self.use_unik3d_prior else None
            cm_in = data_dict["ctx_conf_m"] if self.use_unik3d_prior else None
            vol_out = self.vol_net(bb_out, imgs, c2ws, depth_m=dm_in, conf_m=cm_in)
            pix_out = None
            if self.use_pix_lite and render_mode != "vol_only":
                ctx_fov = c2ws.new_full((b, v_ctx), math.pi * 0.5)
                rp_vol_ctx = self._render_views(vol_out, c2ws, ctx_fov, ctx_fov)
                pix_out = self.vol_net.forward_pix_lite(bb_out, imgs, c2ws, vol_out["zb_raw"],
                                                        rp_vol_ctx["image"], rp_vol_ctx["depth"], rp_vol_ctx["alpha"])

        with self.benchmarker.time("render", num_calls=int(render_c2w.shape[1])):
            if render_mode == "vol_only" or pix_out is None:
                render_pkg = self._render_views(vol_out, render_c2w, render_fovxs, render_fovys)
            elif render_mode == "pix_only":
                render_pkg = self._render_pix_only(pix_out, render_c2w, render_fovxs, render_fovys)
            else:
                render_pkg = self._render_views(vol_out, render_c2w, render_fovxs, render_fovys, pix_out=pix_out)

        dc_vol = torch.cat(((vol_out["sh_t1"][:, :, 0, :].detach().float() * SH_C0 + 0.5).clamp(0.0, 1.0), vol_out["rgb_t3"]), dim=1)
        gs_vol_14 = _pack_gaussians_14(vol_out["means"], dc_vol, vol_out["opacities"], vol_out["cov6"])
        if render_mode == "pix_only" and pix_out is not None:
            gaussians_14 = _pack_gaussians_14(pix_out["means"], pix_out["colors"], pix_out["opacities"], pix_out["cov6"])
        elif pix_out is not None:
            gaussians_14 = torch.cat((gs_vol_14, _pack_gaussians_14(pix_out["means"], pix_out["colors"], pix_out["opacities"], pix_out["cov6"])), dim=1)
        else:
            gaussians_14 = gs_vol_14

        preds = {"img": render_pkg["image"].float(), "depth": render_pkg["depth"].squeeze(2).float(), "gaussian": gaussians_14}
        gts = {
            "img": data_dict["output_imgs"].float(),
            "depth": data_dict["output_depths"].float() if data_dict["output_depths"] is not None else None,
            "depth_m": data_dict["output_depths_m"].float() if data_dict["output_depths_m"] is not None else None,
            "depth_gt": data_dict["depth_gt"].float() if data_dict["depth_gt"] is not None else None,
            "mask_gt": data_dict["mask_gt"],
        }
        return preds, gts

    def save_val_results(self, batch_gt: Dict, render_pkg_fuse: Dict, render_pkg_pixel, render_pkg_volume,
                         gaussians_all, gaussians_pixel, gaussians_volume, save_dir: str) -> None:
        batch_size, n_views = render_pkg_fuse["image"].shape[:2]
        rgbs_gt = batch_gt["output_imgs"].detach().float().cpu()
        depth_ref = batch_gt.get("depth_gt")
        if depth_ref is None or tuple(depth_ref.shape[-2:]) != tuple(rgbs_gt.shape[-2:]):
            depth_ref = batch_gt.get("output_depths")
        if depth_ref is None or tuple(depth_ref.shape[-2:]) != tuple(rgbs_gt.shape[-2:]):
            depth_ref = torch.zeros_like(render_pkg_fuse["depth"])
        depth_ref_vis = (depth_ref.detach().float() / depth_ref.detach().float().max().clamp(min=1e-6)).repeat(1, 1, 3, 1, 1).cpu()
        sample_save_dir = os.path.dirname(save_dir) or "."
        os.makedirs(sample_save_dir, exist_ok=True)
        stem_prefix = os.path.basename(save_dir) or "val"
        for i in range(batch_size):
            for v in range(n_views):
                rgb = render_pkg_fuse["image"][i, v].detach().float().cpu()
                depth = render_pkg_fuse["depth"][i, v].detach().float()
                depth_abs = (depth / depth.max().clamp(min=1e-6)).repeat(3, 1, 1).cpu()
                alpha = render_pkg_fuse["alpha"][i, v].detach().float().clamp(0.0, 1.0).repeat(3, 1, 1).cpu()
                grid = torch.cat((torch.cat((rgbs_gt[i, v], depth_ref_vis[i, v], alpha), dim=-1),
                                  torch.cat((rgb, depth_abs, alpha), dim=-1)), dim=1)
                imageio.imwrite(os.path.join(sample_save_dir, f"{stem_prefix}-sample-{i}-cyl_triplane-{v}.png"),
                                (grid.permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8))
