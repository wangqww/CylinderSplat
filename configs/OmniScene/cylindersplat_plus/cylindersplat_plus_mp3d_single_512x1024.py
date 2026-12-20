# CylinderSplat+ (V=1, Matterport3D 512x1024, coarse_hw=(128, 256))
# - Pretrained BackboneResnet (erp_convert=True, loaded from CYLINDERSPLAT_PANSPLAT_CKPT when training from scratch)
# - Unified 100m cylindrical tri-plane geometry (rho in [0.5, 100.0]m, r0=2.5, z0=2.5, u_r=(0.03, 0.975), u_z=(0.05, 0.95), bg_depth_cap=3.0)
# - Upgraded Stage A coarse ray grid coarse_hw=(128, 256) (matching f4 resolution, 2x upsample to fine_hw=(256, 512), 488/488 compatible)
# - Zero GT depth supervision: train-only V=1 log-space self-calibration (s in [0.40, 1.80], d_max=60m, w_cons_floor=0.15)
#   + log_scale_uni reg (w_s_uni_reg=0.05) + unik3d_v2 deadzone loss (0.12, clamp_near=True, sup_c_floor=0.20)
#   + deadzone structural PCC (w_rd_pcc=0.025, dz=0.08) + sparse pixel-branch reg (w_pix_sparse=1.0e-3)
# - Entry plus_mp3d_single_512: 18 epochs, bs=6/GPU, B_global=24 (4 GPUs), lr=8.660e-4 -> 15012 steps
# NOTE: _base_ MUST appear BEFORE `import os` for mmengine 0.10.7 compatibility.
_base_ = [
    "../_base_/optimizer.py",
    "../_base_/schedule.py",
]

import os

exp_name = "cylindersplat_plus_mp3d_single_512x1024"
output_dir = "workdirs"

lr = 8.660254e-4
weight_decay = 0.01
grad_max_norm = 0.5
print_freq = 10
save_freq = 1668
val_freq = 1668
max_epochs = 18
save_epoch_freq = -1

# 18 ep * 834 steps/ep at B_global=24 (4 GPUs x bs=6), passed as iter_end for unik3d_v2 cosine curriculum
max_train_steps = 15012
mixed_precision = "bf16"
gradient_accumulation_steps = 1
resume_from = False
report_to = "tensorboard"

seed = 1111
resolution = [512, 1024]
load_gt_depth_train = False

dataset_params = dict(
    dataset_name="nuScenesDataset",
    seed=seed,
    resolution=resolution,
    batch_size_train=6,
    batch_size_val=1,
    batch_size_test=1,
    num_workers=32,
    num_workers_val=32,
    num_workers_test=32,
    extrap_prob=0.0,
    ctx_target_prob=0.0,
    skip_mono_cube=False,
    skip_unused_depths=False,
    load_gt_depth_train=load_gt_depth_train,
    fix_opengl_pose=True,
)

near = 0.1
far = 100.0
camera_args = dict(
    resolution=resolution,
    znear=near,
    zfar=far,
)

eval_args = dict(
    save_vis=True,
    save_ply=True,
)

switches = dict(
    ddp_forward=True,
    train_shuffle=True,
    prune_invisible=True,
    backbone_erp_convert=True,
    pixel_branch_low_lr=True,
)

model = dict(
    type="OmniGaussianCylTriPlane",
    backbone=dict(
        type="BackboneResnet",
        feature_channels=[128, 96, 64, 32],
        num_transformer_layers=6,
        ffn_dim_expansion=4,
        no_cross_attn=False,
        num_head=1,
    ),
    pansplat_ckpt=os.environ.get("CYLINDERSPLAT_PANSPLAT_CKPT", ""),
    surf_hw=(512, 1024),
    coarse_hw=(128, 256),
    rho_min=0.5,
    rho_max=100.0,
    r0=2.5,
    z0=2.5,
    u_r_bounds=(0.03, 0.975),
    u_z_bounds=(0.05, 0.95),
    base_ch=32,
    r_coarse=64,
    r_fine=12,
    tpv_layers=3,
    tpv_heads=4,
    use_unik3d_prior=True,
    use_unik3d_conf=True,
    use_unik3d_self_cal=True,
    self_cal_s_min=0.40,
    self_cal_s_max=1.80,
    self_cal_n_scales=41,
    self_cal_log_space=True,
    self_cal_d_max=60.0,
    self_cal_w_cons_floor=0.15,
    depth_supervision="unik3d_v2",
    unik3d_deadzone=0.12,
    unik3d_clamp_near=True,
    unik3d_decay_frac=0.35,
    unik3d_decay_floor=0.15,
    unik3d_sup_c_floor=0.20,
    w_rd_pcc=0.025,
    rd_pcc_deadzone=0.08,
    w_pix_sparse=1.0e-3,
    w_s_uni_reg=0.05,
    use_pix_lite=True,
    vmf_beta_min=10.0,
    vmf_beta_max=250.0,
    vmf_beta_init=80.0,
    bg_depth_cap=3.0,
    use_grad_ckpt=False,
    use_pix_ckpt=False,
    backbone_lr_mult=0.15,
    scalar_lr_mult=1.0,
    weight_decay=weight_decay,
    w_lpips=0.045,
    w_ssim=0.04,
    use_lpips_checkpoint=True,
    lpips_chunk_size=2,
    camera_args=camera_args,
)
