"""Pure-PyTorch degree-3 spherical harmonics, world-space 3D Gaussian covariance, and spherical tangent frames.

Zero external dependencies (no e3nn, no timm, no MVS/UniFuse imports):
- Closed-form l=0..3 real SH basis matching e3nn integral normalization (fixing pano_gaussian forward.cu:59 sh[14]).
- Device- and dtype-agnostic wxyz quaternion -> rotation matrix and upper-triangular cov6 [xx, xy, xz, yy, yz, zz].
- Right-handed spherical tangent-frame basis R_sph = [e_theta, e_phi, e_rho] with strict SO(3) orthogonality (det = +1)
  for 360-degree yaw-equivariant anisotropic Gaussians.
"""

import math
from typing import Optional

import torch
from torch import Tensor

# Raw e3nn spherical_harmonics([0, 1, 2, 3], d, normalize=True, normalization="integral") constants.
SH_C0: float = 0.28209479177387814
SH_C1: float = 0.4886025119029199

SH_C2_0: float = 1.0925484305920792
SH_C2_1: float = 1.0925484305920792
SH_C2_2: float = 0.31539156525252005
SH_C2_3: float = 1.0925484305920792
SH_C2_4: float = 0.5462742152960396

SH_C3_0: float = 0.5900435899266435
SH_C3_1: float = 2.890611442640554
SH_C3_2: float = 0.4570457994644658
SH_C3_3: float = 0.3731763325901154
SH_C3_4: float = 0.4570457994644658
SH_C3_5: float = 1.445305721320277
SH_C3_6: float = 0.5900435899266435


def _safe_normalize(vecs: Tensor, eps: float = 1e-8) -> Tensor:
    """Unit-normalize vectors along the last dim with NaN-safe backward at zero norm."""
    sq_norm = (vecs * vecs).sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(sq_norm.clamp(min=eps * eps))
    return vecs * inv_norm


def _eval_sh_basis_deg2(dirs: Tensor) -> Tensor:
    """Evaluate closed-form raw e3nn real SH basis for l=0..2 (9 components).

    Bit-consistent with the first 9 components of ``_eval_sh_basis_deg3``.
    """
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    yz = y * z
    zx = z * x

    c0 = torch.full_like(x, SH_C0)

    # l = 1
    b1 = SH_C1 * x
    b2 = SH_C1 * y
    b3 = SH_C1 * z

    # l = 2
    b4 = SH_C2_0 * zx
    b5 = SH_C2_1 * xy
    b6 = SH_C2_2 * (2.0 * yy - xx - zz)
    b7 = SH_C2_3 * yz
    b8 = SH_C2_4 * (zz - xx)

    return torch.stack((c0, b1, b2, b3, b4, b5, b6, b7, b8), dim=-1)


def eval_sh_deg2(
    sh: Tensor,
    dirs: Tensor,
    *,
    add_offset: bool = True,
    normalize_dirs: bool = True,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    eps: float = 1e-8,
) -> Tensor:
    """Closed-form degree-2 (l=0..2) raw e3nn spherical harmonics evaluation (9 bases).

    Args:
        sh: SH coefficients of shape ``[..., >=9, 3]``.
        dirs: Viewing direction vectors of shape ``[..., 3]`` broadcastable with ``sh.shape[:-2]``.
        add_offset: If True, adds the standard 3DGS ``+ 0.5`` DC offset.
        normalize_dirs: If True, unit-normalizes ``dirs`` before evaluating the basis.
        clamp_min: Optional lower clamp on output RGB.
        clamp_max: Optional upper clamp on output RGB.
        eps: Normalization epsilon.

    Returns:
        Evaluated RGB tensor of shape ``[..., 3]``.
    """
    if sh.ndim < 2 or sh.shape[-1] != 3 or sh.shape[-2] < 9:
        raise ValueError(f"Expected sh with shape [..., >=9, 3], got {tuple(sh.shape)}")
    if dirs.ndim < 1 or dirs.shape[-1] != 3:
        raise ValueError(f"Expected dirs with shape [..., 3], got {tuple(dirs.shape)}")

    out_dtype = torch.promote_types(sh.dtype, dirs.dtype)
    compute_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype

    with torch.cuda.amp.autocast(enabled=False):
        sh9 = sh[..., :9, :].to(dtype=compute_dtype)
        d = dirs.to(device=sh.device, dtype=compute_dtype)
        if normalize_dirs:
            d = _safe_normalize(d, eps=eps)

        basis = _eval_sh_basis_deg2(d)  # [..., 9]
        rgb = torch.matmul(basis.unsqueeze(-2), sh9).squeeze(-2)

        if add_offset:
            rgb = rgb + 0.5
        if clamp_min is not None or clamp_max is not None:
            rgb = rgb.clamp(min=clamp_min, max=clamp_max)

    return rgb.to(dtype=out_dtype)


def _eval_sh_basis_deg3(dirs: Tensor) -> Tensor:
    """Evaluate closed-form raw e3nn real SH basis for l=0..3 (16 components).

    Args:
        dirs: Unit direction vectors ``[..., 3]`` (x, y, z).

    Returns:
        Basis tensor ``[..., 16]`` matching
        ``e3nn.o3.spherical_harmonics([0, 1, 2, 3], dirs, normalize=True, normalization="integral")``.
    """
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    yz = y * z
    zx = z * x

    c0 = torch.full_like(x, SH_C0)

    # l = 1
    b1 = SH_C1 * x
    b2 = SH_C1 * y
    b3 = SH_C1 * z

    # l = 2
    b4 = SH_C2_0 * zx
    b5 = SH_C2_1 * xy
    b6 = SH_C2_2 * (2.0 * yy - xx - zz)
    b7 = SH_C2_3 * yz
    b8 = SH_C2_4 * (zz - xx)

    # l = 3 (b14 = SH_C3_5 * y * (zz - xx) fixes pano_gaussian/cuda_rasterizer/forward.cu:59)
    b9 = SH_C3_0 * x * (3.0 * zz - xx)
    b10 = SH_C3_1 * xy * z
    b11 = SH_C3_2 * x * (4.0 * yy - xx - zz)
    b12 = SH_C3_3 * y * (2.0 * yy - 3.0 * xx - 3.0 * zz)
    b13 = SH_C3_4 * z * (4.0 * yy - xx - zz)
    b14 = SH_C3_5 * y * (zz - xx)
    b15 = SH_C3_6 * z * (zz - 3.0 * xx)

    return torch.stack(
        (c0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15),
        dim=-1,
    )


def eval_sh_deg3(
    sh: Tensor,
    dirs: Tensor,
    *,
    add_offset: bool = True,
    normalize_dirs: bool = True,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    eps: float = 1e-8,
) -> Tensor:
    """Closed-form degree-3 (l=0..3) raw e3nn spherical harmonics evaluation.

    Args:
        sh: SH coefficients of shape ``[..., >=16, 3]``.
        dirs: Viewing direction vectors of shape ``[..., 3]`` broadcastable with ``sh.shape[:-2]``.
        add_offset: If True, adds the standard 3DGS ``+ 0.5`` DC offset.
        normalize_dirs: If True, unit-normalizes ``dirs`` before evaluating the basis.
        clamp_min: Optional lower clamp on output RGB.
        clamp_max: Optional upper clamp on output RGB.
        eps: Normalization epsilon.

    Returns:
        Evaluated RGB tensor of shape ``[..., 3]``.
    """
    if sh.ndim < 2 or sh.shape[-1] != 3 or sh.shape[-2] < 16:
        raise ValueError(f"Expected sh with shape [..., >=16, 3], got {tuple(sh.shape)}")
    if dirs.ndim < 1 or dirs.shape[-1] != 3:
        raise ValueError(f"Expected dirs with shape [..., 3], got {tuple(dirs.shape)}")

    out_dtype = torch.promote_types(sh.dtype, dirs.dtype)
    compute_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype

    with torch.cuda.amp.autocast(enabled=False):
        sh16 = sh[..., :16, :].to(dtype=compute_dtype)
        d = dirs.to(device=sh.device, dtype=compute_dtype)
        if normalize_dirs:
            d = _safe_normalize(d, eps=eps)

        basis = _eval_sh_basis_deg3(d)  # [..., 16]
        rgb = torch.matmul(basis.unsqueeze(-2), sh16).squeeze(-2)

        if add_offset:
            rgb = rgb + 0.5
        if clamp_min is not None or clamp_max is not None:
            rgb = rgb.clamp(min=clamp_min, max=clamp_max)

    return rgb.to(dtype=out_dtype)


def _quat_to_rotmat_wxyz(quaternions_wxyz: Tensor, eps: float = 1e-8) -> Tensor:
    """Convert ``(w, x, y, z)`` quaternions ``[..., 4]`` to rotation matrices ``[..., 3, 3]``.

    Pure PyTorch, strictly preserving ``quaternions_wxyz.device`` and ``dtype``.
    """
    if quaternions_wxyz.shape[-1] != 4:
        raise ValueError(f"Expected quaternions_wxyz[..., 4], got {tuple(quaternions_wxyz.shape)}")
    r, i, j, k = torch.unbind(quaternions_wxyz, dim=-1)
    two_s = 2.0 / ((quaternions_wxyz * quaternions_wxyz).sum(dim=-1) + eps)

    r00 = 1.0 - two_s * (j * j + k * k)
    r01 = two_s * (i * j - k * r)
    r02 = two_s * (i * k + j * r)
    r10 = two_s * (i * j + k * r)
    r11 = 1.0 - two_s * (i * i + k * k)
    r12 = two_s * (j * k - i * r)
    r20 = two_s * (i * k - j * r)
    r21 = two_s * (j * k + i * r)
    r22 = 1.0 - two_s * (i * i + j * j)

    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


quaternion_wxyz_to_matrix = _quat_to_rotmat_wxyz


def _broadcast_rot_to_scales(c2w_R: Tensor, scales: Tensor) -> Tensor:
    """Broadcast ``c2w_R [..., 3, 3]`` to match ``scales [..., 3]`` leading batch dimensions."""
    if c2w_R.ndim < 2 or c2w_R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected c2w_R[..., 3, 3], got {tuple(c2w_R.shape)}")
    rot = c2w_R.to(device=scales.device, dtype=scales.dtype)
    lead = scales.shape[:-1]
    rot_lead = rot.shape[:-2]
    if len(rot_lead) > len(lead):
        raise ValueError(
            f"c2w_R leading dims {rot_lead} exceed scales leading dims {lead}"
        )
    if len(rot_lead) < len(lead):
        if rot_lead == lead[: len(rot_lead)]:
            n_insert = len(lead) - len(rot_lead)
            return rot.reshape(*rot_lead, *([1] * n_insert), 3, 3)
        raise ValueError(
            f"c2w_R leading dims {rot_lead} do not match prefix of scales leading dims {lead}"
        )
    if any(r != l and r != 1 for r, l in zip(rot_lead, lead)):
        raise ValueError(
            f"c2w_R leading dims {rot_lead} are not broadcast-compatible with scales leading dims {lead}"
        )
    return rot


def build_covariance_world_from_rotmat(
    scales: Tensor,
    r_local: Tensor,
    c2w_R: Optional[Tensor] = None,
) -> Tensor:
    """Compute upper-triangular world-space cov6 ``[xx, xy, xz, yy, yz, zz]`` from ``r_local`` and ``scales``."""
    if scales.shape[-1] != 3:
        raise ValueError(f"Expected scales[..., 3], got {tuple(scales.shape)}")
    if r_local.ndim < 2 or r_local.shape[-2:] != (3, 3):
        raise ValueError(f"Expected r_local[..., 3, 3], got {tuple(r_local.shape)}")

    out_dtype = scales.dtype
    compute_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    with torch.cuda.amp.autocast(enabled=False):
        sc = scales.to(dtype=compute_dtype)
        rc = r_local.to(device=sc.device, dtype=compute_dtype)
        if c2w_R is not None:
            rot = _broadcast_rot_to_scales(c2w_R, sc)
            r_world = torch.matmul(rot, rc)
        else:
            r_world = rc

        # M = R_world @ diag(scales), Sigma_world = M @ M^T.
        m = r_world * sc.unsqueeze(-2)
        m0 = m[..., 0, :]
        m1 = m[..., 1, :]
        m2 = m[..., 2, :]

        xx = (m0 * m0).sum(dim=-1)
        xy = (m0 * m1).sum(dim=-1)
        xz = (m0 * m2).sum(dim=-1)
        yy = (m1 * m1).sum(dim=-1)
        yz = (m1 * m2).sum(dim=-1)
        zz = (m2 * m2).sum(dim=-1)
        cov6 = torch.stack((xx, xy, xz, yy, yz, zz), dim=-1)
    return cov6.to(dtype=out_dtype)


def build_covariance_world_wxyz(
    scales: Tensor,
    rots_wxyz: Tensor,
    c2w_R: Optional[Tensor] = None,
    *,
    R_tangent: Optional[Tensor] = None,
    eps: float = 1e-8,
) -> Tensor:
    """Build world-space 3D Gaussian covariance upper-triangle ``[xx, xy, xz, yy, yz, zz]`` from ``wxyz`` rotations.

    When ``R_tangent`` (e.g. ``R_sph`` spherical tangent frame) is provided, composes:
        ``R_local = R_tangent @ R_quat(rots_wxyz)``
        ``R_world = c2w_R @ R_local`` (if ``c2w_R`` is given, else ``R_local``)
        ``Sigma_world = R_world @ diag(scales^2) @ R_world^T``

    Strictly uses ``scales.device`` and ``scales.dtype`` (CPU and CUDA safe).
    """
    if scales.shape[-1] != 3:
        raise ValueError(f"Expected scales[..., 3], got {tuple(scales.shape)}")

    out_dtype = scales.dtype
    compute_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    with torch.cuda.amp.autocast(enabled=False):
        sc = scales.to(dtype=compute_dtype)
        r_quat = _quat_to_rotmat_wxyz(rots_wxyz.to(device=sc.device, dtype=compute_dtype), eps=eps)
        if R_tangent is not None:
            r_tan = R_tangent.to(device=sc.device, dtype=compute_dtype)
            r_local = torch.matmul(r_tan, r_quat)
        else:
            r_local = r_quat
        cov6 = build_covariance_world_from_rotmat(sc, r_local, c2w_R)
    return cov6.to(dtype=out_dtype)


def build_sph_tangent_frames(
    H: int,
    W: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Precompute right-handed spherical tangent frames ``R_sph = [e_theta, e_phi, e_rho]``.

    Matches the pixel-center equirectangular ray convention of ``build_unit_rays_mid``:
        ``theta = 2 * pi * (j + 0.5) / W``
        ``phi   = pi * (i + 0.5) / H``  (0 = ceiling -y, pi = floor +y)
        ``e_rho   = [-sin(phi)*sin(theta), -cos(phi), -sin(phi)*cos(theta)]``
        ``e_theta = [-cos(theta), 0, sin(theta)]``
        ``e_phi   = [-cos(phi)*sin(theta), sin(phi), -cos(phi)*cos(theta)]``

    Satisfies ``e_theta x e_phi == +e_rho``, ``R_sph^T @ R_sph == I_3``, and ``det(R_sph) == +1``
    at every pixel, with column 0 along azimuth (``cell_theta``), column 1 along elevation
    (``cell_phi``), and column 2 along radial outward direction (``0.5 * cell_phi``).

    Returns:
        Tensor of shape ``[H * W, 3, 3]`` in SO(3).
    """
    u = (torch.arange(W, device=device, dtype=dtype) + 0.5) / float(W)
    v = (torch.arange(H, device=device, dtype=dtype) + 0.5) / float(H)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    theta = uu * (2.0 * math.pi)
    phi = vv * math.pi

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    sin_p = torch.sin(phi)
    cos_p = torch.cos(phi)

    e_theta = torch.stack((-cos_t, torch.zeros_like(cos_t), sin_t), dim=-1)
    e_phi = torch.stack((-cos_p * sin_t, sin_p, -cos_p * cos_t), dim=-1)
    e_rho = torch.stack((-sin_p * sin_t, -cos_p, -sin_p * cos_t), dim=-1)

    # Columns are [e_theta, e_phi, e_rho].
    return torch.stack((e_theta, e_phi, e_rho), dim=-1).reshape(H * W, 3, 3)
