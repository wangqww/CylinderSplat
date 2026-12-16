"""CPU unit tests for DatasetMP3D.convert_poses across all four MP3D dataloaders.

Explicitly tests BOTH pose conventions without requiring any on-disk MP3D/Replica/Residential datasets:
1. `fix_opengl_pose=False` (original CylinderSplat formula, default for legacy MP3D loaders):
   - Preserves `c2w[:, :3, :3] = rots`, `c2w[:, :3, 3] = -trans`, bottom row `[0, 0, 0, 1]`, CPU float32
     for both identity and random SO(3) rotations.
2. `fix_opengl_pose=True` (CylinderSplat+ OpenGL-to-OpenCV camera-frame conjugation `c2c @ c2w_gl @ c2c`):
   - Identity rotation with arbitrary 3D translation -> `[+tx, -ty, -tz]`, `R = I`, CPU float32
   - Identity rotation with Z-only translation `[0, 0, tz]` -> exact equality with `[0, 0, -tz]`
     (and exact agreement with `fix_opengl_pose=False` on M3D/Replica Z-only translations)
   - Random SO(3) rotations + 3D translations -> relative camera-frame pose `inv(c2w[j]) @ c2w[i]` matches
     PanSplat's `inv(c2w_pan[j]) @ c2w_pan[i]` (`c2w_pan = w2w @ c2w_gl @ c2c`) within `atol=1e-6`.
3. Default `fix_opengl_pose` isolation across loaders (`False` on the 3 original loaders, `True` on
   `mp3d_dataloader_single_512`), attribute fallback, and non-bool `ValueError` validation.
"""

import importlib
import inspect

import pytest

torch = pytest.importorskip("torch")

MP3D_LOADER_SPECS = [
    ("data.mp3d_dataloader_double_256", False),
    ("data.mp3d_dataloader_single_256", False),
    ("data.mp3d_dataloader_double_512", False),
    ("data.mp3d_dataloader_single_512", True),
]
MP3D_LOADER_MODULES = [mod for mod, _ in MP3D_LOADER_SPECS]

C2C = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32))
# PanSplat world-to-world transform (OpenGL Y-up to Z-up); relative camera poses cancel any invertible w2w.
PANSPLAT_W2W = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=torch.float32,
)


def _import_loader(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        pytest.skip(f"loader not importable: {e}")


def _new_dataset_without_disk(module_name):
    module = _import_loader(module_name)
    return module.DatasetMP3D.__new__(module.DatasetMP3D)


def _random_so3_batch(n, seed=1111):
    """Sample n proper rotation matrices in SO(3) deterministically on CPU (float32)."""
    gen = torch.Generator().manual_seed(seed)
    mats = torch.randn(n, 3, 3, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mats)
    diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = det < 0
    if flip.any():
        q = q.clone()
        q[flip, :, 0] *= -1.0
    return q


@pytest.mark.parametrize("module_name,expected_default", MP3D_LOADER_SPECS)
def test_default_fix_opengl_pose_and_validation(module_name, expected_default):
    mod = _import_loader(module_name)
    init_sig = inspect.signature(mod.DatasetMP3D.__init__).parameters
    factory_sig = inspect.signature(mod.load_MP3D_data).parameters
    assert init_sig["fix_opengl_pose"].default is expected_default
    assert factory_sig["fix_opengl_pose"].default is expected_default

    ds = mod.DatasetMP3D.__new__(mod.DatasetMP3D)
    trans = torch.tensor([[0.5, -0.25, 1.0]], dtype=torch.float32)
    rots = torch.eye(3, dtype=torch.float32).unsqueeze(0)

    # Without setting ds.fix_opengl_pose, convert_poses falls back to the loader's default
    c2w_default = ds.convert_poses(trans, rots)
    c2w_explicit = ds.convert_poses(trans, rots, fix_opengl_pose=expected_default)
    assert torch.equal(c2w_default, c2w_explicit)

    # Setting ds.fix_opengl_pose controls default behavior when fix_opengl_pose arg is omitted
    for flag in (False, True):
        ds.fix_opengl_pose = flag
        assert torch.equal(
            ds.convert_poses(trans, rots),
            ds.convert_poses(trans, rots, fix_opengl_pose=flag),
        )

    # Non-bool fix_opengl_pose must raise ValueError
    for bad in (0, 1, "true", "false"):
        with pytest.raises(ValueError, match="fix_opengl_pose"):
            ds.convert_poses(trans, rots, fix_opengl_pose=bad)


@pytest.mark.parametrize("module_name", MP3D_LOADER_MODULES)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float64])
def test_convert_poses_legacy_false_preserves_original_neg_trans(module_name, input_dtype):
    """fix_opengl_pose=False preserves original CylinderSplat: c2w[:, :3, :3] = rots, c2w[:, :3, 3] = -trans."""
    ds = _new_dataset_without_disk(module_name)
    trans = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.35, -1.25, 2.5],
            [-0.8, 0.4, -0.6],
            [1.5, 2.25, 3.75],
        ],
        dtype=input_dtype,
    )
    rots_id = torch.eye(3, dtype=input_dtype).unsqueeze(0).repeat(len(trans), 1, 1)
    c2w_id = ds.convert_poses(trans, rots_id, fix_opengl_pose=False)

    assert c2w_id.shape == (len(trans), 4, 4)
    assert c2w_id.dtype == torch.float32
    assert c2w_id.device.type == "cpu"
    expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).unsqueeze(0).repeat(len(trans), 1)
    assert torch.equal(c2w_id[:, :3, :3], rots_id.to(torch.float32))
    assert torch.equal(c2w_id[:, :3, 3], (-trans).to(torch.float32))
    assert torch.equal(c2w_id[:, 3, :], expected_bottom)

    # Also verify arbitrary SO(3) rotations preserve exact original R and -trans
    rots_rand = _random_so3_batch(len(trans), seed=2026).to(input_dtype)
    c2w_rand = ds.convert_poses(trans, rots_rand, fix_opengl_pose=False)
    assert c2w_rand.dtype == torch.float32
    assert torch.equal(c2w_rand[:, :3, :3], rots_rand.to(torch.float32))
    assert torch.equal(c2w_rand[:, :3, 3], (-trans).to(torch.float32))
    assert torch.equal(c2w_rand[:, 3, :], expected_bottom)


@pytest.mark.parametrize("module_name", MP3D_LOADER_MODULES)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float64])
def test_convert_poses_fixed_true_identity_rot_arbitrary_translation(module_name, input_dtype):
    """fix_opengl_pose=True maps identity-rot translation [tx, ty, tz] -> [+tx, -ty, -tz] via c2c @ c2w @ c2c."""
    ds = _new_dataset_without_disk(module_name)
    trans = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.35, -1.25, 2.5],
            [-0.8, 0.4, -0.6],
            [1.5, 2.25, 3.75],
        ],
        dtype=input_dtype,
    )
    rots = torch.eye(3, dtype=input_dtype).unsqueeze(0).repeat(len(trans), 1, 1)

    c2w = ds.convert_poses(trans, rots, fix_opengl_pose=True)

    assert c2w.shape == (len(trans), 4, 4)
    assert c2w.dtype == torch.float32
    assert c2w.device.type == "cpu"

    expected_t = torch.stack([trans[:, 0], -trans[:, 1], -trans[:, 2]], dim=-1).to(torch.float32)
    expected_r = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(len(trans), 1, 1)
    expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).unsqueeze(0).repeat(len(trans), 1)

    assert torch.equal(c2w[:, :3, 3], expected_t)
    assert torch.equal(c2w[:, :3, :3], expected_r)
    assert torch.equal(c2w[:, 3, :], expected_bottom)

    # Non-zero X translation explicitly differs in sign between fix_opengl_pose=False (-tx) and True (+tx)
    c2w_legacy = ds.convert_poses(trans, rots, fix_opengl_pose=False)
    assert torch.equal(c2w[1:, 0, 3], -c2w_legacy[1:, 0, 3])
    assert torch.equal(c2w[:, 1:, 3], c2w_legacy[:, 1:, 3])


@pytest.mark.parametrize("module_name", MP3D_LOADER_MODULES)
def test_convert_poses_z_only_translation_matches_m3d_replica_invariance(module_name):
    ds = _new_dataset_without_disk(module_name)
    tz = torch.tensor([0.0, 0.1, -0.25, 0.5, -0.75, 1.0], dtype=torch.float64)
    zeros = torch.zeros_like(tz)
    trans = torch.stack([zeros, zeros, tz], dim=-1)
    rots = torch.eye(3, dtype=torch.float64).unsqueeze(0).repeat(len(tz), 1, 1)

    c2w_fixed = ds.convert_poses(trans, rots, fix_opengl_pose=True)
    c2w_legacy = ds.convert_poses(trans, rots, fix_opengl_pose=False)

    assert c2w_fixed.dtype == torch.float32 and c2w_legacy.dtype == torch.float32
    expected_t = torch.stack([zeros, zeros, -tz], dim=-1).to(torch.float32)
    expected_r = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(len(tz), 1, 1)

    # Exact equality with [0, 0, -tz] and R = I (M3D/Replica axis-aligned Z translation invariance)
    assert torch.equal(c2w_fixed[:, :3, 3], expected_t)
    assert torch.equal(c2w_fixed[:, :3, :3], expected_r)
    assert torch.equal(c2w_fixed, c2w_legacy)


@pytest.mark.parametrize("module_name", MP3D_LOADER_MODULES)
def test_convert_poses_fixed_true_random_so3_matches_pansplat_relative_poses(module_name):
    ds = _new_dataset_without_disk(module_name)
    n = 6
    gen = torch.Generator().manual_seed(1111)
    rots = _random_so3_batch(n, seed=1111)
    trans = (torch.rand(n, 3, generator=gen, dtype=torch.float32) - 0.5) * 4.0

    # Verify generated rotations are proper SO(3).
    eye3 = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    assert torch.allclose(rots.transpose(-1, -2) @ rots, eye3, atol=1e-6)
    assert torch.allclose(torch.linalg.det(rots), torch.ones(n, dtype=torch.float32), atol=1e-6)

    c2w = ds.convert_poses(trans, rots, fix_opengl_pose=True)
    assert c2w.shape == (n, 4, 4)
    assert c2w.dtype == torch.float32
    assert c2w.device.type == "cpu"

    # Output rotations remain proper SO(3) and bottom row stays [0, 0, 0, 1].
    assert torch.allclose(c2w[:, :3, :3].transpose(-1, -2) @ c2w[:, :3, :3], eye3, atol=1e-6)
    assert torch.allclose(torch.linalg.det(c2w[:, :3, :3]), torch.ones(n, dtype=torch.float32), atol=1e-6)
    assert torch.equal(c2w[:, 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).repeat(n, 1))

    # Build OpenGL c2w and PanSplat's c2w_pan = w2w @ c2w_gl @ c2c.
    c2w_gl = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    c2w_gl[:, :3, :3] = rots
    c2w_gl[:, :3, 3] = trans
    c2w_pan = PANSPLAT_W2W @ c2w_gl @ C2C

    for i in range(n):
        for j in range(n):
            rel_ours = torch.linalg.inv(c2w[j]) @ c2w[i]
            rel_pan = torch.linalg.inv(c2w_pan[j]) @ c2w_pan[i]
            assert torch.allclose(rel_ours, rel_pan, atol=1e-6), (i, j, (rel_ours - rel_pan).abs().max().item())

    # Confirm legacy fix_opengl_pose=False produces a strictly different pose on general SO(3) + 3D trans
    c2w_legacy = ds.convert_poses(trans, rots, fix_opengl_pose=False)
    assert not torch.allclose(c2w, c2w_legacy, atol=1e-3)
