"""Model classes; importing the package registers them in the MODELS registry."""

_OPTIONAL_LEGACY_DEPS = frozenset({"mmcv", "mmdet", "mmdet3d", "xformers"})


def _is_optional_dep_missing(exc: ModuleNotFoundError) -> bool:
    return (exc.name or "").split(".", 1)[0] in _OPTIONAL_LEGACY_DEPS


from .backbone import *
from . import vol_hero

try:
    from .pixel import *
except ModuleNotFoundError as exc:
    if not _is_optional_dep_missing(exc):
        raise

try:
    from .volume import *
except ModuleNotFoundError as exc:
    if not _is_optional_dep_missing(exc):
        raise

# CylinderSplat: pixel branch, volume branch, joint model, 360Loc model
try:
    from .omni_gs_cylinder_pixel import OmniGaussianCylinderPixel
except ModuleNotFoundError as exc:
    if not _is_optional_dep_missing(exc):
        raise

from .omni_gs_cylinder_volume import OmniGaussianCylinderVolume

try:
    from .omni_gs_cylinder_all import OmniGaussianCylinderAll
except ModuleNotFoundError as exc:
    if not _is_optional_dep_missing(exc):
        raise

from .omni_gs_cylinder_volume_360loc_pan2 import OmniGaussianCylinderVolume360LocPan2

# Kansas City: the pixel model with a UniFuse depth prior (omni_gs_160x320_VIGOR_cylinder_pixel_unifuse.py)
from .omni_gs_cylinder_pixel_unifuse import OmniGaussianCylinderPixelUniFuse

# CylinderSplat+: V-agnostic true cylindrical tri-plane + optional UniK3D prior & Pix-Lite
from .omni_gs_cyl_triplane import OmniGaussianCylTriPlane
