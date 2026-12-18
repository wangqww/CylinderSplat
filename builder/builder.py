"""Build a model from its config through the MODELS registry (mmdet3d with mmengine fallback)."""

from model import *  # noqa: F401,F403  (registers every model class)
from mmengine import build_from_cfg

_OPTIONAL_MMDET_DEPS = frozenset({"mmdet3d", "mmdet", "mmcv"})


def _is_optional_mmdet_missing(exc: ModuleNotFoundError) -> bool:
    return (exc.name or "").split(".", 1)[0] in _OPTIONAL_MMDET_DEPS


try:
    from mmdet3d.registry import MODELS
except ModuleNotFoundError as exc:
    if not _is_optional_mmdet_missing(exc):
        raise
    from mmengine.registry import MODELS


def build(model_config):
    net = build_from_cfg(model_config, MODELS)
    net.init_weights()
    return net
