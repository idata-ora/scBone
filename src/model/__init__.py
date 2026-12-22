"""Legacy import namespace, retained for existing checkpoint compatibility."""

from importlib import import_module

_EXPORTS = {
    "scBoneConfig": ".config",
    "scBoneTrainer": ".trainer",
    "scBoneDataModule": ".data",
    "scBoneLightningModule": ".model_lit",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
