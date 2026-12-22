"""scBone: knowledge-induced gene--cell representation learning."""

from importlib import import_module

__version__ = "0.1.0"
__all__ = ["scBoneConfig", "scBoneTrainer", "CellEncoder", "load_cell_encoder"]


def __getattr__(name):
    modules = {
        "scBoneConfig": "model.config",
        "scBoneTrainer": "model.trainer",
        "CellEncoder": "scbone.inference",
        "load_cell_encoder": "scbone.inference",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name]), name)
    globals()[name] = value
    return value
