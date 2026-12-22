"""Checkpoint loading shared by inference and training entry points."""

from collections.abc import Mapping


def load_checkpoint(path, *, trusted=False):
    """Read tensor-only checkpoints by default; legacy pickle needs explicit opt-in."""
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=not trusted)
    except (FileNotFoundError, PermissionError):
        raise
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint loading failed. For a legacy checkpoint from a trusted source, "
            "explicitly enable trusted checkpoint loading. " + str(exc)
        ) from exc
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a checkpoint dictionary")
    return checkpoint
