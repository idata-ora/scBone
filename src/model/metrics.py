"""Memory-bounded reconstruction metrics."""

from __future__ import annotations

import torch
from torchmetrics.functional import pearson_corrcoef, spearman_corrcoef


def _prepare(
    prediction: torch.Tensor,
    target: torch.Tensor,
    max_elements: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction = prediction.detach().reshape(-1).float()
    target = target.detach().reshape(-1).float()
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must contain the same number of elements")
    finite = torch.isfinite(prediction) & torch.isfinite(target)
    prediction = prediction[finite]
    target = target[finite]
    if max_elements and prediction.numel() > max_elements:
        indices = torch.linspace(
            0,
            prediction.numel() - 1,
            steps=max_elements,
            device=prediction.device,
        ).long()
        prediction = prediction[indices]
        target = target[indices]
    return prediction, target


def _valid(values: torch.Tensor) -> bool:
    return values.numel() >= 2 and bool(values.var(unbiased=False) > 0)


def pearson_reconstruction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    max_elements: int | None = None,
) -> torch.Tensor:
    prediction, target = _prepare(prediction, target, max_elements)
    if not _valid(prediction) or not _valid(target):
        return prediction.new_zeros(())
    value = pearson_corrcoef(prediction, target)
    return torch.nan_to_num(value)


def spearman_reconstruction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    max_elements: int | None = None,
) -> torch.Tensor:
    prediction, target = _prepare(prediction, target, max_elements)
    if not _valid(prediction) or not _valid(target):
        return prediction.new_zeros(())
    value = spearman_corrcoef(prediction, target)
    return torch.nan_to_num(value)
