"""Cell-embedding distillation losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class CellDistillLoss(nn.Module):
    def __init__(self, loss_type: str = "cosine", alpha: float = 0.5):
        super().__init__()
        if loss_type not in {"cosine", "mse", "combined"}:
            raise ValueError("loss_type must be cosine, mse or combined")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.loss_type = loss_type
        self.alpha = alpha

    @staticmethod
    def _check(student: torch.Tensor, teacher: torch.Tensor) -> None:
        if student.shape != teacher.shape:
            raise ValueError(
                f"Student and teacher shapes differ: {student.shape} versus {teacher.shape}"
            )

    @staticmethod
    def _cosine(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return (1.0 - functional.cosine_similarity(student, teacher, dim=-1)).mean()

    @staticmethod
    def _mse(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return functional.mse_loss(
            functional.normalize(student, dim=-1),
            functional.normalize(teacher, dim=-1),
        )

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        self._check(student, teacher)
        if self.loss_type == "cosine":
            return self._cosine(student, teacher)
        if self.loss_type == "mse":
            return self._mse(student, teacher)
        return self.alpha * self._cosine(student, teacher) + (1.0 - self.alpha) * self._mse(
            student, teacher
        )


class DualDistillationLoss(nn.Module):
    """Compatibility wrapper for the historical two-value return interface."""

    def __init__(
        self,
        lambda_cell: float = 1.0,
        loss_type: str = "cosine",
        temperature: float = 1.0,
        alpha: float = 0.5,
        teacher_dim: int = 0,
        student_dim: int = 0,
        n_genes: int = 0,
    ):
        super().__init__()
        del teacher_dim, student_dim, n_genes
        if temperature != 1.0:
            raise ValueError("Temperature scaling is not defined for cosine regression. Use 1.0.")
        if lambda_cell < 0:
            raise ValueError("lambda_cell must be non-negative")
        self.lambda_cell = lambda_cell
        self.cell_loss = CellDistillLoss(loss_type=loss_type, alpha=alpha)

    def forward(
        self, student: torch.Tensor, teacher: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cell_loss = self.cell_loss(student, teacher)
        return self.lambda_cell * cell_loss, cell_loss
