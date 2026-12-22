"""Projection head from the scBone latent space to a teacher space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.nn.init import trunc_normal_


class StudentProjector(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 512,
        bottleneck_dim: int = 256,
        nlayers: int = 2,
        use_bn: bool = False,
        use_ln: bool = True,
        normalize_output: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        if nlayers < 1:
            raise ValueError("nlayers must be at least 1")
        self.normalize_output = normalize_output
        self.mlp = self._build_mlp(
            nlayers,
            in_dim,
            hidden_dim,
            bottleneck_dim,
            use_bn,
            use_ln,
            bias,
        )
        self.last = nn.Linear(bottleneck_dim, out_dim, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _build_mlp(
        nlayers: int,
        in_dim: int,
        hidden_dim: int,
        bottleneck_dim: int,
        use_bn: bool,
        use_ln: bool,
        bias: bool,
    ) -> nn.Module:
        if nlayers == 1:
            return nn.Linear(in_dim, bottleneck_dim, bias=bias)
        layers: list[nn.Module] = []
        dimensions = [in_dim, *([hidden_dim] * (nlayers - 1)), bottleneck_dim]
        for index, (input_dim, output_dim) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            layers.append(nn.Linear(input_dim, output_dim, bias=bias))
            if index == len(dimensions) - 2:
                continue
            if use_bn:
                layers.append(nn.BatchNorm1d(output_dim))
            if use_ln:
                layers.append(nn.LayerNorm(output_dim))
            layers.append(nn.GELU())
        return nn.Sequential(*layers)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        bottleneck = functional.normalize(self.mlp(latent), dim=-1)
        output = self.last(bottleneck)
        return functional.normalize(output, dim=-1) if self.normalize_output else output
