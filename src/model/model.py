"""Neural network components used by scBone."""

from __future__ import annotations

import copy
from typing import Sequence

import torch
import torch.distributions as distributions
import torch.nn as nn


def FCNN(
    layers: Sequence[int],
    batchnorm: bool = False,
    layernorm: bool = True,
    activation: nn.Module | None = None,
    dropout_rate: float = 0.0,
) -> nn.Sequential:
    """Build a fully connected stack while preserving legacy parameter names."""
    if len(layers) < 2:
        raise ValueError("FCNN requires at least an input and output dimension")
    activation = activation or nn.LeakyReLU()
    modules: list[nn.Module] = []
    for input_dim, output_dim in zip(layers[:-1], layers[1:]):
        modules.append(nn.Linear(input_dim, output_dim))
        if batchnorm:
            modules.append(nn.BatchNorm1d(output_dim))
        if layernorm:
            modules.append(nn.LayerNorm(output_dim, elementwise_affine=False))
        modules.append(copy.deepcopy(activation))
        if dropout_rate > 0:
            modules.append(nn.Dropout(dropout_rate))
    return nn.Sequential(*modules)


class RNA_ENCODER(nn.Module):
    """Variational encoder for expression and non-batch covariates."""

    def __init__(
        self,
        feature_dim: int,
        cov: int,
        hidden_dim: Sequence[int],
        latent_dim: int,
        batchnorm: bool = True,
        layernorm: bool = True,
        activation: nn.Module | None = None,
        dropout_rate: float = 0.0,
        var_eps: float = 0.0,
    ):
        super().__init__()
        if not hidden_dim:
            raise ValueError("hidden_dim cannot be empty")
        self.var_eps = float(var_eps)
        self.cov = int(cov)
        self.enc_hidden = FCNN(
            [feature_dim + cov, *hidden_dim],
            batchnorm=batchnorm,
            layernorm=layernorm,
            activation=activation,
            dropout_rate=dropout_rate,
        )
        self.latent_mu = nn.Linear(hidden_dim[-1], latent_dim)
        self.latent_sigma = nn.Linear(hidden_dim[-1], latent_dim)

    @staticmethod
    def reparameterize(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return distributions.Normal(mu, sigma).rsample()

    def bottleneck(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.latent_mu(encoded)
        log_variance = self.latent_sigma(encoded).clamp(min=-20.0, max=20.0)
        sigma = (log_variance.exp() + self.var_eps).sqrt()
        return mu, sigma

    def forward(
        self, x: torch.Tensor, covariates: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cov:
            if covariates is None or covariates.shape[1] != self.cov:
                raise ValueError(f"Expected {self.cov} covariates")
            x = torch.cat([x, covariates], dim=1)
        encoded = self.enc_hidden(x)
        mu, sigma = self.bottleneck(encoded)
        return mu, sigma, self.reparameterize(mu, sigma)


class RNA_DECODER(nn.Module):
    """Variational decoder with an optional learned batch embedding."""

    def __init__(
        self,
        cov: int,
        hidden_dim: Sequence[int],
        latent_dim: int,
        batchnorm: bool = True,
        layernorm: bool = True,
        activation: nn.Module | None = None,
        dropout_rate: float = 0.0,
        output_layer: bool = True,
        feature_dim: int | None = None,
        n_batches: int = 0,
        batch_emb_dim: int = 16,
    ):
        super().__init__()
        if not hidden_dim:
            raise ValueError("hidden_dim cannot be empty")
        if output_layer and feature_dim is None:
            raise ValueError("feature_dim is required when output_layer=True")

        decoder_dims = list(reversed(hidden_dim))
        self.cov = int(cov)
        self.output_layer = bool(output_layer)
        self.n_batches = int(n_batches)
        self.batch_emb_dim = int(batch_emb_dim) if n_batches > 0 else 0
        self.batch_emb = nn.Embedding(n_batches, batch_emb_dim) if n_batches > 0 else None
        input_dim = latent_dim + cov + self.batch_emb_dim
        if len(decoder_dims) == 1:
            self.dec_hidden = nn.Linear(input_dim, decoder_dims[0])
        else:
            self.dec_hidden = nn.Sequential(
                FCNN(
                    [input_dim, *decoder_dims[:-1]],
                    batchnorm=batchnorm,
                    layernorm=layernorm,
                    activation=activation,
                    dropout_rate=dropout_rate,
                ),
                nn.Linear(decoder_dims[-2], decoder_dims[-1]),
            )

        final_modules: list[nn.Module] = []
        if batchnorm:
            final_modules.append(nn.BatchNorm1d(decoder_dims[-1]))
        if dropout_rate > 0:
            final_modules.append(nn.Dropout(dropout_rate))
        self.final_layer = nn.Sequential(*final_modules)
        self.output_mean = nn.Linear(decoder_dims[-1], feature_dim) if output_layer else None

    def reconstruct_mean(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.output_mean is None:
            raise RuntimeError("This decoder has no output layer")
        return self.output_mean(hidden)

    def forward(
        self,
        z: torch.Tensor,
        covariates: torch.Tensor | None,
        batch_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = [z]
        if self.cov:
            if covariates is None or covariates.shape[1] != self.cov:
                raise ValueError(f"Expected {self.cov} covariates")
            inputs.append(covariates)
        if self.batch_emb is not None:
            if batch_idx is None:
                raise ValueError("batch_idx is required when batch embeddings are enabled")
            inputs.append(self.batch_emb(batch_idx.long()))
        hidden = self.dec_hidden(torch.cat(inputs, dim=1))
        output_hidden = self.final_layer(hidden)
        output = self.output_mean(output_hidden) if self.output_mean is not None else None
        return hidden, output


def fuse_latents(
    mu_list: Sequence[torch.Tensor],
    sigma_list: Sequence[torch.Tensor],
    fuse: str = "average",
) -> tuple[torch.Tensor, torch.Tensor]:
    if not mu_list or len(mu_list) != len(sigma_list):
        raise ValueError("mu_list and sigma_list must be non-empty and have equal length")
    if fuse == "average":
        return torch.stack(list(mu_list)).mean(0), torch.stack(list(sigma_list)).mean(0)
    if fuse == "MoE":
        stacked_mu = torch.stack(list(mu_list))
        stacked_variance = torch.stack([sigma.square() for sigma in sigma_list])
        mu = stacked_mu.mean(0)
        variance = (stacked_variance + stacked_mu.square()).mean(0) - mu.square()
        return mu, variance.clamp_min(1e-8).sqrt()
    if fuse == "PoE":
        variances = [sigma.square().clamp_min(1e-8) for sigma in sigma_list]
        precisions = [variance.reciprocal() for variance in variances]
        precision = torch.stack(precisions).sum(0)
        mu = (
            torch.stack([item * weight for item, weight in zip(mu_list, precisions)]).sum(0)
            / precision
        )
        return mu, precision.reciprocal().sqrt()
    raise ValueError("fuse must be one of: average, MoE, PoE")


class MultiModalFeatureEncoder(nn.Module):
    """Encode and fuse multiple static gene-embedding modalities."""

    def __init__(
        self,
        feature_dims: Sequence[int],
        hidden_dims: Sequence[int] | Sequence[Sequence[int]],
        latent_dim: int,
        fuse: str = "MoE",
        batchnorm: bool = True,
        layernorm: bool = True,
        activation: nn.Module | None = None,
        dropout_rate: float = 0.0,
        var_eps: float = 0.0,
    ):
        super().__init__()
        if not feature_dims:
            raise ValueError("feature_dims cannot be empty")
        if hidden_dims and isinstance(hidden_dims[0], (list, tuple)):  # type: ignore[index]
            per_modality = list(hidden_dims)  # type: ignore[arg-type]
            if len(per_modality) != len(feature_dims):
                raise ValueError("One hidden-dimension sequence is required per modality")
        else:
            per_modality = [list(hidden_dims)] * len(feature_dims)  # type: ignore[arg-type]
        self.fuse = fuse
        self.encoders = nn.ModuleList(
            [
                RNA_ENCODER(
                    feature_dim=feature_dim,
                    cov=0,
                    hidden_dim=hidden,
                    latent_dim=latent_dim,
                    batchnorm=batchnorm,
                    layernorm=layernorm,
                    activation=copy.deepcopy(activation),
                    dropout_rate=dropout_rate,
                    var_eps=var_eps,
                )
                for feature_dim, hidden in zip(feature_dims, per_modality)
            ]
        )

    def forward(
        self,
        x_list: Sequence[torch.Tensor],
        c_list: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del c_list
        if len(x_list) != len(self.encoders):
            raise ValueError("Input modality count does not match encoder count")
        outputs = [encoder(x, None) for encoder, x in zip(self.encoders, x_list)]
        mu, sigma = fuse_latents(
            [output[0] for output in outputs],
            [output[1] for output in outputs],
            self.fuse,
        )
        return mu, sigma, distributions.Normal(mu, sigma).rsample()
