"""Reconstruction and KL losses used by scBone."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.distributions as distributions
import torch.nn.functional as F


def _kl(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (
        distributions.kl_divergence(
            distributions.Normal(mu, sigma),
            distributions.Normal(torch.zeros_like(mu), torch.ones_like(sigma)),
        )
        .sum(dim=-1)
        .mean()
    )


def _mse_sum(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(prediction, target, reduction="none").sum(dim=-1).mean()


def sample_vae_loss(
    raw: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    output_res: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = _mse_sum(output_res, raw)
    kld = _kl(mu, sigma)
    return mse + beta * kld, mse, mse, kld


def feature_vae_loss(
    x_batch: torch.Tensor,
    x_recon_from_hidden: torch.Tensor,
    x_recon_from_latent: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    beta: float,
    gamma_: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = _mse_sum(x_recon_from_hidden, x_batch)
    mse = mse + gamma_ * _mse_sum(x_recon_from_latent, x_batch)
    kld = _kl(mu, sigma)
    return mse + beta * kld, mse, mse, kld


def joint_bonefm_loss(
    x_batch: torch.Tensor,
    x_out: torch.Tensor,
    x_recon_from_hidden: torch.Tensor,
    x_recon_from_latent: torch.Tensor,
    sample_mu: torch.Tensor,
    sample_sigma: torch.Tensor,
    feature_mu: torch.Tensor,
    feature_sigma: torch.Tensor,
    beta: float,
    gamma_: float,
    nonlinear_weight: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = _mse_sum(x_recon_from_hidden, x_batch)
    mse = mse + gamma_ * _mse_sum(x_recon_from_latent, x_batch)
    mse = mse + nonlinear_weight * _mse_sum(x_out, x_batch)
    kld = _kl(sample_mu, sample_sigma) + _kl(feature_mu, feature_sigma)
    return mse + beta * kld, mse, mse, kld
