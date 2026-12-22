"""PyTorch Lightning module for scBone pretraining."""

from __future__ import annotations

import math
from typing import Any, Dict

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim

from .config import scBoneConfig
from .kd_head import StudentProjector
from .kd_loss import DualDistillationLoss
from .loss import feature_vae_loss, joint_bonefm_loss, sample_vae_loss
from .metrics import pearson_reconstruction, spearman_reconstruction
from .model import MultiModalFeatureEncoder, RNA_DECODER, RNA_ENCODER
from .utils import init_weights, r0_print


class scBoneLightningModule(pl.LightningModule):
    """Joint cell and gene variational model with teacher distillation."""

    def __init__(
        self,
        config: scBoneConfig,
        n_features: int,
        n_covariates: int,
        n_batches: int,
        total_samples: int,
        feature_input_embeddings: Dict[str, torch.Tensor] | None = None,
        covariate_encoding_state: Dict[str, Any] | None = None,
        batch_to_idx: Dict[str, int] | None = None,
        feature_only_phase: bool = False,
        gene_names: list[str] | None = None,
    ):
        super().__init__()
        if isinstance(config, dict):
            config = scBoneConfig(**config)
        self.save_hyperparameters(ignore=["feature_input_embeddings"])
        self.hparams["config"] = (
            config.model_dump() if hasattr(config, "model_dump") else config.dict()
        )
        self.config = config
        self.gene_names = list(gene_names or [])
        self.feature_only_phase = feature_only_phase
        self.n_features = int(n_features)
        self.n_covariates = int(n_covariates)
        self.n_batches = int(n_batches)
        self.total_samples = int(total_samples)
        self.batch_to_idx = dict(batch_to_idx or {})
        self.covariate_encoding_state = covariate_encoding_state

        m = config.model
        activation_class = getattr(nn, m.activation, None)
        if activation_class is None or not issubclass(activation_class, nn.Module):
            raise ValueError(f"Unknown torch activation: {m.activation}")
        activation = activation_class()

        self.sample_encoder = RNA_ENCODER(
            feature_dim=n_features,
            cov=n_covariates,
            hidden_dim=m.hidden_dims,
            latent_dim=m.latent_dim,
            batchnorm=m.batchnorm,
            layernorm=m.layernorm,
            activation=activation,
            dropout_rate=m.dropout_rate,
            var_eps=m.var_eps,
        )
        self.sample_decoder = RNA_DECODER(
            cov=n_covariates,
            hidden_dim=m.hidden_dims,
            latent_dim=m.latent_dim,
            batchnorm=m.batchnorm,
            layernorm=m.layernorm,
            activation=activation,
            dropout_rate=m.dropout_rate,
            feature_dim=n_features,
            n_batches=n_batches,
            batch_emb_dim=m.batch_emb_dim,
        )
        self.sample_encoder.apply(init_weights)
        self.sample_decoder.apply(init_weights)

        self.lambda_kd_fd = config.teacher.lambda_kd_fd
        self.lambda_kd_print = config.teacher.lambda_kd_print
        self._build_distillation_heads()

        self.feature_encoder: MultiModalFeatureEncoder | None = None
        self.feature_decoder: RNA_DECODER | None = None
        self._feature_buffer_names: list[str] = []
        self._feature_modality_names: list[str] = []
        self._build_feature_branch(feature_input_embeddings, activation)
        self.register_buffer("Xt", None, persistent=False)

    def _build_distillation_heads(self) -> None:
        latent_dim = self.config.model.latent_dim
        teacher = self.config.teacher
        if self.lambda_kd_fd > 0:
            self.scFoundation_distill_head = StudentProjector(
                in_dim=latent_dim,
                out_dim=teacher.dim_fd,
                hidden_dim=768,
                bottleneck_dim=384,
                nlayers=3,
                use_bn=False,
                use_ln=True,
            )
            self.distill_loss_fd = DualDistillationLoss(loss_type="cosine")
            r0_print(f"scFoundation distillation enabled (dimension={teacher.dim_fd})")
        if self.lambda_kd_print > 0:
            self.scPRINT2_distill_head = StudentProjector(
                in_dim=latent_dim,
                out_dim=teacher.dim_print,
                hidden_dim=768,
                bottleneck_dim=384,
                nlayers=3,
                use_bn=False,
                use_ln=True,
            )
            self.distill_loss_print = DualDistillationLoss(loss_type="cosine")
            r0_print(f"scPRINT-2 distillation enabled (dimension={teacher.dim_print})")

    def _build_feature_branch(
        self,
        feature_embeddings: Dict[str, torch.Tensor] | None,
        activation: nn.Module,
    ) -> None:
        if self.config.training.mode == "beta_vae":
            return
        if not feature_embeddings:
            raise ValueError(
                "Direct mode requires data.external_feature_embeddings. "
                "Transposed full-corpus expression is intentionally unsupported because "
                "the backed multi-file data module cannot materialize it safely."
            )

        feature_dims: list[int] = []
        for index, (name, embedding) in enumerate(feature_embeddings.items()):
            if embedding.ndim != 2 or embedding.shape[0] != self.n_features:
                raise ValueError(
                    f"Gene embedding '{name}' must have shape (n_features, dimension); "
                    f"received {tuple(embedding.shape)}"
                )
            buffer_name = f"_feature_input_{index}"
            self.register_buffer(buffer_name, embedding.float(), persistent=False)
            self._feature_buffer_names.append(buffer_name)
            self._feature_modality_names.append(name)
            feature_dims.append(int(embedding.shape[1]))

        hidden_dims = self.config.model.hidden_dims
        per_modality_hidden = [
            [512, 256, 128] if dimension <= 128 else hidden_dims for dimension in feature_dims
        ]
        m = self.config.model
        self.feature_encoder = MultiModalFeatureEncoder(
            feature_dims=feature_dims,
            hidden_dims=per_modality_hidden,
            latent_dim=m.latent_dim,
            fuse=m.fusion_method,
            batchnorm=m.batchnorm,
            layernorm=m.layernorm,
            activation=activation,
            dropout_rate=m.dropout_rate,
            var_eps=m.var_eps,
        )
        self.feature_decoder = RNA_DECODER(
            cov=0,
            hidden_dim=m.hidden_dims,
            latent_dim=m.latent_dim,
            batchnorm=m.batchnorm,
            layernorm=m.layernorm,
            activation=activation,
            dropout_rate=m.dropout_rate,
            output_layer=False,
            n_batches=0,
        )
        self.feature_encoder.apply(init_weights)
        self.feature_decoder.apply(init_weights)
        r0_print(
            "Gene prior modalities: "
            + ", ".join(
                f"{name} ({dimension} dimensions)"
                for name, dimension in zip(self._feature_modality_names, feature_dims)
            )
        )

    def setup_Xt(self, matrix: torch.Tensor) -> None:
        """Legacy API retained for compatibility with earlier callers."""
        self.Xt = matrix

    def freeze_beta_vae(self) -> None:
        for parameter in self.sample_encoder.parameters():
            parameter.requires_grad = False
        for parameter in self.sample_decoder.parameters():
            parameter.requires_grad = False

    def forward(
        self, expression: torch.Tensor, covariates: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sample_encoder(expression, covariates)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["batch_to_idx"] = self.batch_to_idx
        checkpoint["covariate_encoding_state"] = self.covariate_encoding_state
        checkpoint["gene_names"] = self.gene_names
        checkpoint["feature_modality_names"] = self._feature_modality_names

    def configure_optimizers(self):
        training = self.config.training
        optimizer = optim.AdamW(
            (parameter for parameter in self.parameters() if parameter.requires_grad),
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
        )
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = min(training.warmup_steps, max(0, total_steps - 1))
        minimum_ratio = min(1.0, training.cosine_eta_min / training.learning_rate)

        def learning_rate_factor(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                progress = step / warmup_steps
                return training.warmup_start_factor + progress * (
                    1.0 - training.warmup_start_factor
                )
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return minimum_ratio + (1.0 - minimum_ratio) * cosine

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    @staticmethod
    def _half_cosine_weight(step: int, start_step: int, warmup_steps: int, maximum: float) -> float:
        if step < start_step:
            return 0.0
        if warmup_steps <= 0:
            return maximum
        progress = min(1.0, (step - start_step) / warmup_steps)
        return maximum * 0.5 * (1.0 - math.cos(math.pi * progress))

    def _get_kl_weight(self) -> float:
        t = self.config.training
        return self._half_cosine_weight(
            self.global_step, t.kl_start_step, t.kl_warmup_steps, t.kl_max_weight
        )

    def _get_kd_fd_weight(self) -> float:
        t = self.config.training
        return self._half_cosine_weight(
            self.global_step, t.fd_start_step, t.fd_warmup_steps, t.fd_max_weight
        )

    def _get_kd_print_weight(self) -> float:
        t = self.config.training
        return self._half_cosine_weight(
            self.global_step,
            t.print_start_step,
            t.print_warmup_steps,
            t.print_max_weight,
        )

    def _forward_feature_branch(self):
        if self.feature_encoder is None or self.feature_decoder is None:
            raise RuntimeError("The gene feature branch is unavailable in beta_vae mode")
        inputs = [getattr(self, name) for name in self._feature_buffer_names]
        mu, sigma, latent = self.feature_encoder(inputs, None)
        decoded_hidden, _ = self.feature_decoder(latent, None)
        return mu, sigma, latent, decoded_hidden

    def _loss_and_metrics(
        self,
        expression: torch.Tensor,
        covariates: torch.Tensor,
        batch_indices: torch.Tensor,
        kl_weight: float,
    ):
        if self.config.training.mode == "beta_vae":
            mu, sigma, latent = self.sample_encoder(expression, covariates)
            _, reconstruction = self.sample_decoder(latent, covariates, batch_indices)
            if reconstruction is None:
                raise RuntimeError("Sample decoder did not return a reconstruction")
            loss, recon_loss, mse, kl = sample_vae_loss(
                expression, mu, sigma, reconstruction, kl_weight
            )
            metric_prediction = reconstruction
            return loss, recon_loss, mse, kl, mu, metric_prediction

        feature_mu, feature_sigma, feature_latent, feature_hidden = self._forward_feature_branch()
        sample_mu, sample_sigma, sample_latent = self.sample_encoder(expression, covariates)
        sample_hidden, sample_reconstruction = self.sample_decoder(
            sample_latent, covariates, batch_indices
        )
        if sample_reconstruction is None or self.sample_decoder.output_mean is None:
            raise RuntimeError("Sample decoder output layer is unavailable")
        bias = self.sample_decoder.output_mean.bias
        latent_reconstruction = sample_latent @ feature_latent.T + bias
        hidden_reconstruction = sample_hidden @ feature_hidden.T + bias

        if self.feature_only_phase:
            loss, recon_loss, mse, kl = feature_vae_loss(
                expression,
                hidden_reconstruction,
                latent_reconstruction,
                feature_mu,
                feature_sigma,
                kl_weight,
                self.config.training.gamma,
            )
        else:
            loss, recon_loss, mse, kl = joint_bonefm_loss(
                expression,
                sample_reconstruction,
                hidden_reconstruction,
                latent_reconstruction,
                sample_mu,
                sample_sigma,
                feature_mu,
                feature_sigma,
                kl_weight,
                self.config.training.gamma,
                self.config.training.nonlinear_reconstruction_weight,
            )
        return loss, recon_loss, mse, kl, sample_mu, hidden_reconstruction

    def training_step(self, batch, batch_index: int):
        del batch_index
        expression, covariates, batch_indices, scprint_embedding, scfd_embedding = batch
        kl_weight = self._get_kl_weight()
        loss, recon_loss, mse, kl, sample_mu, metric_prediction = self._loss_and_metrics(
            expression, covariates, batch_indices, kl_weight
        )

        zero = expression.new_zeros(())
        fd_loss = zero
        print_loss = zero
        fd_weight = self._get_kd_fd_weight() if self.lambda_kd_fd > 0 else 0.0
        print_weight = self._get_kd_print_weight() if self.lambda_kd_print > 0 else 0.0
        if fd_weight > 0:
            student = self.scFoundation_distill_head(sample_mu)
            fd_loss, _ = self.distill_loss_fd(student, scfd_embedding.detach())
            loss = loss + self.lambda_kd_fd * fd_weight * fd_loss
        if print_weight > 0:
            student = self.scPRINT2_distill_head(sample_mu)
            print_loss, _ = self.distill_loss_print(student, scprint_embedding.detach())
            loss = loss + self.lambda_kd_print * print_weight * print_loss

        max_elements = self.config.training.metric_max_elements
        pearson = pearson_reconstruction(metric_prediction, expression, max_elements=max_elements)
        spearman = spearman_reconstruction(metric_prediction, expression, max_elements=max_elements)
        current_lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log_dict(
            {
                "loss": loss,
                "lr": current_lr,
                "reconstruction": recon_loss,
                "mse": mse,
                "kl_weight": kl_weight,
                "kl": kl,
                "kd_fd_weight": fd_weight,
                "kd_fd": fd_loss,
                "kd_print_weight": print_weight,
                "kd_print": print_loss,
                "pearson": pearson,
                "spearman": spearman,
            },
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=False,
        )
        self.log_dict(
            {"loss_epoch": loss, "pearson_epoch": pearson, "spearman_epoch": spearman},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss
