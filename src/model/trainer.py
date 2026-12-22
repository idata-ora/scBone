"""Training orchestration for joint scBone pretraining and optional warm starts."""

from __future__ import annotations

import json
import os
import argparse
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from .callbacks import DelayedModelCheckpoint, PrintModelArchitecture
from .config import scBoneConfig
from .data import scBoneDataModule
from .model_lit import scBoneLightningModule
from .utils import is_rank_zero, r0_print, r0_rich
from scbone.checkpoints import load_checkpoint


class scBoneTrainer:
    def __init__(self, config_path: str = "script/pretrain.yaml"):
        self.config_path = str(config_path)
        with open(config_path, "r", encoding="utf-8") as handle:
            config_dict = yaml.safe_load(handle) or {}
        # Relative paths are relative to the config file, not the launch directory.
        base = Path(config_path).resolve().parent
        for section, names in {
            "data": ["path", "gene_vocab_path"],
            "teacher": ["process_dir_fd", "process_dir_print"],
            "training": ["pretrained_ckpt", "resume_ckpt"],
            "output": ["save_dir", "logger_dir"],
        }.items():
            for name in names:
                value = config_dict.get(section, {}).get(name)
                if value:

                    def resolve_path(path):
                        return (
                            str((base / path).resolve()) if not Path(path).is_absolute() else path
                        )

                    config_dict[section][name] = (
                        [resolve_path(path) for path in value]
                        if isinstance(value, list)
                        else resolve_path(value)
                    )
        for name, value in (
            config_dict.get("data", {}).get("external_feature_embeddings") or {}
        ).items():
            if not Path(value).is_absolute():
                config_dict["data"]["external_feature_embeddings"][name] = str(
                    (base / value).resolve()
                )
        self.config = scBoneConfig(**config_dict)
        self.datamodule = scBoneDataModule(
            self.config.data, self.config.training, self.config.teacher
        )
        self.module: scBoneLightningModule | None = None
        self.trainer: pl.Trainer | None = None

    def _create_module(self) -> scBoneLightningModule:
        return scBoneLightningModule(
            config=self.config,
            n_features=self.datamodule.n_features,
            n_covariates=self.datamodule.n_covariates,
            n_batches=self.datamodule.n_batches,
            total_samples=self.datamodule.n_obs,
            feature_input_embeddings=self.datamodule.feature_input_embeddings,
            covariate_encoding_state=self.datamodule.get_covariate_encoding_state(),
            batch_to_idx=self.datamodule.batch_to_idx,
            gene_names=list(self.datamodule.feature_gene_names or []),
        )

    def _checkpoint_state(self, path: str) -> dict[str, Any]:
        return dict(load_checkpoint(path, trusted=self.config.training.trusted_checkpoints))

    def _load_pretrained_weights(self, module: scBoneLightningModule, checkpoint_path: str) -> None:
        """Load model weights for domain adaptation without optimizer state."""
        checkpoint = self._checkpoint_state(checkpoint_path)
        saved_genes = checkpoint.get("gene_names") or checkpoint.get("hyper_parameters", {}).get(
            "gene_names"
        )
        if saved_genes and tuple(saved_genes) != tuple(self.datamodule.feature_gene_names or []):
            raise ValueError(
                "Pretrained checkpoint gene order differs from the training vocabulary"
            )
        saved_modalities = checkpoint.get("feature_modality_names")
        if saved_modalities and saved_modalities != module._feature_modality_names:
            raise ValueError("Pretrained checkpoint prior modality names/order differ")
        raw_state = checkpoint.get("state_dict", checkpoint)
        state = {
            key.removeprefix("module."): value
            for key, value in raw_state.items()
            if isinstance(value, torch.Tensor)
        }
        current = module.state_dict()
        loadable = {
            key: value
            for key, value in state.items()
            if key in current and value.shape == current[key].shape
        }
        shape_mismatch = [
            key
            for key, value in state.items()
            if key in current and value.shape != current[key].shape
        ]
        invalid_mismatch = [
            key for key in shape_mismatch if key != "sample_decoder.batch_emb.weight"
        ]
        if invalid_mismatch:
            raise RuntimeError(
                "Non-batch model weights have incompatible shapes: "
                + ", ".join(invalid_mismatch[:10])
            )
        missing, unexpected = module.load_state_dict(loadable, strict=False)
        real_missing = [
            key
            for key in missing
            if key not in shape_mismatch and not key.startswith("sample_decoder.batch_emb")
        ]
        if real_missing:
            raise RuntimeError(
                "Pretrained checkpoint is missing required parameters: "
                + ", ".join(real_missing[:10])
            )
        if unexpected:
            r0_print(f"Ignored {len(unexpected)} unexpected checkpoint parameters")
        if shape_mismatch:
            r0_print(f"Deferred {len(shape_mismatch)} shape-mismatched parameters")

        old_mapping = checkpoint.get("batch_to_idx")
        if old_mapping is None:
            sibling = Path(checkpoint_path).with_name("batch_to_idx.pt")
            if sibling.is_file():
                old_mapping = load_checkpoint(sibling)
        if old_mapping is None:
            old_mapping = checkpoint.get("hyper_parameters", {}).get("batch_to_idx")

        old_weight = state.get("sample_decoder.batch_emb.weight")
        new_mapping = self.datamodule.batch_to_idx
        if old_weight is None:
            r0_print("Checkpoint has no batch embedding. No batch remapping was needed.")
        elif old_mapping:
            self._remap_batch_embedding(module, old_weight, old_mapping, new_mapping)
        else:
            if not self.config.training.allow_positional_batch_remap:
                raise RuntimeError(
                    "The pretrained checkpoint has no batch-name mapping; equal batch "
                    "counts cannot verify identity. Provide batch_to_idx.pt or set "
                    "training.allow_positional_batch_remap=true after verifying order."
                )
            self._positional_batch_copy(module, old_weight)
        r0_print(f"Loaded pretrained weights from {checkpoint_path}")

    def _remap_batch_embedding(
        self,
        module: scBoneLightningModule,
        old_weight: torch.Tensor,
        old_mapping: dict[str, int],
        new_mapping: dict[str, int],
    ) -> None:
        embedding = torch.nn.Embedding(self.datamodule.n_batches, old_weight.shape[1])
        with torch.no_grad():
            embedding.weight.copy_(old_weight.mean(dim=0, keepdim=True).expand_as(embedding.weight))
            matched = 0
            for name, old_index in old_mapping.items():
                if name in new_mapping and int(old_index) < old_weight.shape[0]:
                    embedding.weight[new_mapping[name]].copy_(old_weight[int(old_index)])
                    matched += 1
        module.sample_decoder.batch_emb = embedding
        module.sample_decoder.n_batches = self.datamodule.n_batches
        module.n_batches = self.datamodule.n_batches
        r0_print(
            f"Remapped batch embeddings by name: {matched} matched, "
            f"{self.datamodule.n_batches - matched} newly initialized"
        )

    def _positional_batch_copy(
        self, module: scBoneLightningModule, old_weight: torch.Tensor
    ) -> None:
        embedding = torch.nn.Embedding(self.datamodule.n_batches, old_weight.shape[1])
        with torch.no_grad():
            count = min(embedding.num_embeddings, old_weight.shape[0])
            embedding.weight[:count].copy_(old_weight[:count])
            if count < embedding.num_embeddings:
                embedding.weight[count:].copy_(old_weight.mean(dim=0))
        module.sample_decoder.batch_emb = embedding
        module.sample_decoder.n_batches = embedding.num_embeddings
        module.n_batches = embedding.num_embeddings
        r0_print("Batch embeddings copied positionally after explicit opt-in")

    def _create_trainer(self, callbacks: list) -> pl.Trainer:
        t = self.config.training
        strategy: Any = "auto"
        if t.strategy == "ddp":
            strategy = DDPStrategy(find_unused_parameters=True)
        elif t.strategy == "ddp_find_unused_parameters_false":
            strategy = DDPStrategy(find_unused_parameters=False)

        logger = TensorBoardLogger(
            save_dir=self.config.output.logger_dir,
            name=self.config.output.save_key,
            version=None,
        )
        return pl.Trainer(
            max_epochs=t.max_epochs,
            accelerator="auto",
            devices=t.devices,
            strategy=strategy,
            precision=t.precision,
            accumulate_grad_batches=self._accumulation_steps(),
            gradient_clip_val=t.gradient_clip_val,
            gradient_clip_algorithm=t.gradient_clip_algorithm,
            callbacks=callbacks,
            logger=logger,
            num_sanity_val_steps=0,
            limit_val_batches=0,
            enable_progress_bar=True,
        )

    def _device_count(self) -> int:
        devices = self.config.training.devices
        if isinstance(devices, int):
            return max(1, devices)
        if isinstance(devices, list):
            return max(1, len(devices))
        return 1

    def _accumulation_steps(self) -> int:
        configured = self.config.training.accumulate_grad_batches
        if configured is not None:
            return configured
        effective_batch = self._device_count() * self.config.training.batch_size
        target = self.config.training.effective_batch_size or effective_batch
        return max(1, (target + effective_batch - 1) // effective_batch)

    def _get_callbacks(self, mode: str) -> list:
        output = Path(self.config.output.save_dir)
        output.mkdir(parents=True, exist_ok=True)
        callbacks: list = [
            DelayedModelCheckpoint(
                save_key=self.config.output.save_key,
                phase=mode,
                save_top_k=self.config.output.save_top_k,
                dirpath=str(output),
                time_interval_hours=self.config.output.checkpoint_interval_hours,
            ),
            PrintModelArchitecture(),
        ]
        return callbacks

    def _save_run_metadata(self) -> None:
        if not is_rank_zero():
            return
        output = Path(self.config.output.save_dir)
        output.mkdir(parents=True, exist_ok=True)
        config_dict = (
            self.config.model_dump() if hasattr(self.config, "model_dump") else self.config.dict()
        )
        with (output / "resolved_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config_dict, handle, indent=2, ensure_ascii=True)
        (output / "config_source.txt").write_text(
            str(Path(self.config_path).resolve()) + "\n", encoding="utf-8"
        )
        torch.save(self.datamodule.batch_to_idx, output / "batch_to_idx.pt")
        (output / "gene_names.txt").write_text(
            "\n".join(self.datamodule.feature_gene_names or []) + "\n", encoding="utf-8"
        )

    def train(self) -> None:
        if self.config.training.pretrained_ckpt and self.config.training.resume_ckpt:
            raise ValueError(
                "Choose pretrained_ckpt (weight warm start) OR resume_ckpt (full resume), not both"
            )
        pl.seed_everything(self.config.training.seed, workers=True)
        self.datamodule.setup()
        self._save_run_metadata()
        self.module = self._create_module()

        pretrained = self.config.training.pretrained_ckpt
        if pretrained:
            if not os.path.isfile(pretrained):
                raise FileNotFoundError(f"pretrained_ckpt does not exist: {pretrained}")
            self._load_pretrained_weights(self.module, pretrained)

        callbacks = self._get_callbacks(self.config.training.mode)
        self.trainer = self._create_trainer(callbacks)
        resume = self.config.training.resume_ckpt
        if resume and not os.path.isfile(resume):
            raise FileNotFoundError(f"resume_ckpt does not exist: {resume}")
        if resume:
            metadata = self._checkpoint_state(resume)
            saved_genes = metadata.get("gene_names") or metadata.get("hyper_parameters", {}).get(
                "gene_names"
            )
            if saved_genes and tuple(saved_genes) != tuple(
                self.datamodule.feature_gene_names or []
            ):
                raise ValueError("Resume checkpoint gene vocabulary/order changed")
            saved_batches = metadata.get("batch_to_idx")
            if saved_batches and saved_batches != self.datamodule.batch_to_idx:
                raise ValueError(
                    "Full resume requires unchanged batch mappings; use a weight warm start for a new corpus"
                )
            del metadata

        r0_rich(
            f"Starting scBone training\n"
            f"  mode: {self.config.training.mode}\n"
            f"  cells per epoch: {self.datamodule.n_obs:,}\n"
            f"  genes: {self.datamodule.n_features:,}\n"
            f"  batches: {self.datamodule.n_batches:,}\n"
            f"  epochs: {self.config.training.max_epochs}\n"
            f"  gradient accumulation: {self._accumulation_steps()}"
        )
        try:
            self.trainer.fit(
                self.module,
                train_dataloaders=self.datamodule.train_dataloader(),
                ckpt_path=resume or None,
            )
        finally:
            self.datamodule.teardown()
        r0_rich("scBone training complete")


__all__ = ["scBoneTrainer"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train scBone from a YAML configuration")
    parser.add_argument(
        "--config", default="script/pretrain.yaml", help="Path to a training YAML file"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    scBoneTrainer(args.config).train()


if __name__ == "__main__":
    main()
