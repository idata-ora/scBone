"""Checkpoint and reporting callbacks for scBone training."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint

from .utils import r0_print, r0_rich


class DelayedModelCheckpoint(ModelCheckpoint):
    """Epoch checkpoints plus rank-zero asynchronous time checkpoints.

    The time-based snapshot is built on global rank zero and written from a
    background thread. This prevents slow storage writes from holding one DDP
    process while the other ranks continue to the next collective operation.
    """

    def __init__(
        self,
        start_epoch: int = 0,
        save_key: str = "scBone",
        phase: str = "train",
        time_interval_hours: float = 0.0,
        max_time_ckpts: int = 2,
        **kwargs,
    ):
        directory = kwargs.pop("dirpath", "./results")
        save_top_k = kwargs.pop("save_top_k", -1)
        kwargs.pop("monitor", None)
        filename = kwargs.pop("filename", f"{save_key}_{phase}-epoch={{epoch:02d}}-step={{step}}")
        super().__init__(
            dirpath=directory,
            filename=filename,
            monitor=None,
            save_top_k=save_top_k,
            save_last=True,
            every_n_epochs=kwargs.pop("every_n_epochs", 1),
            auto_insert_metric_name=False,
            **kwargs,
        )
        self._start_epoch = int(start_epoch)
        self._save_key = save_key
        self._phase = phase
        self._time_interval_seconds = max(0.0, float(time_interval_hours)) * 3600.0
        self._max_time_ckpts = max(1, int(max_time_ckpts))
        self._last_time_save = 0.0
        self._time_checkpoint_paths: list[Path] = []
        self._time_save_thread: threading.Thread | None = None
        self._time_save_lock = threading.Lock()

    @staticmethod
    def _move_to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", copy=True)
        if isinstance(value, dict):
            return {key: DelayedModelCheckpoint._move_to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [DelayedModelCheckpoint._move_to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(DelayedModelCheckpoint._move_to_cpu(item) for item in value)
        return value

    def _write_time_checkpoint(self, checkpoint: dict, path: Path) -> None:
        with self._time_save_lock:
            torch.save(checkpoint, path)
            self._time_checkpoint_paths.append(path)
            while len(self._time_checkpoint_paths) > self._max_time_ckpts:
                old_path = self._time_checkpoint_paths.pop(0)
                if old_path.exists():
                    old_path.unlink()
        r0_print(f"Saved asynchronous time checkpoint: {path}")

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_start(trainer, pl_module)
        self._last_time_save = time.monotonic()

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx
    ) -> None:
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        del outputs, batch, batch_idx
        if (
            self._time_interval_seconds <= 0
            or trainer.current_epoch < self._start_epoch
            or not trainer.is_global_zero
        ):
            return

        now = time.monotonic()
        if now - self._last_time_save < self._time_interval_seconds:
            return
        if self._time_save_thread is not None and self._time_save_thread.is_alive():
            r0_print("Skipping time checkpoint because the previous asynchronous save is running")
            return

        # dump_checkpoint is local and does not invoke a distributed collective.
        # Move tensors before starting the writer so the thread never touches CUDA.
        checkpoint = trainer._checkpoint_connector.dump_checkpoint(weights_only=False)
        checkpoint = self._move_to_cpu(checkpoint)
        if hasattr(pl_module, "batch_to_idx"):
            checkpoint["batch_to_idx"] = pl_module.batch_to_idx

        directory = Path(self.dirpath)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (
            f"{self._save_key}_{self._phase}-time-epoch={trainer.current_epoch:02d}"
            f"-step={trainer.global_step}.ckpt"
        )
        self._time_save_thread = threading.Thread(
            target=self._write_time_checkpoint,
            args=(checkpoint, path),
            daemon=False,
        )
        self._time_save_thread.start()
        self._last_time_save = now

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_end(trainer, pl_module)
        if self._time_save_thread is not None:
            self._time_save_thread.join()


class PrintModelArchitecture(Callback):
    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del trainer
        total = sum(parameter.numel() for parameter in pl_module.parameters())
        trainable = sum(
            parameter.numel() for parameter in pl_module.parameters() if parameter.requires_grad
        )
        batch_embedding = getattr(getattr(pl_module, "sample_decoder", None), "batch_emb", None)
        batch_text = "disabled"
        if batch_embedding is not None:
            batch_text = f"{batch_embedding.num_embeddings} x {batch_embedding.embedding_dim}"
        r0_rich(
            "Model architecture\n"
            f"  total parameters: {total:,}\n"
            f"  trainable parameters: {trainable:,}\n"
            f"  frozen parameters: {total - trainable:,}\n"
            f"  batch embedding: {batch_text}"
        )
