"""Memory-conscious AnnData loading for scBone pretraining."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import scanpy as sc
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

from .config import DataConfig, TeacherConfig, TrainingConfig
from scbone.genes import read_gene_vocabulary
from .utils import (
    CovariateEncodingState,
    check_normalized_scaled,
    encode_covariates,
    fit_covariate_encoding_state,
    load_and_match_feature_embeddings,
    r0_print,
    r0_rich,
)


def _close_backed(adata) -> None:
    file_manager = getattr(adata, "file", None)
    if file_manager is not None:
        file_manager.close()


def _load_tensor(path):
    path = str(path)

    tensor = torch.load(
        path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor in {path}, got {type(tensor).__name__}")

    return tensor


class RNADataset_withkd(Dataset):
    """Return expression, covariates, batch index and two teacher embeddings."""

    def __init__(
        self,
        adata,
        feature_indices: np.ndarray,
        indices: np.ndarray,
        covariates: torch.Tensor,
        batch_indices: torch.Tensor,
        scprint2_emb: torch.Tensor,
        scfd_emb: torch.Tensor,
    ):
        self.adata = adata
        self.feature_indices = np.asarray(feature_indices, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.covariates = covariates
        self.batch_indices = batch_indices
        self.scprint2_emb = scprint2_emb
        self.scfd_emb = scfd_emb

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        row = self.adata.X[index]
        if hasattr(row, "toarray"):
            values = row[:, self.feature_indices].toarray().reshape(-1)
        else:
            values = np.asarray(row).reshape(-1)[self.feature_indices]
        expression = torch.as_tensor(values, dtype=torch.float32)
        if not torch.isfinite(expression).all():
            raise ValueError(f"Nonfinite expression at cell row {index}")
        return (
            expression,
            self.covariates[index],
            self.batch_indices[index],
            self.scprint2_emb[index],
            self.scfd_emb[index],
        )


class scBoneDataModule(pl.LightningDataModule):
    def __init__(
        self,
        config: DataConfig,
        training_config: TrainingConfig,
        teacher_config: TeacherConfig,
    ):
        super().__init__()
        self.config = config
        self.training_config = training_config
        self.teacher_config = teacher_config
        self.train_dataset: ConcatDataset | None = None
        self.feature_input_embeddings: dict[str, torch.Tensor] | None = None
        self.feature_gene_names: tuple[str, ...] | None = None
        self.n_features = 0
        self.n_covariates = 0
        self.n_batches = 0
        self.n_obs = 0
        self.batch_to_idx: dict[str, int] = {}
        self._covariate_encoding_state: CovariateEncodingState | None = None
        self._backed_adatas = []

    def get_covariate_encoding_state(self) -> CovariateEncodingState | None:
        return self._covariate_encoding_state

    def set_covariate_encoding_state(self, state: CovariateEncodingState | None) -> None:
        self._covariate_encoding_state = state

    @staticmethod
    def _collect_h5ad(directory: str) -> list[str]:
        path = Path(directory)
        if not path.is_dir():
            raise NotADirectoryError(path)
        files = sorted(str(item) for item in path.glob("*.h5ad"))
        if not files:
            raise FileNotFoundError(f"No .h5ad files found in {path}")
        return files

    def _batch_names(self, file_path: str, values: pd.Series) -> pd.Series:
        if values.isna().any():
            raise ValueError(f"Missing batch labels in {file_path}")
        names = values.astype(str)
        if self.config.namespace_batches_by_file:
            prefix = Path(file_path).stem
            names = prefix + "::" + names
        return names

    def _scan_batch_counts(self, files: Sequence[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for file_path in files:
            adata = sc.read_h5ad(file_path, backed="r")
            if self.config.batch_key not in adata.obs:
                _close_backed(adata)
                raise KeyError(f"{file_path} has no '{self.config.batch_key}' column")
            batch_names = self._batch_names(file_path, adata.obs[self.config.batch_key])
            for name, count in batch_names.value_counts().items():
                counts[name] = counts.get(name, 0) + int(count)
            _close_backed(adata)
        return counts

    def _fit_covariates(self, files: Sequence[str], config_no_batch: DataConfig) -> None:
        columns = list(config_no_batch.categorical_covariate_keys or []) + list(
            config_no_batch.continuous_covariate_keys or []
        )
        if not columns or self._covariate_encoding_state is not None:
            return
        frames = []
        for file_path in files:
            adata = sc.read_h5ad(file_path, backed="r")
            missing = [column for column in columns if column not in adata.obs]
            if missing:
                _close_backed(adata)
                raise KeyError(f"Missing covariates in {file_path}: {missing}")
            frames.append(adata.obs[columns].copy())
            _close_backed(adata)
        self._covariate_encoding_state = fit_covariate_encoding_state(
            pd.concat(frames, axis=0, ignore_index=True), config_no_batch
        )

    def _feature_indices(self, adata, file_path: str) -> np.ndarray:
        genes = pd.Index(adata.var_names.astype(str))
        if not genes.is_unique:
            raise ValueError(f"Duplicate genes in {file_path}")
        if self.feature_gene_names is None:
            adata, embeddings = load_and_match_feature_embeddings(
                adata, self.config.external_feature_embeddings or {}
            )
            mask = adata.var["static_embedding"].to_numpy(dtype=bool)
            available = pd.Index(genes[mask])
            if self.config.gene_vocab_path:
                vocabulary = read_gene_vocabulary(self.config.gene_vocab_path)
                positions = available.get_indexer(vocabulary)
                if (positions < 0).any():
                    missing = np.asarray(vocabulary)[positions < 0][:10].tolist()
                    raise ValueError(
                        f"Canonical vocabulary genes missing from expression or priors: {missing}"
                    )
                self.feature_gene_names = vocabulary
                self.feature_input_embeddings = {
                    name: value[positions] for name, value in embeddings.items()
                }
            else:
                self.feature_gene_names = tuple(available.tolist())
                self.feature_input_embeddings = embeddings
            self.n_features = len(self.feature_gene_names)
            return genes.get_indexer(self.feature_gene_names).astype(np.int64)

        positions = genes.get_indexer(self.feature_gene_names)
        if (positions < 0).any():
            missing = np.asarray(self.feature_gene_names)[positions < 0][:10].tolist()
            raise ValueError(f"{file_path} is missing canonical model genes: {missing}")
        return positions.astype(np.int64)

    def _teacher_embedding(
        self,
        directory: str,
        stem: str,
        suffix: str,
        n_cells: int,
        expected_dim: int,
        enabled: bool,
    ) -> torch.Tensor:
        if not enabled:
            return torch.empty((n_cells, 0), dtype=torch.float32)
        path = Path(directory) / f"{stem}_{suffix}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        embedding = _load_tensor(path)
        if embedding.shape != (n_cells, expected_dim):
            raise ValueError(
                f"Teacher embedding mismatch for {path}: expected "
                f"({n_cells}, {expected_dim}), got {tuple(embedding.shape)}"
            )
        return embedding

    def _build_datasets_from_files(
        self,
        files: Sequence[str],
        config_no_batch: DataConfig,
        process_dir_print: str,
        process_dir_fd: str,
        tag: str,
    ) -> list[Dataset]:
        datasets: list[Dataset] = []
        for file_number, file_path in enumerate(
            tqdm(files, desc=f"Building datasets [{tag}]"), start=0
        ):
            adata = sc.read_h5ad(file_path, backed="r")
            self._backed_adatas.append(adata)
            if self.config.check_scaling and file_number == 0:
                check_normalized_scaled(adata)
            feature_indices = self._feature_indices(adata, file_path)

            if self._covariate_encoding_state is None:
                covariates = torch.zeros((adata.n_obs, 0), dtype=torch.float32)
            else:
                covariates = torch.from_numpy(
                    encode_covariates(adata.obs, self._covariate_encoding_state, config_no_batch)
                )
            if self.n_covariates not in {0, covariates.shape[1]}:
                raise ValueError("Covariate dimensions differ across files")
            self.n_covariates = covariates.shape[1]

            batch_names = self._batch_names(file_path, adata.obs[self.config.batch_key])
            mapped = batch_names.map(self.batch_to_idx)
            if mapped.isna().any():
                raise ValueError(f"Unknown batch values in {file_path}")
            batch_indices = torch.from_numpy(mapped.to_numpy(dtype=np.int64))

            stem = Path(file_path).stem
            print_embedding = self._teacher_embedding(
                process_dir_print,
                stem,
                "scprint2_emb",
                adata.n_obs,
                self.teacher_config.dim_print,
                self.teacher_config.lambda_kd_print > 0,
            )
            fd_embedding = self._teacher_embedding(
                process_dir_fd,
                stem,
                "scfoundation_emb",
                adata.n_obs,
                self.teacher_config.dim_fd,
                self.teacher_config.lambda_kd_fd > 0,
            )

            indices = np.arange(adata.n_obs, dtype=np.int64)
            datasets.append(
                RNADataset_withkd(
                    adata,
                    feature_indices,
                    indices,
                    covariates,
                    batch_indices,
                    print_embedding,
                    fd_embedding,
                )
            )
        return datasets

    def setup(self, stage: str | None = None) -> None:
        del stage
        paths = self.config.path if isinstance(self.config.path, list) else [self.config.path]
        if not paths:
            raise ValueError("data.path must contain at least one directory")

        def teacher_directories(value):
            if isinstance(value, str):
                return [value] * len(paths)
            if len(value) != len(paths):
                raise ValueError("Teacher directory lists must match data.path in length and order")
            return value

        fd_dirs = teacher_directories(self.teacher_config.process_dir_fd)
        print_dirs = teacher_directories(self.teacher_config.process_dir_print)
        file_groups = [self._collect_h5ad(path) for path in paths]
        all_files = [file for group in file_groups for file in group]
        if len(set(map(lambda p: str(Path(p).resolve()), all_files))) != len(all_files):
            raise ValueError(
                "Input directories contain the same file; cells would be counted twice"
            )

        batch_counts = self._scan_batch_counts(all_files)
        self.batch_to_idx = {batch: index for index, batch in enumerate(sorted(batch_counts))}
        self.n_batches = len(self.batch_to_idx)

        config_no_batch = copy.deepcopy(self.config)
        config_no_batch.categorical_covariate_keys = [
            key
            for key in config_no_batch.categorical_covariate_keys or []
            if key != self.config.batch_key
        ]
        self._fit_covariates(all_files, config_no_batch)

        datasets: list[Dataset] = []
        for path, files, print_dir, fd_dir in zip(paths, file_groups, print_dirs, fd_dirs):
            group = self._build_datasets_from_files(
                files,
                config_no_batch,
                print_dir,
                fd_dir,
                Path(path).name,
            )
            datasets.extend(group)
            r0_print(f"{Path(path).name}: {sum(map(len, group)):,} cells")
        self.train_dataset = ConcatDataset(datasets)
        self.n_obs = len(self.train_dataset)
        r0_rich(
            f"[green]Data ready[/green]: {self.n_obs:,} cells, "
            f"{self.n_features:,} genes, {self.n_batches:,} batches"
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before train_dataloader()")
        workers = self.config.num_workers
        if workers > 0:
            r0_print(
                "Warning: backed AnnData with multiple DataLoader workers may be unsafe on "
                "some HDF5 installations. Use num_workers=0 if reads fail."
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers and workers > 0,
        )

    def teardown(self, stage: str | None = None) -> None:
        del stage
        for adata in self._backed_adatas:
            _close_backed(adata)
        self._backed_adatas.clear()
