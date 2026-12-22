"""Shared utilities for data alignment, covariates and distributed logging."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .config import DataConfig

CovariateEncodingState = Dict[str, Any]


def is_rank_zero() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def r0_print(*args: Any, **kwargs: Any) -> None:
    if is_rank_zero():
        print(*args, **kwargs)


def r0_rich(*objects: Any, **kwargs: Any) -> None:
    if not is_rank_zero():
        return
    try:
        from rich.console import Console

        Console().print(*objects, **kwargs)
    except ImportError:
        print(*objects, **kwargs)


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _categorical_covariate_columns(config: "DataConfig") -> List[str]:
    return list(config.categorical_covariate_keys or [])


def fit_covariate_encoding_state(obs: pd.DataFrame, config: "DataConfig") -> CovariateEncodingState:
    state: CovariateEncodingState = {"discrete": {}, "continuous": {}}
    for column in _categorical_covariate_columns(config):
        if column not in obs:
            raise KeyError(f"Missing categorical covariate: {column}")
        state["discrete"][column] = sorted(obs[column].astype(str).unique().tolist())
    for column in config.continuous_covariate_keys or []:
        if column not in obs:
            raise KeyError(f"Missing continuous covariate: {column}")
        values = pd.to_numeric(obs[column], errors="coerce").to_numpy(dtype=np.float64)
        mean = float(np.nanmean(values))
        std = float(np.nanstd(values))
        if not np.isfinite(mean):
            raise ValueError(f"Continuous covariate contains no finite values: {column}")
        state["continuous"][column] = {
            "mean": mean,
            "std": std if np.isfinite(std) and std > 0 else 1.0,
        }
    return state


def encode_covariates(
    obs: pd.DataFrame,
    encoding_state: CovariateEncodingState,
    config: "DataConfig",
) -> np.ndarray:
    del config  # Encoding is fully defined by encoding_state.
    parts: list[np.ndarray] = []
    for column, categories in encoding_state.get("discrete", {}).items():
        values = obs[column].astype(str) if column in obs else pd.Series("", index=obs.index)
        one_hot = np.column_stack(
            [(values == category).to_numpy(dtype=np.float32) for category in categories]
        )
        parts.append(one_hot)
    for column, scale in encoding_state.get("continuous", {}).items():
        if column in obs:
            values = pd.to_numeric(obs[column], errors="coerce").to_numpy(dtype=np.float64)
            values = np.nan_to_num(values, nan=scale["mean"])
        else:
            values = np.full(len(obs), scale["mean"], dtype=np.float64)
        parts.append(((values - scale["mean"]) / scale["std"]).astype(np.float32)[:, None])
    return np.hstack(parts) if parts else np.zeros((len(obs), 0), dtype=np.float32)


def _load_embedding_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"Only Parquet gene embeddings are supported: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    table = pd.read_parquet(path)
    required = {"gene_id", "embedding"}
    if not required.issubset(table.columns):
        raise ValueError(f"{path} must contain columns: {sorted(required)}")
    genes = table["gene_id"].astype(str)
    if genes.duplicated().any():
        duplicates = genes[genes.duplicated()].unique()[:5].tolist()
        raise ValueError(f"Duplicated gene identifiers in {path}: {duplicates}")
    vectors = [np.asarray(value, dtype=np.float32).reshape(-1) for value in table["embedding"]]
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1 or min(dimensions) < 1:
        raise ValueError(
            f"Inconsistent or empty embedding dimensions in {path}: {sorted(dimensions)}"
        )
    if not vectors or not all(np.isfinite(vector).all() for vector in vectors):
        raise ValueError(f"Empty or nonfinite gene embeddings in {path}")
    return pd.DataFrame(np.stack(vectors), index=genes.to_numpy())


def check_normalized_scaled(adata: sc.AnnData, layer: str | None = None) -> bool:
    matrix = adata.X if layer is None else adata.layers[layer]
    if hasattr(matrix, "data") and not isinstance(matrix, np.ndarray):
        values = np.asarray(matrix.data)
    else:
        values = np.asarray(matrix).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        return False
    mean = float(values.mean())
    std = float(values.std())
    valid = abs(mean) < 0.1 and abs(std - 1.0) < 0.2
    if not valid:
        r0_print(
            f"Warning: expression values are not centred/scaled (mean={mean:.4f}, std={std:.4f})."
        )
    return valid


def load_and_match_feature_embeddings(
    adata: sc.AnnData,
    embedding_paths: Dict[str, str],
) -> Tuple[sc.AnnData, Dict[str, torch.Tensor]]:
    """Align modalities to expression genes while preserving AnnData gene order."""
    if not embedding_paths:
        adata.var["static_embedding"] = True
        return adata, {}

    adata_genes = pd.Index(adata.var_names.astype(str))
    if not adata_genes.is_unique:
        raise ValueError("AnnData gene identifiers must be unique")

    tables = {name: _load_embedding_table(path) for name, path in embedding_paths.items()}
    common = set(adata_genes)
    for table in tables.values():
        common.intersection_update(table.index)
    ordered_genes = [gene for gene in adata_genes if gene in common]
    if not ordered_genes:
        raise ValueError("No genes are shared by expression data and all embedding modalities")

    adata.var["static_embedding"] = adata_genes.isin(ordered_genes)
    aligned = {
        name: torch.from_numpy(table.loc[ordered_genes].to_numpy(dtype=np.float32))
        for name, table in tables.items()
    }
    dropped = len(adata_genes) - len(ordered_genes)
    if dropped:
        r0_print(
            f"Using {len(ordered_genes):,} genes; excluded {dropped:,} genes without complete priors."
        )
    return adata, aligned
