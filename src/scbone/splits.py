"""Validate reusable cell-ID splits independently of distributed training."""

import numpy as np
import pandas as pd


def indices_from_cell_ids(split_values, cell_ids):
    """Return disjoint train/validation/test indices covering the current cohort."""
    required = {"train_cell_ids", "valid_cell_ids", "test_cell_ids", "n_cells"}
    if not required.issubset(split_values):
        raise ValueError("Split file must store train, validation and test cell identifiers")
    cell_ids = np.asarray(cell_ids, dtype=str)
    if cell_ids.ndim != 1:
        raise ValueError("Cell identifiers must be one-dimensional")
    lookup = pd.Index(cell_ids)
    if not lookup.is_unique:
        raise ValueError("Cell identifiers must be unique for a reusable split")
    size = np.asarray(split_values["n_cells"])
    if size.size != 1 or size.item() != len(cell_ids):
        raise ValueError("Split file cell count differs from the current cohort")
    indices = []
    for name in ("train_cell_ids", "valid_cell_ids", "test_cell_ids"):
        values = np.asarray(split_values[name], dtype=str)
        if values.ndim != 1 or not len(values):
            raise ValueError(f"{name} must be a nonempty one-dimensional array")
        idx = lookup.get_indexer(values)
        if (idx < 0).any():
            raise ValueError("Current data does not contain every cell stored in the shared split")
        indices.append(idx)
    combined = np.concatenate(indices)
    if len(combined) != len(cell_ids) or len(np.unique(combined)) != len(cell_ids):
        raise ValueError("Split partitions overlap, repeat cells or omit cells")
    return tuple(indices)
