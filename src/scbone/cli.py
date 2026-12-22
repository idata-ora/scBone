"""Portable command-line extraction of cell or gene representations."""

from pathlib import Path
import argparse
import hashlib
import json
import math


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config")
    p.add_argument("--gene-vocab")
    p.add_argument("--trusted-checkpoint", action="store_true")
    p.add_argument("--representation", choices=["cells", "static", "contextual"], default="cells")
    p.add_argument("--data", help="Prepared .h5ad; required for cells/contextual")
    p.add_argument("--output", required=True, help="New output directory")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--allow-missing-genes", action="store_true")
    p.add_argument("--normalization", choices=["none", "library_log1p"], default="none")
    p.add_argument("--target-sum", type=float, default=10000)
    p.add_argument(
        "--max-cells", type=int, default=0, help="Explicit first-N limit; 0 uses all supplied cells"
    )
    a = p.parse_args()
    if a.batch_size < 1 or a.max_cells < 0 or not math.isfinite(a.target_sum) or a.target_sum <= 0:
        p.error("Invalid batch size, cell limit or normalization target")
    import numpy as np
    import torch
    from .inference import load_cell_encoder, contextual_gene_embeddings

    out = Path(a.output)
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    model = load_cell_encoder(
        a.checkpoint,
        config=a.config,
        gene_vocab=a.gene_vocab,
        trusted=a.trusted_checkpoint,
        device=a.device,
    )
    metadata = dict(
        checkpoint=str(Path(a.checkpoint).resolve()),
        representation=a.representation,
        normalization=a.normalization,
        n_genes=len(model.genes),
        vocabulary_sha256=hashlib.sha256("\n".join(model.genes).encode()).hexdigest(),
        batch_size=a.batch_size,
        device=a.device,
        max_cells=a.max_cells,
        target_sum=a.target_sum if a.normalization == "library_log1p" else None,
    )
    if a.representation == "static":
        value = model.static_gene_embeddings().numpy()
    else:
        if not a.data:
            p.error("--data is required for cell/contextual representations")
        if model.encoder.cov:
            p.error(
                "This CLI supports checkpoints without non-batch covariates; use the Python API with encoded covariates"
            )
        metadata["input_data"] = str(Path(a.data).resolve())
        import anndata as ad

        data = ad.read_h5ad(a.data, backed="r")
        try:
            if not data.var_names.is_unique or not data.obs_names.is_unique:
                raise ValueError("Input cell IDs and gene IDs must be unique")
            positions = data.var_names.get_indexer(model.genes)
            found = positions >= 0
            if not found.any():
                raise ValueError("No model genes match input gene identifiers")
            if not found.all() and not a.allow_missing_genes:
                raise ValueError(
                    "Missing model genes; verify identifiers or explicitly --allow-missing-genes"
                )
            n = min(data.n_obs, a.max_cells) if a.max_cells else data.n_obs
            if not n:
                raise ValueError("Input has no cells")
            metadata.update(
                n_cells=n,
                measured_model_genes=int(found.sum()),
                zero_padded_genes=int((~found).sum()),
            )

            def batches():
                for start in range(0, n, a.batch_size):
                    raw = data.X[start : min(start + a.batch_size, n)]
                    raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
                    x = np.zeros((raw.shape[0], len(model.genes)), dtype=np.float32)
                    x[:, found] = raw[:, positions[found]]
                    if not np.isfinite(x).all():
                        raise ValueError("Input contains NaN/Inf")
                    if a.normalization == "library_log1p":
                        if (x < 0).any() or (x.sum(1) <= 0).any():
                            raise ValueError(
                                "Library normalization requires nonnegative counts and nonzero rows"
                            )
                        x = np.log1p(x / x.sum(1, keepdims=True) * a.target_sum)
                    if not np.isfinite(x).all():
                        raise ValueError("Preprocessed expression contains NaN/Inf")
                    yield torch.from_numpy(x)

            if a.representation == "cells":
                out.mkdir(parents=True)
                value = np.lib.format.open_memmap(
                    out / "cell_embeddings.npy",
                    mode="w+",
                    dtype="float32",
                    shape=(n, model.encoder.latent_mu.out_features),
                )
                offset = 0
                with torch.inference_mode():
                    for x in batches():
                        result = model(x.to(a.device)).cpu().numpy()
                        value[offset : offset + len(result)] = result
                        offset += len(result)
                value.flush()
            else:
                value = contextual_gene_embeddings(model, batches()).numpy()
            cell_names = data.obs_names[:n].tolist()
        finally:
            data.file.close()
    if a.representation != "cells":
        out.mkdir(parents=True)
    name = {
        "cells": "cell_embeddings",
        "static": "gene_emb_encoder",
        "contextual": "gene_emb_jacobian",
    }[a.representation]
    if a.representation != "cells":
        np.save(out / f"{name}.npy", value)
    (out / "gene_names.txt").write_text("\n".join(model.genes) + "\n", encoding="utf-8")
    if a.representation != "cells":
        (out / f"{name}_gene_names.txt").write_text("\n".join(model.genes) + "\n", encoding="utf-8")
    if a.representation != "static":
        (out / "cell_ids.txt").write_text("\n".join(cell_names) + "\n", encoding="utf-8")
    metadata["shape"] = list(value.shape)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {name}: {value.shape} to {out}")


if __name__ == "__main__":
    main()
