# Input contracts

## Expression and gene order

`data.path` is a directory of prepared `.h5ad` files. `adata.X` contains the expression
scale used in training; this loader does **not** normalize, log-transform or scale it.
Each file needs unique gene IDs in `var_names` and an `obs[batch_key]` batch label.

The reference vocabulary has 19,264 genes plus a `gene_name/index` header.


## Frozen teacher embeddings

For each expression `sample.h5ad`:

* `process_dir_fd/sample_scfoundation_emb.pt`: tensor (n_cells, 768).
* `process_dir_print/sample_scprint2_emb.pt`: tensor (n_cells, 424).
