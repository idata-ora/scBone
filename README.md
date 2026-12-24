# scBone

scBone is a knowledge-induced single-cell foundation model for bone biology and
disease. It combines molecular priors with teacher-guided cellular knowledge
through coupled gene–cell variational learning.

## Installation

Use Python 3.10 or later. Install a PyTorch build appropriate for your CPU or CUDA
environment, then run from the repository root:

```bash
python -m pip install -e .
```

## Inputs and weights

- The ordered vocabulary, `OS_scRNA_gene_index.19264.tsv`, contains 19,264 genes and is sourced from [scFoundation](https://github.com/biomap-research/scFoundation/blob/main/OS_scRNA_gene_index.19264.tsv).
- Pretraining requires preprocessed expression matrices, gene-prior matrices and teacher embeddings.
- Representation extraction requires a compatible checkpoint, its architecture configuration and the original gene order.
- See [data formats](docs/data.md), [gene priors](gene_embedding/README.md) and [weights](checkpoints/README.md) for details.

## Extract representations

For `.h5ad` expression already on the training scale:

```bash
scbone-extract --checkpoint checkpoints/scBone_clean.pt \
  --config script/pretrain.yaml --gene-vocab OS_scRNA_gene_index.19264.tsv \
  --data data/query.h5ad --representation cells --output results/query_cells
```

| Representation | Output | Meaning |
|---|---|---|
| `cells` | `cell_embeddings.npy` | Cell posterior means (CCEs) |
| `static` | `gene_emb_encoder.npy` | Gene-specific encoder input-weight columns |
| `contextual` | `gene_emb_jacobian.npy` | Mean signed encoder Jacobians (CMEs) |

`static` does not require `--data`. Raw counts require an explicit
`--normalization library_log1p`; do not normalize log-transformed values again.

<!-- ## Pretraining

Set your input paths in `script/pretrain.yaml`:

```yaml
data:
  path:
    - "../data/bone_disease"
    - "../data/normal_bone"
```

```bash
python pretrain.py --config script/pretrain.yaml
``` -->


## Cell type classification

```bash
torchrun --standalone --nproc_per_node=1 examples/train_classifier.py \
  --ckpt_path checkpoints/scBone_clean.pt --data_path data/labels.h5ad \
  --label_col celltype --split_file data/shared_split.npz \
  --config_path script/pretrain.yaml --ckpt_dir results/classifier
```

The first run creates a stratified 8:1:1 split and the encoder is frozen by default.

## License

The code is distributed under the [MIT License](LICENSE). Third-party models,
datasets, descriptions and derived embedding assets retain their respective
licenses and access conditions.
