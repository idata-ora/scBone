## Gene priors

Each `.parquet` has columns `gene_id` (unique string IDs) and `embedding` (one numeric
vector per gene, constant width within a modality). All configured modalities must
cover the canonical genes. Original paper configuration:

| Config key | Original width | File |
|---|---:|---|
| gene_llm_gnn | 64 | gene_embedding_GNN.parquet |
| gene_v2 | 1536 | genept_ada_v2.parquet |
| gene_protein_v3 | 3072 | genept_protein_v3.parquet |

Please download [gene embeddings](https://drive.google.com/drive/folders/1dPP7RPHrR7WyVFc9N7FFdjPkz4xsoS7u?usp=sharing) into `gene_embedding/`.
