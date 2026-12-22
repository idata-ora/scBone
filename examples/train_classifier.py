# -*- coding: utf-8 -*-
"""Frozen scBone cell-type classifier with a shared 8:1:1 split.

The split file must be reused for every model so that model comparisons use
identical train, validation and test cells.
"""

import argparse
import gc
import json
import math
import os
import pickle as pkl
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.distributed as dist
import yaml
from scipy.sparse import issparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model.config import scBoneConfig
from model.model import RNA_ENCODER
from scbone.checkpoints import load_checkpoint
from scbone.splits import indices_from_cell_ids


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    parser.add_argument(
        "--trusted-checkpoint",
        action="store_true",
        help="Allow legacy pickle loading only for an author-trusted checkpoint",
    )
    parser.add_argument(
        "--trusted-legacy-split",
        action="store_true",
        help="Allow object arrays only in a trusted, locally generated legacy split",
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--grad_acc", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--config_path", type=str, default=str(REPO_ROOT / "script" / "pretrain.yaml")
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="scBone")
    parser.add_argument("--h_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--train_encoder_norms",
        "--unfreeze_encoder",
        dest="unfreeze_encoder",
        action="store_true",
        help="Train encoder normalization affine parameters only, not the entire encoder. Default non-affine LayerNorm has none.",
    )

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--label_col", type=str, default="celltype")
    parser.add_argument("--ckpt_dir", type=str, default="results/classifier")
    parser.add_argument(
        "--split_file",
        type=str,
        required=True,
        help="Shared .npz file. Create once and reuse for every model.",
    )

    parser.add_argument(
        "--x_source",
        type=str,
        default="X",
        choices=["X", "raw", "layer"],
        help="Expression source. 'layer' uses --layer_name.",
    )
    parser.add_argument("--layer_name", type=str, default="")
    parser.add_argument(
        "--normalize",
        type=str,
        default="none",
        choices=["none", "library_log1p"],
        help="Default none passes the h5ad expression values unchanged.",
    )
    parser.add_argument("--target_sum", type=float, default=1e4)
    parser.add_argument("--n_features", type=int, default=19264)
    parser.add_argument(
        "--gene_vocab_path",
        type=str,
        default=str(REPO_ROOT / "OS_scRNA_gene_index.19264.tsv"),
        help="Text, CSV or NPY file containing the 19,264 genes in scBone input order.",
    )
    parser.add_argument(
        "--min_class_cells",
        type=int,
        default=10,
        help="Minimum cells required for a class to enter an 8:1:1 split.",
    )
    args = parser.parse_args()
    for key in ("epoch", "batch_size", "grad_acc", "n_features", "h_dim", "min_class_cells"):
        if getattr(args, key) < 1:
            parser.error(f"--{key} must be positive")
    if args.patience < 0 or args.num_workers < 0:
        parser.error("patience and num_workers must be nonnegative")
    if not math.isfinite(args.target_sum) or args.target_sum <= 0:
        parser.error("target_sum must be finite and positive")
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_master():
    return int(os.environ.get("RANK", "0")) == 0


def setup_distributed(args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This legacy distributed classifier requires CUDA/NCCL; run with torchrun --nproc_per_node=1 or more GPUs"
        )
    local_rank = args.local_rank
    if local_rank < 0:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, torch.device("cuda", local_rank), dist.get_world_size()


def reduce_mean(value, device, world_size):
    tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return (tensor / world_size).item()


def gather_tensor(tensor):
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return torch.cat(gathered, dim=0)


def read_gene_vocabulary(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".npy":
        genes = np.load(path, allow_pickle=False)
    else:
        separator = "\t" if path.suffix.lower() == ".tsv" else ","
        table = pd.read_csv(path, sep=separator, header=None, dtype=str, comment="#")
        table = table.dropna(axis=1, how="all")
        if table.shape[1] == 0:
            raise ValueError(f"No gene column found in {path}")
        candidates = []
        for column in table.columns:
            values = table[column].fillna("").astype(str).str.strip()
            nonempty = values[values != ""]
            numeric_fraction = nonempty.str.fullmatch(r"[0-9]+(?:\\.[0-9]+)?").mean()
            header_score = int(
                values.iloc[0].lower() in {"gene", "gene_id", "gene_name", "symbol", "gene_symbol"}
            )
            candidates.append(
                (header_score, -float(numeric_fraction), int(nonempty.nunique()), column)
            )
        selected = max(candidates)[-1]
        genes = table[selected].fillna("").astype(str).str.strip().to_numpy()
        if len(genes) > 0 and genes[0].lower() in {
            "gene",
            "gene_id",
            "gene_name",
            "symbol",
            "gene_symbol",
        }:
            genes = genes[1:]
    genes = np.asarray(genes, dtype=str)
    genes = np.asarray([gene.strip() for gene in genes if gene.strip()], dtype=str)
    if len(np.unique(genes)) != len(genes):
        raise ValueError(f"Gene vocabulary contains duplicated gene names: {path}")
    return genes


def load_expression(adata, args):
    if args.x_source == "X":
        matrix = adata.X
        gene_names = adata.var_names.astype(str).to_numpy()
    elif args.x_source == "raw":
        if adata.raw is None:
            raise ValueError("--x_source raw requested, but adata.raw is empty")
        matrix = adata.raw.X
        gene_names = adata.raw.var_names.astype(str).to_numpy()
    else:
        if not args.layer_name or args.layer_name not in adata.layers:
            raise ValueError(f"Missing adata.layers['{args.layer_name}']")
        matrix = adata.layers[args.layer_name]
        gene_names = adata.var_names.astype(str).to_numpy()

    if issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expression matrix must be 2D, got {matrix.shape}")
    expected_genes = read_gene_vocabulary(args.gene_vocab_path)
    if len(expected_genes) != args.n_features:
        raise ValueError(
            f"Gene vocabulary has {len(expected_genes)} genes, expected {args.n_features}"
        )
    if len(np.unique(gene_names)) != len(gene_names):
        raise ValueError(
            "adata.var_names contains duplicated genes. Deduplicate genes before running."
        )
    gene_to_column = {gene: index for index, gene in enumerate(gene_names)}
    missing_genes = [gene for gene in expected_genes if gene not in gene_to_column]
    reordered = np.zeros((matrix.shape[0], args.n_features), dtype=np.float32)
    present_positions = [
        (target_index, gene_to_column[gene])
        for target_index, gene in enumerate(expected_genes)
        if gene in gene_to_column
    ]
    if present_positions:
        target_columns = np.asarray([item[0] for item in present_positions], dtype=np.int64)
        source_columns = np.asarray([item[1] for item in present_positions], dtype=np.int64)
        reordered[:, target_columns] = matrix[:, source_columns]
    matrix = reordered
    if not np.isfinite(matrix).all():
        raise ValueError("Expression matrix contains NaN or Inf values")

    if not present_positions:
        raise ValueError("No model genes match the input identifiers")
    if args.normalize == "library_log1p":
        library_size = matrix.sum(axis=1, keepdims=True)
        if (matrix < 0).any() or (library_size <= 0).any():
            raise ValueError("Library normalization requires nonnegative counts and nonzero rows")
        matrix = np.log1p(matrix / library_size * args.target_sum)
        if not np.isfinite(matrix).all():
            raise ValueError("Normalized expression contains NaN or Inf")
    if is_master() and missing_genes:
        print(f"Zero-padded {len(missing_genes)} genes absent from the h5ad")
    return torch.from_numpy(matrix)


def make_or_load_split(labels, cell_ids, split_path, seed, trusted_legacy=False):
    split_path = Path(split_path)
    cell_ids = np.asarray(cell_ids, dtype=str)
    if cell_ids.ndim != 1 or len(cell_ids) != len(labels) or not pd.Index(cell_ids).is_unique:
        raise ValueError("Shared splits require one unique cell identifier per labeled row")
    if is_master() and not split_path.exists():
        split_path.parent.mkdir(parents=True, exist_ok=True)
        all_indices = np.arange(labels.shape[0], dtype=np.int64)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
        train_valid_pos, test_pos = next(splitter.split(all_indices, labels))
        valid_fraction_in_train_valid = 1.0 / 9.0
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=valid_fraction_in_train_valid,
            random_state=seed + 1,
        )
        train_pos, valid_pos = next(splitter.split(train_valid_pos, labels[train_valid_pos]))
        train_final = train_valid_pos[train_pos]
        valid_final = train_valid_pos[valid_pos]
        expected_classes = set(np.unique(labels).tolist())
        for split_name, split_indices in {
            "train": train_final,
            "valid": valid_final,
            "test": test_pos,
        }.items():
            observed_classes = set(np.unique(labels[split_indices]).tolist())
            if observed_classes != expected_classes:
                raise ValueError(
                    f"{split_name} does not contain every class. Increase "
                    "--min_class_cells or define a manual split."
                )
        np.savez_compressed(
            split_path,
            train_cell_ids=np.asarray(cell_ids[train_final], dtype=str),
            valid_cell_ids=np.asarray(cell_ids[valid_final], dtype=str),
            test_cell_ids=np.asarray(cell_ids[test_pos], dtype=str),
            n_cells=np.asarray([labels.shape[0]], dtype=np.int64),
            split_seed=np.asarray([seed], dtype=np.int64),
        )
    dist.barrier()
    try:
        with np.load(split_path, allow_pickle=False) as stored:
            split_values = {key: stored[key] for key in stored.files}
    except ValueError as exc:
        if "Object arrays cannot be loaded" not in str(exc) or not trusted_legacy:
            raise ValueError(
                "Invalid split file. Object-array legacy splits require explicit "
                "--trusted-legacy-split; new splits use non-pickled string arrays."
            ) from exc
        with np.load(split_path, allow_pickle=True) as stored:
            split_values = {key: stored[key] for key in stored.files}
    return indices_from_cell_ids(split_values, cell_ids)


class SCDataset(Dataset):
    def __init__(self, x_data, c_data, labels, cell_indices):
        self.x_data = x_data
        self.c_data = c_data
        self.labels = labels
        self.cell_indices = torch.as_tensor(cell_indices, dtype=torch.long)

    def __getitem__(self, index):
        return (
            self.x_data[index],
            self.c_data[index],
            self.labels[index],
            self.cell_indices[index],
        )

    def __len__(self):
        return self.x_data.shape[0]


class ClassificationHead(nn.Module):
    def __init__(self, in_dim, h_dim, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class scBoneClassifier(nn.Module):
    def __init__(self, encoder, latent_dim, n_classes, h_dim, dropout, unfreeze_encoder):
        super().__init__()
        self.encoder = encoder
        self.classifier = ClassificationHead(latent_dim, h_dim, n_classes, dropout)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        if unfreeze_encoder:
            for module in self.encoder.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
                    for parameter in module.parameters():
                        parameter.requires_grad = True
        self.unfreeze_encoder = unfreeze_encoder

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        if self.unfreeze_encoder and mode:
            for module in self.encoder.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
                    module.train()
        return self

    def forward(self, x, covariates):
        if self.unfreeze_encoder:
            mu, _, _ = self.encoder(x, covariates)
        else:
            with torch.no_grad():
                mu, _, _ = self.encoder(x, covariates)
            mu = mu.detach()
        return self.classifier(mu)


def load_encoder(args, config):
    latent_dim = config.model.latent_dim
    encoder = RNA_ENCODER(
        feature_dim=args.n_features,
        cov=0,
        hidden_dim=config.model.hidden_dims,
        latent_dim=latent_dim,
        batchnorm=config.model.batchnorm,
        layernorm=config.model.layernorm,
        activation=getattr(nn, config.model.activation, nn.LeakyReLU)(),
        dropout_rate=config.model.dropout_rate,
        var_eps=config.model.var_eps,
    )
    checkpoint = load_checkpoint(args.ckpt_path, trusted=args.trusted_checkpoint)
    state_dict = {
        k.removeprefix("module."): v for k, v in checkpoint.get("state_dict", checkpoint).items()
    }
    checkpoint_genes = checkpoint.get("gene_names") or checkpoint.get("hyper_parameters", {}).get(
        "gene_names"
    )
    if checkpoint_genes and tuple(checkpoint_genes) != tuple(
        read_gene_vocabulary(args.gene_vocab_path)
    ):
        raise ValueError("Gene vocabulary order differs from checkpoint")
    encoder_state = {
        key[len("sample_encoder.") :]: value
        for key, value in state_dict.items()
        if key.startswith("sample_encoder.")
    }
    if not encoder_state:
        raise KeyError("No sample_encoder.* keys found in checkpoint")
    encoder.load_state_dict(encoder_state, strict=True)
    del checkpoint, state_dict, encoder_state
    gc.collect()
    return encoder, latent_dim


def evaluate(model, loader, dataset_size, loss_fn, device, labels, class_names):
    model.eval()
    local_loss = 0.0
    local_steps = 0
    predictions = []
    truths = []
    cell_ids = []
    with torch.no_grad():
        for x_batch, c_batch, y_batch, id_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            c_batch = c_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(x_batch, c_batch)
            local_loss += loss_fn(logits, y_batch).item()
            local_steps += 1
            predictions.append(logits.argmax(dim=1).detach())
            truths.append(y_batch.detach())
            cell_ids.append(id_batch.detach().to(device))

    # DistributedSampler pads the final shard when dataset_size is not
    # divisible by world_size. Gather all rows and remove padded duplicates
    # by the original cell index before computing metrics.
    pred = gather_tensor(torch.cat(predictions))
    true = gather_tensor(torch.cat(truths))
    ids = gather_tensor(torch.cat(cell_ids))
    mean_loss = reduce_mean(local_loss / max(local_steps, 1), device, dist.get_world_size())
    if not is_master():
        return mean_loss, None

    result_df = pd.DataFrame(
        {
            "cell_index": ids.cpu().numpy().astype(int),
            "true_label": true.cpu().numpy().astype(int),
            "predicted_label": pred.cpu().numpy().astype(int),
        }
    )
    result_df = result_df.drop_duplicates("cell_index", keep="first")
    result_df = result_df.sort_values("cell_index")
    if len(result_df) != dataset_size:
        raise RuntimeError(f"Expected {dataset_size} unique evaluation cells, got {len(result_df)}")
    true_np = result_df["true_label"].to_numpy(dtype=int)
    pred_np = result_df["predicted_label"].to_numpy(dtype=int)
    metrics = {
        "loss": mean_loss,
        "accuracy": accuracy_score(true_np, pred_np),
        "precision_macro": precision_score(
            true_np, pred_np, labels=labels, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            true_np, pred_np, labels=labels, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(true_np, pred_np, labels=labels, average="macro", zero_division=0),
    }
    matrix = confusion_matrix(true_np, pred_np, labels=labels)
    metrics["confusion_matrix"] = matrix
    class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
        true_np, pred_np, labels=labels, zero_division=0
    )
    metrics["class_metrics"] = pd.DataFrame(
        {
            "label": class_names,
            "precision": class_precision,
            "recall": class_recall,
            "f1": class_f1,
            "support": class_support,
        }
    )
    metrics["predictions"] = result_df
    return mean_loss, metrics


def save_summary(summary_csv, row):
    summary_csv = Path(summary_csv)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([row])
    if summary_csv.exists():
        old = pd.read_csv(summary_csv)
        duplicate = (
            old["model_name"].astype(str).eq(str(row["model_name"]))
            & old["data_path"].astype(str).eq(str(row["data_path"]))
            & old["label_col"].astype(str).eq(str(row["label_col"]))
        )
        old = old[~duplicate]
        row_df = pd.concat([old, row_df], ignore_index=True)
    row_df.to_csv(summary_csv, index=False)


def main():
    args = parse_args()
    local_rank, device, world_size = setup_distributed(args)
    seed_all(args.seed)
    master = is_master()

    run_root = Path(args.ckpt_dir)
    run_dir_holder = [""]
    if master:
        run_dir = run_root / f"{args.model_name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir_holder[0] = str(run_dir)
    dist.broadcast_object_list(run_dir_holder, src=0)
    run_dir = Path(run_dir_holder[0])
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config_path, "r") as handle:
        config = scBoneConfig(**yaml.safe_load(handle))

    adata = sc.read_h5ad(args.data_path)
    if args.label_col not in adata.obs.columns:
        raise KeyError(f"Missing label column: {args.label_col}")
    valid_label = adata.obs[args.label_col].notna().to_numpy()
    labels_as_text = adata.obs[args.label_col].astype(str).to_numpy()
    initial_counts = pd.Series(labels_as_text[valid_label]).value_counts()
    retained_names = initial_counts[initial_counts >= args.min_class_cells].index.to_numpy()
    keep_cells = valid_label & np.isin(labels_as_text, retained_names)
    excluded_counts = initial_counts[initial_counts < args.min_class_cells]
    adata = adata[keep_cells].copy()
    if adata.n_obs == 0:
        raise ValueError("No cells remain after label quality control")
    label_names, labels = np.unique(
        adata.obs[args.label_col].astype(str).to_numpy(), return_inverse=True
    )
    labels = labels.astype(np.int64)
    cell_ids = adata.obs_names.astype(str).to_numpy()
    x_all = load_expression(adata, args)
    covariates = torch.zeros((x_all.shape[0], 1), dtype=torch.float32)
    train_idx, valid_idx, test_idx = make_or_load_split(
        labels, cell_ids, args.split_file, args.seed, args.trusted_legacy_split
    )

    if master:
        with open(run_dir / "label_dict.pkl", "wb") as handle:
            pkl.dump(label_names, handle)
        with open(run_dir / "run_config.json", "w") as handle:
            json.dump(vars(args), handle, indent=2)
        excluded_counts.rename_axis("label").rename("n_cells").to_csv(
            run_dir / "excluded_labels.csv", header=True
        )
        split_record = {
            "train": train_idx.tolist(),
            "valid": valid_idx.tolist(),
            "test": test_idx.tolist(),
        }
        with open(run_dir / "split_sizes.json", "w") as handle:
            json.dump({key: len(value) for key, value in split_record.items()}, handle, indent=2)
        split_counts = (
            pd.concat(
                [
                    pd.Series(labels[train_idx])
                    .map(dict(enumerate(label_names)))
                    .value_counts()
                    .rename("train"),
                    pd.Series(labels[valid_idx])
                    .map(dict(enumerate(label_names)))
                    .value_counts()
                    .rename("valid"),
                    pd.Series(labels[test_idx])
                    .map(dict(enumerate(label_names)))
                    .value_counts()
                    .rename("test"),
                ],
                axis=1,
            )
            .fillna(0)
            .astype(int)
        )
        split_counts.index.name = "label"
        split_counts.to_csv(run_dir / "split_class_counts.csv")

    train_dataset = SCDataset(
        x_all[train_idx], covariates[train_idx], torch.from_numpy(labels[train_idx]), train_idx
    )
    valid_dataset = SCDataset(
        x_all[valid_idx], covariates[valid_idx], torch.from_numpy(labels[valid_idx]), valid_idx
    )
    test_dataset = SCDataset(
        x_all[test_idx], covariates[test_idx], torch.from_numpy(labels[test_idx]), test_idx
    )
    train_sampler = DistributedSampler(train_dataset, shuffle=True, seed=args.seed)
    valid_sampler = DistributedSampler(valid_dataset, shuffle=False)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_dataset, sampler=train_sampler, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, sampler=valid_sampler, **loader_kwargs)
    test_loader = DataLoader(test_dataset, sampler=test_sampler, **loader_kwargs)

    counts = np.bincount(labels[train_idx], minlength=len(label_names)).astype(np.float32)
    weights = np.zeros_like(counts, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = len(train_idx) / (len(label_names) * counts[nonzero])
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))

    encoder, latent_dim = load_encoder(args, config)
    model = scBoneClassifier(
        encoder, latent_dim, len(label_names), args.h_dim, args.dropout, args.unfreeze_encoder
    ).to(device)

    if is_master():
        trainable_params = 0
        all_params = 0
        all_bytes = 0
        trainable_bytes = 0

        for name, parameter in model.named_parameters():
            # print(f"    ALL: {name}")

            parameter_count = parameter.numel()
            parameter_bytes = parameter_count * parameter.element_size()

            all_params += parameter_count
            all_bytes += parameter_bytes

            if parameter.requires_grad:
                trainable_params += parameter_count
                trainable_bytes += parameter_bytes

        print(
            f">>> trainable: {trainable_params:,} "
            f"({trainable_bytes / 1024**2:.2f} MB) || "
            f"all: {all_params:,} "
            f"({all_bytes / 1024**2:.2f} MB) || "
            f"trainable%: "
            f"{100.0 * trainable_params / max(all_params, 1):.2f}%"
        )

    model = DDP(
        model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
    )
    optimizer = Adam((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epoch, 1), eta_min=1e-6
    )

    best_f1 = -np.inf
    best_path = run_dir / f"{args.model_name}_best.pth"
    stop = False
    patience_count = 0
    for epoch in range(1, args.epoch + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0
        iterator = tqdm(train_loader, disable=not master, desc=f"{args.model_name} train {epoch}")
        for batch_number, (x_batch, c_batch, y_batch, _) in enumerate(iterator, start=1):
            x_batch = x_batch.to(device, non_blocking=True)
            c_batch = c_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            sync_step = batch_number % args.grad_acc == 0 or batch_number == len(train_loader)
            context = model.no_sync() if not sync_step else torch.enable_grad()
            with context:
                logits = model(x_batch, c_batch)
                window_start = ((batch_number - 1) // args.grad_acc) * args.grad_acc
                window_size = min(args.grad_acc, len(train_loader) - window_start)
                loss = loss_fn(logits, y_batch) / window_size
                loss.backward()
            if sync_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1e6)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item() * window_size
            steps += 1
        train_loss = reduce_mean(running_loss / max(steps, 1), device, world_size)
        scheduler.step()
        _, valid_result = evaluate(
            model,
            valid_loader,
            len(valid_dataset),
            loss_fn,
            device,
            np.arange(len(label_names)),
            label_names,
        )
        if master:
            current_f1 = valid_result["macro_f1"]
            print(f"epoch={epoch} train_loss={train_loss:.6f} valid_f1={current_f1:.6f}")
            if current_f1 > best_f1:
                best_f1 = current_f1
                patience_count = 0
                torch.save(
                    {
                        "model_state_dict": model.module.state_dict(),
                        "epoch": epoch,
                        "valid_macro_f1": best_f1,
                    },
                    best_path,
                )
            else:
                patience_count += 1
                if patience_count > args.patience:
                    stop = True
        stop_tensor = torch.tensor([int(stop)], device=device)
        dist.broadcast(stop_tensor, src=0)
        if bool(stop_tensor.item()):
            break
        dist.barrier()

    dist.barrier()
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.module.load_state_dict(checkpoint["model_state_dict"])
    _, test_result = evaluate(
        model,
        test_loader,
        len(test_dataset),
        loss_fn,
        device,
        np.arange(len(label_names)),
        label_names,
    )

    if master:
        summary_csv = run_root / "test_metrics_summary.csv"
        matrix = test_result["confusion_matrix"]
        matrix_df = pd.DataFrame(matrix, index=label_names, columns=label_names)
        matrix_df.index.name = "true_label"
        matrix_df.to_csv(run_dir / "test_confusion_matrix.csv")
        test_result["predictions"].to_csv(run_dir / "test_predictions.csv", index=False)
        test_result["class_metrics"].to_csv(run_dir / "test_class_metrics.csv", index=False)
        long_cm = pd.DataFrame(
            [
                {
                    "model_name": args.model_name,
                    "true_label": label_names[i],
                    "predicted_label": label_names[j],
                    "count": int(matrix[i, j]),
                }
                for i in range(matrix.shape[0])
                for j in range(matrix.shape[1])
            ]
        )
        long_cm_path = Path(summary_csv).with_name(Path(summary_csv).stem + "_confusion_long.csv")
        if long_cm_path.exists():
            old_long_cm = pd.read_csv(long_cm_path)
            old_long_cm = old_long_cm[old_long_cm["model_name"].astype(str) != str(args.model_name)]
            long_cm = pd.concat([old_long_cm, long_cm], ignore_index=True)
        long_cm.to_csv(long_cm_path, index=False)
        summary_row = {
            "model_name": args.model_name,
            "data_path": args.data_path,
            "label_col": args.label_col,
            "n_cells": len(labels),
            "n_classes": len(label_names),
            "n_train": len(train_idx),
            "n_valid": len(valid_idx),
            "n_test": len(test_idx),
            "accuracy": test_result["accuracy"],
            "precision_macro": test_result["precision_macro"],
            "recall_macro": test_result["recall_macro"],
            "macro_f1": test_result["macro_f1"],
            "label_order_json": json.dumps(label_names.tolist(), ensure_ascii=False),
            "confusion_matrix_json": json.dumps(matrix.tolist()),
            "run_dir": str(run_dir),
        }

        save_summary(summary_csv, summary_row)
        print(json.dumps(summary_row, indent=2, ensure_ascii=False))
        print(f"Test summary written to: {summary_csv}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
