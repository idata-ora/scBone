"""Strict cell-encoder loading plus CCE, static-gene and Jacobian CME extraction."""

from pathlib import Path
from collections.abc import Mapping
import torch
from torch import nn
from model.model import RNA_ENCODER
from .genes import read_gene_vocabulary
from .checkpoints import load_checkpoint


class CellEncoder(nn.Module):
    def __init__(self, encoder, genes):
        super().__init__()
        self.encoder = encoder
        self.genes = tuple(genes)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x, covariates=None):
        if x.ndim != 2 or x.shape[1] != len(self.genes):
            raise ValueError("Expression columns must match the ordered model vocabulary")
        if self.encoder.cov:
            if covariates is None or covariates.shape != (x.shape[0], self.encoder.cov):
                raise ValueError("This checkpoint requires encoded non-batch covariates")
            x = torch.cat([x, covariates], dim=1)
        return self.encoder.latent_mu(self.encoder.enc_hidden(x))

    def static_gene_embeddings(self):
        first = next(m for m in self.encoder.enc_hidden.modules() if isinstance(m, nn.Linear))
        return first.weight[:, : len(self.genes)].T.detach().cpu()


def load_cell_encoder(checkpoint, *, config=None, gene_vocab=None, trusted=False, device="cpu"):
    """Load a full pretraining or tensor-only checkpoint; never silently partially load."""
    saved = load_checkpoint(checkpoint, trusted=trusted)
    hp = saved.get("hyper_parameters", {})
    if not isinstance(hp, Mapping):
        raise TypeError("Checkpoint hyper_parameters must be a dictionary")
    cfg = config if config is not None else hp.get("config")
    if isinstance(cfg, (str, Path)):
        import yaml

        cfg = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    if hasattr(cfg, "model_dump"):
        cfg = cfg.model_dump()
    elif hasattr(cfg, "dict"):
        cfg = cfg.dict()
    if not isinstance(cfg, Mapping):
        raise ValueError("Architecture config missing; provide the YAML used during training")
    model_cfg = dict(cfg.get("model", cfg))
    if not {"hidden_dims", "latent_dim"}.issubset(model_cfg):
        raise ValueError("Architecture requires model.hidden_dims and model.latent_dim")
    embedded = saved.get("gene_names") or hp.get("gene_names")
    genes = read_gene_vocabulary(gene_vocab) if gene_vocab is not None else embedded
    if not genes:
        raise ValueError("Gene order missing; provide the actual ordered training gene vocabulary")
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate vocabulary genes")
    if embedded and tuple(embedded) != tuple(genes):
        raise ValueError("Provided vocabulary order differs from checkpoint metadata")
    raw = saved.get("state_dict", saved.get("model_state_dict", saved))
    raw = {k.removeprefix("module."): v for k, v in raw.items()}
    state = {
        k.removeprefix("sample_encoder."): v
        for k, v in raw.items()
        if k.startswith("sample_encoder.")
    }
    if not state:
        raise ValueError("No sample_encoder.* weights found; use a pretraining checkpoint")
    cov = int(hp.get("n_covariates", 0))
    encoder = RNA_ENCODER(
        feature_dim=len(genes),
        cov=cov,
        hidden_dim=model_cfg["hidden_dims"],
        latent_dim=model_cfg["latent_dim"],
        batchnorm=model_cfg.get("batchnorm", False),
        layernorm=model_cfg.get("layernorm", True),
        activation=getattr(nn, model_cfg.get("activation", "LeakyReLU"))(),
        dropout_rate=model_cfg.get("dropout_rate", 0.1),
        var_eps=model_cfg.get("var_eps", 1e-4),
    )
    encoder.load_state_dict(state, strict=True)
    return CellEncoder(encoder, genes).to(device)


def contextual_gene_embeddings(model, batches):
    """Mean signed d(mu)/d(expression), returned as genes x latent dimensions.

    Batches must use identical training gene order and expression preprocessing.
    Compute on the selected biological context; no graph-prior vectors substituted.
    """
    model.eval()
    device = next(model.parameters()).device
    total, count = None, 0
    for batch in batches:
        x = batch.to(device).detach().requires_grad_(True)
        with torch.enable_grad():
            mu = model(x)
            if total is None:
                total = torch.zeros(len(model.genes), mu.shape[1], dtype=torch.float64)
            for d in range(mu.shape[1]):
                grad = torch.autograd.grad(mu[:, d].sum(), x, retain_graph=d + 1 < mu.shape[1])[0]
                total[:, d] += grad.detach().sum(0).cpu().double()
        count += x.shape[0]
    if not count:
        raise ValueError("No cells provided")
    return (total / count).float()
