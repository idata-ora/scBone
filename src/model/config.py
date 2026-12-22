"""Validated configuration models for scBone training."""

from typing import Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(StrictConfigModel):
    path: str | List[str]
    gene_vocab_path: str | None = None
    batch_key: str = "batch"
    namespace_batches_by_file: bool = False
    categorical_covariate_keys: List[str] | None = None
    continuous_covariate_keys: List[str] | None = None
    split_column: str = "split"
    train_split_key: str = "train"
    val_split_key: str = "val"
    test_split_key: str | None = "test"
    external_feature_embeddings: Dict[str, str] | None = None
    check_scaling: bool = False
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = True
    persistent_workers: bool = False


class TeacherConfig(StrictConfigModel):
    lambda_kd_fd: float = Field(default=1.0, ge=0.0)
    dim_fd: int = Field(default=768, gt=0)
    process_dir_fd: str | List[str] = ""

    lambda_kd_print: float = Field(default=1.0, ge=0.0)
    dim_print: int = Field(default=424, gt=0)
    process_dir_print: str | List[str] = ""
    kd_warmup_epochs: int = Field(default=2, ge=0)


class ModelConfig(StrictConfigModel):
    hidden_dims: List[int] = Field(default_factory=lambda: [900, 400])
    latent_dim: int = Field(default=50, gt=0)
    dropout_rate: float = Field(default=0.1, ge=0.0, lt=1.0)
    batchnorm: bool = False
    layernorm: bool = True
    activation: str = "LeakyReLU"
    fusion_method: Literal["average", "MoE", "PoE"] = "average"
    var_eps: float = Field(default=1e-4, ge=0.0)
    batch_emb_dim: int = Field(default=16, gt=0)


class TrainingConfig(StrictConfigModel):
    seed: int = 42
    mode: Literal["direct", "beta_vae"] = "direct"
    max_epochs: int = Field(default=500, gt=0)
    batch_size: int = Field(default=128, gt=0)
    devices: int | str | List[int] = 1
    strategy: Literal["auto", "ddp", "ddp_find_unused_parameters_false"] = "auto"
    precision: str = "16-mixed"
    effective_batch_size: int | None = Field(default=256, gt=0)
    accumulate_grad_batches: int | None = Field(default=None, gt=0)

    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    warmup_steps: int = Field(default=5000, ge=0)
    warmup_start_factor: float = Field(default=0.01, gt=0.0, le=1.0)
    cosine_eta_min: float = Field(default=1e-5, ge=0.0)
    patience: int = Field(default=25, ge=0)
    gradient_clip_val: float = Field(default=1.0, ge=0.0)
    gradient_clip_algorithm: Literal["norm", "value"] = "norm"

    kl_start_step: int = Field(default=0, ge=0)
    kl_warmup_steps: int = Field(default=5000, ge=0)
    kl_max_weight: float = Field(default=1.0, ge=0.0)

    beta_start: float = 0.0
    beta_end: float = 1.0
    epochs_before_beta_warmup: int = Field(default=25, ge=0)
    beta_warmup_rate: float = Field(default=0.05, ge=0.0)

    fd_start_step: int = Field(default=15000, ge=0)
    fd_warmup_steps: int = Field(default=10000, ge=0)
    fd_max_weight: float = Field(default=200.0, ge=0.0)
    print_start_step: int = Field(default=30000, ge=0)
    print_warmup_steps: int = Field(default=10000, ge=0)
    print_max_weight: float = Field(default=100.0, ge=0.0)

    gamma: float = Field(default=0.05, ge=0.0)
    nonlinear_reconstruction_weight: float = Field(default=0.1, ge=0.0)
    metric_max_elements: int | None = Field(default=200000, gt=1)
    val_check_interval: float = Field(default=1.0, gt=0.0)

    pretrained_ckpt: str | None = None
    resume_ckpt: str | None = None
    allow_positional_batch_remap: bool = False
    trusted_checkpoints: bool = False


class OutputConfig(StrictConfigModel):
    save_dir: str = "./results"
    save_key: str = "X_scBone"
    save_top_k: int = 1
    logger_dir: str = "./logs"
    checkpoint_interval_hours: float = Field(default=0.0, ge=0.0)


class scBoneConfig(StrictConfigModel):
    data: DataConfig
    teacher: TeacherConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig


# Preserve the import path embedded in older author-produced checkpoints.
BoneFMConfig = scBoneConfig
