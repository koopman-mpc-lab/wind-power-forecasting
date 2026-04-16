"""Hyperparameters and paths aligned with template.tex (Experiments section)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """SDWPF / Kaggle WPF-style CSV expectations."""

    # Default: user places CSV under project data/ folder
    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = project_root / "data"
    raw_csv_name: str = "sdwpf_turbine1.csv"
    processed_npz_name: str = "processed_turbine1.npz"
    turbine_id: int = 1
    rated_kw: float = 1500.0
    outlier_upper_frac: float = 0.05  # > rated * (1 + frac)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    mape_power_floor_kw: float = 10.0


@dataclass(frozen=True)
class VMDConfig:
    K: int = 8
    alpha: float = 2000.0
    tau: float = 0.0
    tol: float = 1e-7
    max_iter: int = 500
    dc: int = 0
    init: int = 1


@dataclass(frozen=True)
class TrainConfig:
    lookback: int = 72
    horizon: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    max_epochs: int = 200
    early_stop_patience: int = 15
    dropout: float = 0.2
    conv1_filters: int = 64
    conv2_filters: int = 128
    kernel_size: int = 3
    pool_size: int = 2
    lstm_hidden: int = 128
    attn_heads: int = 4
    num_runs: int = 5
    seed_base: int = 42
    device: str = "cuda"  # fallback to cpu in training if unavailable


DEFAULT_DATA = DataConfig()
DEFAULT_VMD = VMDConfig()
DEFAULT_TRAIN = TrainConfig()
