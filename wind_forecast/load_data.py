"""Load SDWPF-style CSV and extract turbine #1 active power."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wind_forecast.config import DataConfig


def _find_power_column(df: pd.DataFrame) -> str:
    candidates = [
        "Patv",
        "power",
        "Power",
        "active_power",
        "ActivePower",
        "ActivePower(kW)",
        "Patv (kW)",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    lower = {col.lower(): col for col in df.columns}
    for key in ["patv", "activepower", "power"]:
        if key in lower:
            return lower[key]
    raise ValueError(
        "Could not detect active power column. "
        f"Columns present: {list(df.columns)}. "
        "Rename your power column to Patv or power."
    )


def _filter_turbine(df: pd.DataFrame, turbine_id: int) -> pd.DataFrame:
    for col in ["TurbID", "turbid", "TurbineID", "turbine_id", "TurbineId"]:
        if col in df.columns:
            return df[df[col] == turbine_id].copy()
    # Single-turbine file: no ID column
    return df.copy()


def load_sdwpf_power_series(csv_path: Path | str, cfg: DataConfig | None = None) -> np.ndarray:
    """
    Read CSV from Kaggle WPF / SDWPF-style layout, return1D active power (kW)
    for one turbine, sorted by time if a time column exists.
    """
    cfg = cfg or DataConfig()
    path = Path(csv_path)
    df = pd.read_csv(path)
    df = _filter_turbine(df, cfg.turbine_id)
    pcol = _find_power_column(df)
    for tcol in ["Time", "time", "Datetime", "timestamp", "Tm"]:
        if tcol in df.columns:
            df = df.sort_values(tcol)
            break
    power = df[pcol].to_numpy(dtype=float)
    return power


def chronological_split_indices(n: int, train_ratio: float, val_ratio: float) -> tuple[slice, slice, slice]:
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_sl = slice(0, n_train)
    val_sl = slice(n_train, n_train + n_val)
    test_sl = slice(n_train + n_val, n)
    return train_sl, val_sl, test_sl
