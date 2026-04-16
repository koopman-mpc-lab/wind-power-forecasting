"""Outlier handling, interpolation, and min–max scaling (training fit only)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _linear_interpolate_1d(x: np.ndarray) -> np.ndarray:
    """Interpolate NaN values in a 1D array using linear interpolation."""
    s = pd.Series(x.astype(float))
    return s.interpolate(method="linear", limit_direction="both").to_numpy()


def clean_power_series(
    power_kw: np.ndarray,
    rated_kw: float,
    upper_frac: float = 0.05,
) -> np.ndarray:
    """
    Flag negative power or power above rated*(1+upper_frac) as invalid,
    set to NaN, then linear interpolate (paper preprocessing).
    """
    p = power_kw.astype(float).copy()
    upper = rated_kw * (1.0 + upper_frac)
    bad = (p < 0.0) | (p > upper) | ~np.isfinite(p)
    p[bad] = np.nan
    return _linear_interpolate_1d(p)


def minmax_fit_transform_train(
    series: np.ndarray, train_slice: slice
) -> tuple[np.ndarray, float, float]:
    """Apply Equation (normalize): use train-only P_min, P_max; transform full series."""
    train = series[train_slice].astype(float)
    p_min = float(np.min(train))
    p_max = float(np.max(train))
    if p_max <= p_min:
        p_max = p_min + 1e-8
    scaled = (series.astype(float) - p_min) / (p_max - p_min)
    scaled = np.clip(scaled, 0.0, 1.0)
    return scaled, p_min, p_max


def minmax_inverse(scaled: np.ndarray, p_min: float, p_max: float) -> np.ndarray:
    return scaled * (p_max - p_min) + p_min
