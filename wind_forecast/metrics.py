"""MAE, RMSE, MAPE (with power floor), R² — paper Equations."""

from __future__ import annotations

import numpy as np


def mae_rmse_mape_r2(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    mape_floor_kw: float = 10.0,
) -> dict[str, float]:
    y = np.asarray(y_true_kw, dtype=float).ravel()
    p = np.asarray(y_pred_kw, dtype=float).ravel()
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    mask = y > mape_floor_kw
    if np.any(mask):
        mape = float(100.0 * np.mean(np.abs((y[mask] - p[mask]) / y[mask])))
    else:
        mape = float("nan")
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}
