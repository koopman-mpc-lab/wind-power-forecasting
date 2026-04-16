"""Persistence, ARIMA, SVR baselines (paper Section 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wind_forecast.baselines_classical import fit_predict_arima, fit_predict_svr
from wind_forecast.config import DataConfig, DEFAULT_TRAIN
from wind_forecast.metrics import mae_rmse_mape_r2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["persistence", "arima", "svr"], required=True)
    args = ap.parse_args()

    dcfg = DataConfig()
    tcfg = DEFAULT_TRAIN
    z = np.load(dcfg.data_dir / dcfg.processed_npz_name, allow_pickle=False)
    power = z["power_kw"].astype(np.float64)
    scaled = z["scaled"].astype(np.float64)
    p_min = float(z["p_min"])
    p_max = float(z["p_max"])
    lookback = int(z["lookback"])
    horizon = int(z["horizon"])
    if horizon != 1:
        raise SystemExit("Classical baselines script currently supports horizon=1 only.")
    n_train = int(z["n_train"])
    te0, te1 = int(z["test_t0"]), int(z["test_t1"])

    train_seg = power[:n_train]

    if args.method == "persistence":
        preds_scaled = []
        y_scaled = []
        for t in range(te0, te1 + 1):
            preds_scaled.append(scaled[t - 1])
            y_scaled.append(scaled[t])
        pred_kw = np.asarray(preds_scaled) * (p_max - p_min) + p_min
        y_kw = np.asarray(y_scaled) * (p_max - p_min) + p_min
    elif args.method == "arima":
        fc_steps = len(scaled) - n_train
        fc = fit_predict_arima(train_seg, fc_steps)
        pred_kw_list = []
        y_kw_list = []
        for t in range(te0, te1 + 1):
            k = t - n_train
            pred_kw_list.append(fc[k])
            y_kw_list.append(power[t])
        pred_kw = np.asarray(pred_kw_list)
        y_kw = np.asarray(y_kw_list)
    else:
        tr0, tr1 = int(z["train_t0"]), int(z["train_t1"])
        te0, te1 = int(z["test_t0"]), int(z["test_t1"])
        X_tr = np.stack([scaled[t - lookback : t] for t in range(tr0, tr1 + 1)], axis=0)
        y_tr = np.array([scaled[t] for t in range(tr0, tr1 + 1)])
        X_te = np.stack([scaled[t - lookback : t] for t in range(te0, te1 + 1)], axis=0)
        y_te = np.array([scaled[t] for t in range(te0, te1 + 1)])
        pred_s = fit_predict_svr(X_tr, y_tr, X_te)
        pred_kw = pred_s * (p_max - p_min) + p_min
        y_kw = y_te * (p_max - p_min) + p_min

    metrics = mae_rmse_mape_r2(y_kw.ravel(), pred_kw.ravel(), dcfg.mape_power_floor_kw)
    out = Path(dcfg.project_root) / "runs" / f"{args.method}_h1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics, "method": args.method}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
