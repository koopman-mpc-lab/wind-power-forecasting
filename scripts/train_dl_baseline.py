"""Train deep learning baselines on scaled univariate active power."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wind_forecast.config import DataConfig, DEFAULT_TRAIN
from wind_forecast.metrics import mae_rmse_mape_r2
from wind_forecast.models.baselines import (
    CNNLSTM,
    InformerStyleForecaster,
    MLPBaseline,
    StackedGRU,
    StackedLSTM,
    TransformerEncoderForecaster,
)
from wind_forecast.preprocess import minmax_inverse
from wind_forecast.pytorch_data import UnivariateWindowDataset
from wind_forecast.training import fit_torch_model, predict_loader, set_seed


def build_model(name: str, lookback: int, horizon: int) -> torch.nn.Module:
    n = name.lower()
    if n == "mlp":
        return MLPBaseline(lookback, horizon)
    if n == "lstm":
        return StackedLSTM(lookback, horizon, hidden=128, num_layers=2)
    if n == "gru":
        return StackedGRU(lookback, horizon, hidden=128, num_layers=2)
    if n == "cnn_lstm":
        return CNNLSTM(lookback, horizon, hidden=128)
    if n == "transformer":
        return TransformerEncoderForecaster(lookback, horizon, d_model=128, nhead=4, nlayers=2)
    if n == "informer":
        return InformerStyleForecaster(lookback, horizon, d_model=128, nhead=4, nlayers=2)
    raise ValueError(f"Unknown model {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=int, default=1)
    args = ap.parse_args()

    dcfg = DataConfig()
    tcfg = DEFAULT_TRAIN
    z = np.load(dcfg.data_dir / dcfg.processed_npz_name, allow_pickle=False)

    scaled = z["scaled"].astype(np.float32)
    p_min = float(z["p_min"])
    p_max = float(z["p_max"])
    lookback = int(z["lookback"])
    horizon = int(args.horizon)
    tr0, tr1 = int(z["train_t0"]), int(z["train_t1"])
    va0, va1 = int(z["val_t0"]), int(z["val_t1"])
    te0, te1 = int(z["test_t0"]), int(z["test_t1"])

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ld = DataLoader(
        UnivariateWindowDataset(scaled, lookback, horizon, tr0, tr1),
        batch_size=tcfg.batch_size,
        shuffle=True,
    )
    va_ld = DataLoader(
        UnivariateWindowDataset(scaled, lookback, horizon, va0, va1),
        batch_size=tcfg.batch_size,
        shuffle=False,
    )
    te_ld = DataLoader(
        UnivariateWindowDataset(scaled, lookback, horizon, te0, te1),
        batch_size=tcfg.batch_size,
        shuffle=False,
    )

    model = build_model(args.model, lookback, horizon)
    fit_torch_model(model, tr_ld, va_ld, device, tcfg.max_epochs, tcfg.lr, tcfg.early_stop_patience, horizon)
    pred_scaled = predict_loader(model, te_ld, device)

    te_ds = UnivariateWindowDataset(scaled, lookback, horizon, te0, te1)
    y_scaled = np.stack([te_ds[i][1].numpy() for i in range(len(te_ds))], axis=0)

    pred_kw = minmax_inverse(pred_scaled, p_min, p_max)
    y_kw = minmax_inverse(y_scaled, p_min, p_max)
    metrics = mae_rmse_mape_r2(y_kw.ravel(), pred_kw.ravel(), dcfg.mape_power_floor_kw)

    out = Path(dcfg.project_root) / "runs" / f"{args.model.lower()}_h{horizon}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics, "model": args.model, "horizon": horizon}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
