"""EMD-LSTM baseline: K stacked LSTMs on EMD modes, sum outputs (paper setup)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wind_forecast.config import DataConfig, DEFAULT_TRAIN, DEFAULT_VMD
from wind_forecast.metrics import mae_rmse_mape_r2
from wind_forecast.models.baselines import StackedLSTM
from wind_forecast.preprocess import minmax_inverse
from wind_forecast.pytorch_data import UnivariateWindowDataset
from wind_forecast.training import fit_submodels_vmd, predict_vmd_sum, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=int, default=1)
    args = ap.parse_args()

    dcfg = DataConfig()
    tcfg = DEFAULT_TRAIN
    vcfg = DEFAULT_VMD
    z = np.load(dcfg.data_dir / dcfg.processed_npz_name, allow_pickle=False)
    dec = np.load(dcfg.data_dir / "decomposition.npz", allow_pickle=False)
    u = dec["emd_u"].astype(np.float32)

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

    def build() -> torch.nn.Module:
        return StackedLSTM(lookback, horizon, hidden=tcfg.lstm_hidden, num_layers=2)

    train_loaders = []
    val_loaders = []
    test_loaders = []
    for k in range(vcfg.K):
        s = u[k]
        train_loaders.append(
            DataLoader(
                UnivariateWindowDataset(s, lookback, horizon, tr0, tr1),
                batch_size=tcfg.batch_size,
                shuffle=True,
            )
        )
        val_loaders.append(
            DataLoader(
                UnivariateWindowDataset(s, lookback, horizon, va0, va1),
                batch_size=tcfg.batch_size,
                shuffle=False,
            )
        )
        test_loaders.append(
            DataLoader(
                UnivariateWindowDataset(s, lookback, horizon, te0, te1),
                batch_size=tcfg.batch_size,
                shuffle=False,
            )
        )

    models = fit_submodels_vmd(
        build,
        train_loaders,
        val_loaders,
        device,
        tcfg.max_epochs,
        tcfg.lr,
        tcfg.early_stop_patience,
        horizon,
        desc="EMD-LSTM",
    )
    pred_scaled = predict_vmd_sum(models, test_loaders, device, horizon)

    te_ds = UnivariateWindowDataset(scaled, lookback, horizon, te0, te1)
    y_scaled = np.stack([te_ds[i][1].numpy() for i in range(len(te_ds))], axis=0)
    pred_kw = minmax_inverse(pred_scaled, p_min, p_max)
    y_kw = minmax_inverse(y_scaled, p_min, p_max)
    metrics = mae_rmse_mape_r2(y_kw.ravel(), pred_kw.ravel(), dcfg.mape_power_floor_kw)

    out = Path(dcfg.project_root) / "runs" / f"emd_lstm_h{horizon}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
