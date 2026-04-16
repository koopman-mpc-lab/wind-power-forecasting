"""Train VMD-CBiLSTM-Attention (K sub-models) or ablation variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wind_forecast.config import DataConfig, DEFAULT_TRAIN, DEFAULT_VMD
from wind_forecast.metrics import mae_rmse_mape_r2
from wind_forecast.models.cbi_lstm_attn import CBiLSTMAttention, CBiLSTMAttentionConfig
from wind_forecast.models.baselines import StackedLSTM
from wind_forecast.preprocess import minmax_inverse
from wind_forecast.pytorch_data import UnivariateWindowDataset
from wind_forecast.training import fit_submodels_vmd, fit_torch_model, predict_vmd_sum, set_seed


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--no-vmd", action="store_true", help="ablation: single CBiLSTM-Attn on raw series")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--no-bi", action="store_true")
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--vmd-lstm", action="store_true", help="baseline: VMD + stacked LSTM per IMF")
    args = ap.parse_args()

    dcfg = DataConfig()
    tcfg = DEFAULT_TRAIN
    vcfg = DEFAULT_VMD
    z = np.load(dcfg.data_dir / dcfg.processed_npz_name, allow_pickle=False)
    dec = np.load(dcfg.data_dir / "decomposition.npz", allow_pickle=False)

    scaled = z["scaled"].astype(np.float32)
    p_min = float(z["p_min"])
    p_max = float(z["p_max"])
    lookback = int(z["lookback"])
    horizon = int(args.horizon)

    tr0, tr1 = int(z["train_t0"]), int(z["train_t1"])
    va0, va1 = int(z["val_t0"]), int(z["val_t1"])
    te0, te1 = int(z["test_t0"]), int(z["test_t1"])

    set_seed(args.seed)
    device = _device()

    if args.no_vmd:
        tr_ds = UnivariateWindowDataset(scaled, lookback, horizon, tr0, tr1)
        va_ds = UnivariateWindowDataset(scaled, lookback, horizon, va0, va1)
        te_ds = UnivariateWindowDataset(scaled, lookback, horizon, te0, te1)
        tr_ld = DataLoader(tr_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=False)
        va_ld = DataLoader(va_ds, batch_size=tcfg.batch_size, shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=tcfg.batch_size, shuffle=False)

        cfg = CBiLSTMAttentionConfig(
            lookback=lookback,
            horizon=horizon,
            conv1=tcfg.conv1_filters,
            conv2=tcfg.conv2_filters,
            kernel_size=tcfg.kernel_size,
            pool_size=tcfg.pool_size,
            lstm_hidden=tcfg.lstm_hidden,
            attn_heads=tcfg.attn_heads,
            dropout=tcfg.dropout,
            use_cnn=not args.no_cnn,
            bidirectional=not args.no_bi,
            use_attention=not args.no_attn,
        )
        model = CBiLSTMAttention(cfg).to(device)
        fit_torch_model(model, tr_ld, va_ld, device, tcfg.max_epochs, tcfg.lr, tcfg.early_stop_patience, horizon)
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in te_ld:
                xb = xb.to(device)
                preds.append(model(xb).cpu().numpy())
        pred_scaled = np.concatenate(preds, axis=0)
    else:
        u = dec["vmd_u"].astype(np.float32)
        if args.vmd_lstm:

            def build() -> torch.nn.Module:
                return StackedLSTM(lookback, horizon, hidden=tcfg.lstm_hidden, num_layers=2)
        else:

            def build() -> torch.nn.Module:
                cfg = CBiLSTMAttentionConfig(
                    lookback=lookback,
                    horizon=horizon,
                    conv1=tcfg.conv1_filters,
                    conv2=tcfg.conv2_filters,
                    kernel_size=tcfg.kernel_size,
                    pool_size=tcfg.pool_size,
                    lstm_hidden=tcfg.lstm_hidden,
                    attn_heads=tcfg.attn_heads,
                    dropout=tcfg.dropout,
                    use_cnn=not args.no_cnn,
                    bidirectional=not args.no_bi,
                    use_attention=not args.no_attn,
                )
                return CBiLSTMAttention(cfg)

        train_loaders = []
        val_loaders = []
        test_loaders = []
        for k in range(u.shape[0]):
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
            desc="VMD sub-models",
        )
        pred_scaled = predict_vmd_sum(models, test_loaders, device, horizon)

    # Targets on test (full signal, scaled)
    te_ds_full = UnivariateWindowDataset(scaled, lookback, horizon, te0, te1)
    y_list = [te_ds_full[i][1].numpy() for i in range(len(te_ds_full))]
    y_scaled = np.stack(y_list, axis=0)

    pred_kw = minmax_inverse(pred_scaled, p_min, p_max)
    y_kw = minmax_inverse(y_scaled, p_min, p_max)

    if horizon == 1:
        metrics = mae_rmse_mape_r2(y_kw.ravel(), pred_kw.ravel(), dcfg.mape_power_floor_kw)
    else:
        metrics = mae_rmse_mape_r2(y_kw.ravel(), pred_kw.ravel(), dcfg.mape_power_floor_kw)

    out_dir = Path(dcfg.project_root) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = []
    if args.no_vmd:
        tag.append("no_vmd")
    if args.no_cnn:
        tag.append("no_cnn")
    if args.no_bi:
        tag.append("no_bi")
    if args.no_attn:
        tag.append("no_attn")
    if args.vmd_lstm:
        tag.append("vmd_lstm")
    name = "vmd_cbilstm_attn" if not tag else "_".join(tag)
    res_path = out_dir / f"{name}_h{horizon}_seed{args.seed}.json"
    res_path.write_text(json.dumps({"metrics": metrics, "horizon": horizon, "seed": args.seed}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"[OK] wrote {res_path}")


if __name__ == "__main__":
    main()
