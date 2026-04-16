"""Load raw SDWPF-style CSV, clean, min–max scale, save processed.npz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wind_forecast.config import DataConfig, DEFAULT_TRAIN
from wind_forecast.load_data import chronological_split_indices, load_sdwpf_power_series
from wind_forecast.preprocess import clean_power_series, minmax_fit_transform_train
from wind_forecast.splits import compute_window_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="", help="override CSV path")
    args = ap.parse_args()
    dcfg = DataConfig()
    csv_path = Path(args.csv) if args.csv else dcfg.data_dir / dcfg.raw_csv_name
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}. Place SDWPF/Kaggle WPF data here or run scripts/make_example_csv.py."
        )

    power = load_sdwpf_power_series(csv_path, dcfg)
    power = clean_power_series(power, dcfg.rated_kw, dcfg.outlier_upper_frac)
    n = len(power)
    train_sl, val_sl, test_sl = chronological_split_indices(n, dcfg.train_ratio, dcfg.val_ratio)
    scaled, p_min, p_max = minmax_fit_transform_train(power, train_sl)

    tcfg = DEFAULT_TRAIN
    ws = compute_window_splits(
        n,
        tcfg.lookback,
        tcfg.horizon,
        train_sl.stop,
        val_sl.stop - val_sl.start,
    )

    out_npz = dcfg.data_dir / dcfg.processed_npz_name
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        power_kw=power.astype(np.float32),
        scaled=scaled.astype(np.float32),
        p_min=p_min,
        p_max=p_max,
        n_train=int(train_sl.stop),
        n_val=int(val_sl.stop - val_sl.start),
        lookback=tcfg.lookback,
        horizon=tcfg.horizon,
        train_t0=int(ws.train_start),
        train_t1=int(ws.train_end),
        val_t0=int(ws.val_start),
        val_t1=int(ws.val_end),
        test_t0=int(ws.test_start),
        test_t1=int(ws.test_end),
    )
    print(f"[OK] saved {out_npz}")
    print(
        f"  n={n}, train/val/test lengths={train_sl.stop}, {val_sl.stop - val_sl.start}, {n - test_sl.start}"
    )


if __name__ == "__main__":
    main()
