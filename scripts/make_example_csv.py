"""
Generate a toy CSV resembling SDWPF layout (TurbID + Patv) for pipeline smoke tests.
Replace with the real Kaggle WPF CSV for publication experiments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wind_forecast.config import DataConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="number of 10-min samples")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    cfg = DataConfig()
    out = Path(args.out) if args.out else cfg.data_dir / cfg.raw_csv_name
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t = np.arange(args.n, dtype=float)
    seasonal = 400.0 * np.sin(2 * np.pi * t / (6 * 24)) + 200.0 * np.sin(2 * np.pi * t / (24 * 3))
    noise = rng.normal(0.0, 80.0, size=args.n)
    ramp = 50.0 * np.tanh((t - args.n / 2) / 400.0)
    patv = np.clip(seasonal + noise + ramp + 300.0, 0.0, 1510.0)
    df = pd.DataFrame({"TurbID": cfg.turbine_id, "Patv": patv})
    df.to_csv(out, index=False)
    print(f"[OK] wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
