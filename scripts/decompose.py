"""Run VMD / EMD on scaled full series; save modes for sub-model training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wind_forecast.config import DataConfig, DEFAULT_VMD
from wind_forecast.decomposition import emd_to_k_modes, vmd_decompose


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=str, default="", help="processed .npz path")
    args = ap.parse_args()
    dcfg = DataConfig()
    path = Path(args.processed) if args.processed else dcfg.data_dir / dcfg.processed_npz_name
    z = np.load(path, allow_pickle=False)
    scaled = z["scaled"].astype(np.float64)

    vcfg = DEFAULT_VMD
    u_vmd, omega = vmd_decompose(scaled, vcfg)
    u_emd = emd_to_k_modes(scaled, vcfg.K)

    out = dcfg.data_dir / "decomposition.npz"
    np.savez(out, vmd_u=u_vmd.astype(np.float32), vmd_omega=omega, emd_u=u_emd.astype(np.float32))
    print(f"[OK] saved {out} VMD shape={u_vmd.shape}, EMD shape={u_emd.shape}")


if __name__ == "__main__":
    main()
