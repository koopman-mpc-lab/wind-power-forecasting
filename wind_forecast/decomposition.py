"""VMD (vmdpy) and EMD (PyEMD) helpers; enforce K modes for baseline parity."""

from __future__ import annotations

import numpy as np

from wind_forecast.config import VMDConfig


def vmd_decompose(signal: np.ndarray, cfg: VMDConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        u: (K, N) IMFs
        omega: (K,) final center frequencies (rad/sample approx., library-dependent)
    """
    cfg = cfg or VMDConfig()
    from vmdpy import VMD

    f = np.asarray(signal, dtype=float).ravel()
    u, u_hat, omega = VMD(
        f,
        cfg.alpha,
        cfg.tau,
        cfg.K,
        cfg.dc,
        cfg.init,
        cfg.tol,
    )
    # vmdpy returns u shape (K, N)
    omega_last = np.asarray(omega[-1], dtype=float).ravel()
    return u.astype(np.float64), omega_last


def emd_to_k_modes(signal: np.ndarray, K: int) -> np.ndarray:
    """
    EMD decomposition padded/truncated to exactly K modes for VMD-LSTM / EMD-LSTM.
    If fewer IMFs, pad with zeros; if more, sum extras into last mode.
    """
    from PyEMD import EMD

    f = np.asarray(signal, dtype=float).ravel()
    emd = EMD()
    imfs = emd.emd(f)
    if imfs is None or len(imfs) == 0:
        return np.zeros((K, len(f)), dtype=np.float64)
    imfs = np.asarray(imfs, dtype=np.float64)
    if imfs.shape[0] >= K:
        if imfs.shape[0] > K:
            tail = np.sum(imfs[K - 1 :], axis=0)
            imfs = np.vstack([imfs[: K - 1], tail.reshape(1, -1)])
        return imfs
    pad = K - imfs.shape[0]
    zeros = np.zeros((pad, imfs.shape[1]), dtype=np.float64)
    return np.vstack([imfs, zeros])
