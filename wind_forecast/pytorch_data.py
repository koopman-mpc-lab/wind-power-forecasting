"""Sliding-window datasets for univariate or multi-IMF training."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class UnivariateWindowDataset(Dataset):
    """Windows from a single series; target is next H steps of the same series."""

    def __init__(
        self,
        series: np.ndarray,
        lookback: int,
        horizon: int,
        first_t: int,
        last_t: int,
    ):
        """
        series: shape (N,)
        For each window end index t in [first_t, last_t] (inclusive), inputs are
        series[t-lookback:t) and targets are series[t:t+horizon).
        """
        self.series = np.asarray(series, dtype=np.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.first_t = first_t
        self.last_t = last_t
        if last_t < first_t:
            raise ValueError("last_t must be >= first_t")

    def __len__(self) -> int:
        return self.last_t - self.first_t + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.first_t + idx
        x = self.series[t - self.lookback : t]
        y = self.series[t : t + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


class IMFWindowDataset(Dataset):
    """
    Each sample: K input windows (one per IMF) shape (K, lookback);
    target: vector of length horizon per IMF (K, horizon) for per-IMF MSE training,
    or summed target (horizon,) for joint reconstruction loss.
    """

    def __init__(
        self,
        imfs: np.ndarray,
        lookback: int,
        horizon: int,
        first_t: int,
        last_t: int,
        per_imf_target: bool = True,
    ):
        self.imfs = np.asarray(imfs, dtype=np.float32)
        self.K, self.N = self.imfs.shape
        self.lookback = lookback
        self.horizon = horizon
        self.first_t = first_t
        self.last_t = last_t
        self.per_imf_target = per_imf_target
        if last_t < first_t:
            raise ValueError("last_t must be >= first_t")

    def __len__(self) -> int:
        return self.last_t - self.first_t + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.first_t + idx
        x = np.stack([self.imfs[k, t - self.lookback : t] for k in range(self.K)], axis=0)
        if self.per_imf_target:
            y = np.stack([self.imfs[k, t : t + self.horizon] for k in range(self.K)], axis=0)
        else:
            full = np.sum(self.imfs[:, t : t + self.horizon], axis=0)
            y = full
        return torch.from_numpy(x), torch.from_numpy(y)
