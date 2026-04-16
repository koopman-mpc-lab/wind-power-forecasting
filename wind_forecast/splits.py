"""Chronological window index ranges for train / val / test."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowSplit:
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


def compute_window_splits(n: int, lookback: int, horizon: int, n_train: int, n_val: int) -> WindowSplit:
    """
    Window ends at index t uses [t-lookback, t) and predicts [t, t+horizon).
    Train/val/test segments are contiguous in time [0,n_train), [n_train,n_train+n_val), ...
    """
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise ValueError("Invalid split sizes.")
    train_start = lookback
    train_end = n_train - horizon
    val_start = n_train + lookback
    val_end = n_train + n_val - horizon
    test_start = n_train + n_val + lookback
    test_end = n - horizon
    for name, a, b in [
        ("train", train_start, train_end),
        ("val", val_start, val_end),
        ("test", test_start, test_end),
    ]:
        if a > b:
            raise ValueError(f"Empty {name} window range: start={a}, end={b}")
    return WindowSplit(train_start, train_end, val_start, val_end, test_start, test_end)
