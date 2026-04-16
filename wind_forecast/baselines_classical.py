"""Persistence, ARIMA, SVR baselines."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR


def predict_persistence(train_series: np.ndarray, test_series: np.ndarray, lookback: int) -> np.ndarray:
    """One-step: last value in window (vectorized on test indices)."""
    # For test index t, prediction = series[t-1]
    return test_series[lookback - 1 : -1].copy()


def fit_predict_arima(
    train: np.ndarray,
    test_len: int,
) -> np.ndarray:
    """Auto ARIMA via statsmodels search (small grid); returns test-length vector."""
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller

    d = 0
    try:
        pval = adfuller(train, autolag="AIC")[1]
        if pval > 0.05:
            d = 1
    except Exception:
        d = 0

    best_aic = np.inf
    best_order = (1, d, 1)
    for p in range(0, 4):
        for q in range(0, 4):
            order = (p, d, q)
            try:
                model = ARIMA(train, order=order)
                res = model.fit(method_kwargs={"warn_convergence": False})
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_order = order
            except Exception:
                continue

    model = ARIMA(train, order=best_order)
    res = model.fit()
    fc = res.forecast(steps=test_len)
    return np.asarray(fc, dtype=float)


def fit_predict_svr(train_windows: np.ndarray, train_y: np.ndarray, test_windows: np.ndarray) -> np.ndarray:
    """RBF SVR with light grid search (paper: grid search)."""
    param_grid = {"C": [1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.001], "epsilon": [0.01, 0.1]}
    svr = SVR(kernel="rbf")
    gs = GridSearchCV(svr, param_grid, cv=3, n_jobs=-1, scoring="neg_mean_squared_error")
    gs.fit(train_windows, train_y.ravel())
    return gs.predict(test_windows)
