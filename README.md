# Wind Power Forecasting — VMD-CBiLSTM-Attention

A modular research codebase for short-term wind power forecasting using **Variational Mode Decomposition (VMD)** combined with a **Convolutional Bidirectional LSTM with Multi-Head Attention (CBiLSTM-Attention)** model. The architecture decomposes the raw power series into Intrinsic Mode Functions (IMFs), trains a dedicated sub-model on each IMF, and sums the predictions to reconstruct the final forecast.

---

## Architecture Overview

```
Raw Power Series
      │
      ▼
  Preprocessing  ──  outlier removal, linear interpolation, min-max scaling
      │
      ▼
    VMD / EMD  ──  decompose into K Intrinsic Mode Functions
      │
   ┌──┴──┐
  IMF₁  IMF₂  …  IMFₖ
   │      │          │
  Sub-model per IMF  (CBiLSTMAttention or StackedLSTM)
   └──────┴──────────┘
      │
   Σ predictions  ──  sum over all IMFs
      │
      ▼
  Final Forecast
```

**CBiLSTMAttention sub-model:**

```
Input (lookback window)
  → 1D-CNN feature extractor  (optional, controlled by use_cnn)
  → Bidirectional LSTM
  → Multi-Head Self-Attention  (optional, controlled by use_attn)
  → Linear projection  →  horizon output
```

---

## Repository Structure

```
.
├── wind_forecast/               # Core library package
│   ├── config.py                # Frozen dataclass configs (DataConfig, VMDConfig, TrainConfig)
│   ├── load_data.py             # SDWPF-style CSV loader + chronological split helpers
│   ├── preprocess.py            # Cleaning, outlier handling, min-max scaling
│   ├── decomposition.py         # VMD (vmdpy) and EMD (PyEMD) wrappers
│   ├── splits.py                # Sliding-window index generator (WindowSplit)
│   ├── pytorch_data.py          # PyTorch Dataset classes (univariate & IMF windows)
│   ├── training.py              # Training loop, early stopping, cosine LR, prediction utils
│   ├── metrics.py               # MAE, RMSE, MAPE, R²
│   ├── baselines_classical.py   # Persistence, ARIMA, SVR baselines
│   └── models/
│       ├── cbi_lstm_attn.py     # CBiLSTMAttention (proposed model)
│       └── baselines.py         # MLP, StackedLSTM, StackedGRU, CNN-LSTM, Transformer, Informer
├── scripts/                     # End-to-end experiment scripts
│   ├── make_example_csv.py      # Generate a synthetic SDWPF-like CSV for smoke tests
│   ├── preprocess.py            # CSV → cleaned + scaled .npz
│   ├── decompose.py             # .npz → VMD/EMD decomposition .npz
│   ├── train_vmd_cbilstm.py     # Train proposed VMD-CBiLSTM-Attention (+ ablations)
│   ├── train_emd_lstm.py        # Train EMD-LSTM baseline
│   ├── train_dl_baseline.py     # Train single DL baselines (MLP/LSTM/GRU/Transformer…)
│   └── run_classical_baselines.py  # Run Persistence / ARIMA / SVR
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Python 3.9 – 3.11 recommended. GPU is optional; the code auto-selects CUDA if available.

### 2. Prepare data

The code expects SDWPF-style CSV files with columns such as `TurbID`, `Day`, `Tmstamp`, and a power column (e.g. `Patv`).

**Option A — use your own data:** place CSVs under `data/` and edit `DataConfig` in `wind_forecast/config.py`.

**Option B — quick smoke test with synthetic data:**

```bash
python scripts/make_example_csv.py      # writes data/example_wind.csv
```

### 3. Preprocess

```bash
python scripts/preprocess.py
# writes data/processed_turbine1.npz
```

### 4. Decompose

```bash
python scripts/decompose.py
# writes data/decomposition.npz  (VMD + EMD modes)
```

### 5. Train the proposed model

```bash
# Full VMD-CBiLSTM-Attention
python scripts/train_vmd_cbilstm.py

# Ablation: remove CNN encoder
python scripts/train_vmd_cbilstm.py --no-cnn

# Ablation: remove attention
python scripts/train_vmd_cbilstm.py --no-attn

# Ablation: replace VMD with no decomposition
python scripts/train_vmd_cbilstm.py --no-vmd

# Use plain LSTM sub-models instead of CBiLSTM-Attention
python scripts/train_vmd_cbilstm.py --vmd-lstm
```

### 6. Train baselines

```bash
# Deep learning baselines
python scripts/train_dl_baseline.py --model lstm
python scripts/train_dl_baseline.py --model transformer

# EMD-LSTM baseline
python scripts/train_emd_lstm.py

# Classical baselines (horizon=1)
python scripts/run_classical_baselines.py --method persistence
python scripts/run_classical_baselines.py --method arima
python scripts/run_classical_baselines.py --method svr
```

All results are written to `runs/` as JSON files (MAE, RMSE, MAPE, R²).

---

## Configuration

All hyperparameters live in `wind_forecast/config.py` as frozen dataclasses. The defaults reflect the settings used in the associated paper.

| Config class | Key fields |
|---|---|
| `DataConfig` | `data_dir`, `csv_file`, `turbine_id`, `train_ratio`, `val_ratio` |
| `VMDConfig` | `K` (number of modes), `alpha`, `tau`, `tol` |
| `TrainConfig` | `lookback`, `horizon`, `batch_size`, `lr`, `epochs`, `patience`, `hidden_size`, `num_layers`, `num_heads` |

---

## Models

| Model | Class | Location |
|---|---|---|
| VMD-CBiLSTM-Attention *(proposed)* | `CBiLSTMAttention` | `wind_forecast/models/cbi_lstm_attn.py` |
| Stacked LSTM | `StackedLSTM` | `wind_forecast/models/baselines.py` |
| Stacked GRU | `StackedGRU` | `wind_forecast/models/baselines.py` |
| MLP | `MLPBaseline` | `wind_forecast/models/baselines.py` |
| CNN-LSTM | `CNNLSTM` | `wind_forecast/models/baselines.py` |
| Transformer | `TransformerEncoderForecaster` | `wind_forecast/models/baselines.py` |
| Informer-style | `InformerStyleForecaster` | `wind_forecast/models/baselines.py` |
| Persistence | `predict_persistence` | `wind_forecast/baselines_classical.py` |
| ARIMA | `fit_predict_arima` | `wind_forecast/baselines_classical.py` |
| SVR | `fit_predict_svr` | `wind_forecast/baselines_classical.py` |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Square Error |
| MAPE | Mean Absolute Percentage Error (with configurable floor to avoid division by zero) |
| R² | Coefficient of Determination |

---

## Requirements

See [`requirements.txt`](requirements.txt). Key dependencies:

- `torch` — deep learning framework
- `vmdpy` — Variational Mode Decomposition
- `PyEMD` — Empirical Mode Decomposition
- `scikit-learn` — SVR, preprocessing
- `statsmodels` — ARIMA

---

## License

MIT
