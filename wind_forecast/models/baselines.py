"""Deep learning baselines: MLP, LSTM, GRU, CNN-LSTM, Transformer, Informer-style."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Two hidden layers256 / 128, ReLU; input flattened lookback."""

    def __init__(self, lookback: int, horizon: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(lookback, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StackedLSTM(nn.Module):
    def __init__(self, lookback: int, horizon: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        out, _ = self.lstm(h)
        return self.fc(out[:, -1, :])


class StackedGRU(nn.Module):
    def __init__(self, lookback: int, horizon: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        out, _ = self.gru(h)
        return self.fc(out[:, -1, :])


class CNNLSTM(nn.Module):
    """1D CNN local features + stacked LSTM (paper baseline)."""

    def __init__(self, lookback: int, horizon: int, hidden: int = 128):
        super().__init__()
        pad = 1
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=pad),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)
        h = self.cnn(h).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.fc(out[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerEncoderForecaster(nn.Module):
    """Two-layer Transformer encoder; pooled representation -> horizon."""

    def __init__(self, lookback: int, horizon: int, d_model: int = 128, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model, max_len=lookback + 8)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.fc = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        h = self.input_proj(h)
        h = self.pos(h)
        h = self.encoder(h)
        return self.fc(h.mean(dim=1))


class InformerStyleForecaster(nn.Module):
    """
    Short-sequence stand-in: two encoder layers with pooling attention.
    For L=72, full multi-head attention is used (ProbSparse not required at this scale).
    """

    def __init__(self, lookback: int, horizon: int, d_model: int = 128, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model, max_len=lookback + 8)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.fc = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)
        h = self.input_proj(h)
        h = self.pos(h)
        h = self.encoder(h)
        return self.fc(h.mean(dim=1))
