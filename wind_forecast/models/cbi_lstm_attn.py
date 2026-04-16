"""1D CNN + BiLSTM + multi-head self-attention sub-model (paper Section 3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class CBiLSTMAttentionConfig:
    lookback: int = 72
    horizon: int = 1
    conv1: int = 64
    conv2: int = 128
    kernel_size: int = 3
    pool_size: int = 2
    lstm_hidden: int = 128
    attn_heads: int = 4
    dropout: float = 0.2
    use_cnn: bool = True
    bidirectional: bool = True
    use_attention: bool = True


class CBiLSTMAttention(nn.Module):
    """
    Input: (B, T) univariate window for one IMF.
    Output: (B, horizon) prediction for next step(s) of this IMF.
    """

    def __init__(self, cfg: CBiLSTMAttentionConfig):
        super().__init__()
        self.cfg = cfg
        pad = cfg.kernel_size // 2
        if cfg.use_cnn:
            self.conv = nn.Sequential(
                nn.Conv1d(1, cfg.conv1, kernel_size=cfg.kernel_size, padding=pad),
                nn.BatchNorm1d(cfg.conv1),
                nn.ReLU(inplace=True),
                nn.Conv1d(cfg.conv1, cfg.conv2, kernel_size=cfg.kernel_size, padding=pad),
                nn.BatchNorm1d(cfg.conv2),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=cfg.pool_size),
            )
            lstm_in = cfg.conv2
        else:
            self.conv = nn.Identity()
            lstm_in = 1

        self.n_directions = 2 if cfg.bidirectional else 1
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=cfg.lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=cfg.bidirectional,
        )
        d_model = cfg.lstm_hidden * self.n_directions
        self.dropout = nn.Dropout(cfg.dropout)
        self.use_attention = cfg.use_attention
        if cfg.use_attention:
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=cfg.attn_heads,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, cfg.horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T)
        if self.cfg.use_cnn:
            h = x.unsqueeze(1)
            h = self.conv(h)
            h = h.transpose(1, 2)
        else:
            h = x.unsqueeze(-1)

        h, _ = self.lstm(h)
        h = self.dropout(h)
        if self.use_attention:
            attn_out, _ = self.attn(h, h, h)
            h = self.norm(h + attn_out)
        # Global average pooling over time
        z = h.mean(dim=1)
        return self.head(z)
