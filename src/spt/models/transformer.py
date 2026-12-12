"""Small transformer encoder over keypoint sequences.

An alternative to the BiGRU with the same input contract and a comparable
parameter budget, so swapping `model.name` in the config changes the
architecture without changing anything else about the protocol.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .base import SequenceModel, flatten_points


class PositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positions."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class SmallTransformerModel(SequenceModel):
    name = "transformer"

    def __init__(
        self,
        n_points: int,
        n_channels: int,
        n_classes: int,
        n_frames: int,
        hidden: int = 160,
        layers: int = 2,
        dropout: float = 0.3,
        n_heads: int = 4,
    ):
        super().__init__(n_points, n_channels, n_classes, n_frames)
        in_dim = n_points * n_channels
        # nn.MultiheadAttention requires hidden % n_heads == 0.
        while hidden % n_heads != 0 and n_heads > 1:
            n_heads -= 1

        self.input_norm = nn.LayerNorm(in_dim)
        self.project = nn.Linear(in_dim, hidden)
        self.pos = PositionalEncoding(hidden, max_len=max(64, n_frames + 1))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.embed_dim = hidden
        self.embed_norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    @classmethod
    def from_config(cls, cfg, *, n_points, n_channels, n_classes, n_frames):
        return cls(
            n_points=n_points,
            n_channels=n_channels,
            n_classes=n_classes,
            n_frames=n_frames,
            hidden=cfg.hidden,
            layers=cfg.layers,
            dropout=cfg.dropout,
            n_heads=cfg.n_heads,
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.project(self.input_norm(flatten_points(x)))
        h = self.encoder(self.pos(h))
        return self.embed_norm(h.mean(dim=1))
