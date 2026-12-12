"""BiGRU over keypoint sequences -- the fast model for iteration.

Deliberately small. Its job is to make a 15-subset x 3-split x 3-seed grid
finish in a reasonable time on a laptop, and to be sensitive to how much
information the keypoints carry rather than to how long it was trained.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import SequenceModel, flatten_points


class BiGRUModel(SequenceModel):
    name = "bigru"

    def __init__(
        self,
        n_points: int,
        n_channels: int,
        n_classes: int,
        n_frames: int,
        hidden: int = 160,
        layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__(n_points, n_channels, n_classes, n_frames)
        in_dim = n_points * n_channels

        # Per-frame projection first: raw input width varies from 12 (wrists_2
        # with velocity) to 3258 (all_543), and feeding that straight into a GRU
        # would make capacity scale with subset size -- confounding the very
        # comparison this study is making.
        self.input_norm = nn.LayerNorm(in_dim)
        self.project = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.embed_dim = hidden * 2
        self.embed_norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, n_classes),
        )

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
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = flatten_points(x)
        h = self.project(self.input_norm(h))
        out, _ = self.gru(h)
        # Mean+max pooling over time: mean captures sustained posture, max
        # captures the peak of the gesture.
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        # Halve back to embed_dim so the head size is independent of pooling.
        pooled = pooled.view(pooled.size(0), 2, self.embed_dim).mean(dim=1)
        return self.embed_norm(pooled)
