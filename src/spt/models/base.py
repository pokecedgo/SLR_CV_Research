"""Common interface for every model in the grid."""

from __future__ import annotations

import torch
from torch import nn


class SequenceModel(nn.Module):
    """Input (B, T, P, C) -> logits (B, n_classes).

    `embed` returns the penultimate feature used for signer verification. The
    EER is computed on these embeddings rather than on logits because logits
    live in a space defined by the closed set of training identities, while
    verification is supposed to generalise beyond it.
    """

    name: str = "unnamed"

    def __init__(self, n_points: int, n_channels: int, n_classes: int, n_frames: int):
        super().__init__()
        self.n_points = n_points
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_frames = n_frames

    @classmethod
    def from_config(cls, cfg, *, n_points, n_channels, n_classes, n_frames):
        raise NotImplementedError

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def flatten_points(x: torch.Tensor) -> torch.Tensor:
    """(B, T, P, C) -> (B, T, P*C).

    Flattening discards which channel belongs to which landmark, so any model
    using this learns that structure from data rather than being given it. That
    is deliberate: imposing a skeleton graph would help larger subsets more than
    small ones and confound the comparison this study makes.
    """
    b, t, p, c = x.shape
    return x.reshape(b, t, p * c)
