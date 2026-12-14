"""Model registry.

Every model is also a potential *adversary*: the same classes train the
signer-identification head, which is how the worst-case attacker is measured.

Every model takes (B, T, P, C) keypoint sequences and returns logits, and
exposes `embed()` for the penultimate representation -- which the signer
verification EER is computed from.
"""

from __future__ import annotations

from .base import SequenceModel
from .bigru import BiGRUModel
from .skeleton_dml_resnet import SkeletonDMLResNet18
from .transformer import SmallTransformerModel

REGISTRY: dict[str, type[SequenceModel]] = {
    "bigru": BiGRUModel,
    "transformer": SmallTransformerModel,
    "skeleton_dml_resnet18": SkeletonDMLResNet18,
}

__all__ = [
    "SequenceModel", "BiGRUModel", "SmallTransformerModel",
    "SkeletonDMLResNet18", "REGISTRY", "build_model",
]


def build_model(model_cfg, *, n_points: int, n_channels: int, n_classes: int, n_frames: int):
    name = model_cfg.name
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name].from_config(
        model_cfg,
        n_points=n_points,
        n_channels=n_channels,
        n_classes=n_classes,
        n_frames=n_frames,
    )
