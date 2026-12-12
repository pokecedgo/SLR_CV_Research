"""dos Santos reference baseline: Skeleton-DML image encoding + ResNet-18.

Reproduces github.com/danielelvs/islr-subset on LSA64. Keypoint sequences are
encoded as images and fed to an ImageNet-pretrained ResNet-18.

ENCODING (verbatim from islr-subset/src/representations/skeleton_dml.py)
    inputs x, y of shape (n_landmarks, n_frames)
    truncate n_frames down to a multiple of 3
    reshape each to (n_landmarks, n_frames/3, 3)   <- 3 consecutive frames -> RGB
    concatenate along axis 1 -> (n_landmarks, 2*n_frames/3, 3)
Note it uses x and y only; z is discarded. We keep that, so the baseline
matches the published method rather than quietly improving on it.

HEAD (verbatim from islr-subset/src/models/resnet18.py)
    BatchNorm1d -> Linear(512, 128) -> ReLU -> Dropout(0.5) -> Linear(128, n_classes)

DOCUMENTED DEVIATIONS FROM THE REFERENCE
  1. LSA64 is not one of the four corpora in the paper (INCLUDE50, KSL, MINDS,
     UFOP), so no published LSA64 numbers exist to match against. This is a
     port, not a replication of a reported result.
  2. The reference pipeline trains with Skeleton-DML *metric* learning; here the
     same encoding and backbone are trained with plain cross-entropy, so that
     every model in this grid shares one training budget and one objective.
     Comparing subsets is the goal; comparing to their absolute accuracy is not.
  3. The reference resizes to 224x224. Narrow subsets (e.g. wrists_2 gives a
     2-row image) are upsampled heavily; that is inherent to applying this
     encoding across subset sizes and is noted in RESULTS.md.
  4. Input is the shoulder-normalized coordinates used by every other model
     here, not the reference's own CSV preparation path.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .base import SequenceModel

IMAGE_SIZE = (224, 224)


def skeleton_dml_encode(x: torch.Tensor) -> torch.Tensor:
    """(B, T, P, C) -> (B, 3, P, 2*floor(T/3)) image batch.

    Only channels 0 and 1 (x, y) are used, matching the reference.
    """
    b, t, p, c = x.shape
    n = 3
    t_trunc = (t // n) * n
    if t_trunc == 0:
        raise ValueError(f"need at least {n} frames for Skeleton-DML, got {t}")
    xs = x[:, :t_trunc, :, 0]   # (B, T', P)
    ys = x[:, :t_trunc, :, 1]

    # (B, T', P) -> (B, P, T'/3, 3): group 3 consecutive frames into channels.
    xs = xs.permute(0, 2, 1).reshape(b, p, t_trunc // n, n)
    ys = ys.permute(0, 2, 1).reshape(b, p, t_trunc // n, n)

    img = torch.cat([xs, ys], dim=2)          # (B, P, 2T'/3, 3)
    return img.permute(0, 3, 1, 2).contiguous()  # (B, 3, P, 2T'/3)


class SkeletonDMLResNet18(SequenceModel):
    name = "skeleton_dml_resnet18"

    def __init__(
        self,
        n_points: int,
        n_channels: int,
        n_classes: int,
        n_frames: int,
        pretrained: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__(n_points, n_channels, n_classes, n_frames)
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        n_ftrs = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # Reference head, with the final Linear kept separate so `embed()` can
        # return the 128-d penultimate feature for verification EER.
        self.neck = nn.Sequential(
            nn.BatchNorm1d(n_ftrs),
            nn.Linear(n_ftrs, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.embed_dim = 128
        self.head = nn.Linear(128, n_classes)

        # ImageNet statistics, applied after per-batch rescaling to [0,1].
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    @classmethod
    def from_config(cls, cfg, *, n_points, n_channels, n_classes, n_frames):
        return cls(
            n_points=n_points,
            n_channels=n_channels,
            n_classes=n_classes,
            n_frames=n_frames,
            pretrained=cfg.pretrained,
        )

    def _to_image(self, x: torch.Tensor) -> torch.Tensor:
        img = skeleton_dml_encode(x)
        # Per-sample min-max to [0,1]; coordinates are shoulder-normalized and
        # unbounded, while the ImageNet backbone expects a bounded range.
        flat = img.flatten(1)
        lo = flat.min(dim=1).values.view(-1, 1, 1, 1)
        hi = flat.max(dim=1).values.view(-1, 1, 1, 1)
        img = (img - lo) / (hi - lo).clamp_min(1e-6)
        img = F.interpolate(img, size=IMAGE_SIZE, mode="bilinear", align_corners=False)
        return (img - self.mean) / self.std

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(self._to_image(x))
        if feats.shape[0] == 1 and self.training:
            # BatchNorm1d cannot handle a batch of 1 in train mode.
            self.neck[0].eval()
            out = self.neck(feats)
            self.neck[0].train()
            return out
        return self.neck(feats)
