"""Pose-estimator interface.

Swapping MediaPipe for OpenPose (or anything else) means implementing
`PoseEstimator.process_video` and registering it. Everything downstream reads
only the returned arrays, so no other module knows which estimator ran.

Contract for `process_video`:
    coords      (T, N, 3) float32   NaN where the landmark was not observed
    mask        (T, N)    bool      True where observed
    visibility  (T, N)    float32   confidence in [0, 1]; 0 where missing

Missing landmarks are NaN, never 0.0. A zero would be a *valid coordinate*
(top-left of frame, or the shoulder origin after normalization), so zero-filling
silently teaches the model that an undetected hand is resting at the origin.
NaN plus an explicit mask keeps "absent" distinguishable from "at the origin",
and imputation becomes an explicit, logged decision.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class PoseEstimationError(RuntimeError):
    pass


class PoseEstimator(ABC):
    name: str = "unnamed"
    #: Number of landmarks produced per frame.
    n_landmarks: int = 0

    @abstractmethod
    def process_video(self, path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (coords, mask, visibility) for one video."""

    def close(self) -> None:
        """Release any native resources.

        MediaPipe graphs hold native memory that is not freed by garbage
        collection alone, which matters when thousands of clips are processed
        in one worker.
        """

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------ utils
    @staticmethod
    def validate(
        coords: np.ndarray, mask: np.ndarray, visibility: np.ndarray, n_landmarks: int
    ) -> None:
        """Shape/consistency checks that catch estimator bugs at the source."""
        if coords.ndim != 3 or coords.shape[1] != n_landmarks or coords.shape[2] != 3:
            raise PoseEstimationError(
                f"coords must be (T, {n_landmarks}, 3), got {coords.shape}"
            )
        if mask.shape != coords.shape[:2]:
            raise PoseEstimationError(f"mask must be {coords.shape[:2]}, got {mask.shape}")
        if visibility.shape != coords.shape[:2]:
            raise PoseEstimationError(
                f"visibility must be {coords.shape[:2]}, got {visibility.shape}"
            )
        # Observed points must be finite; missing points must be NaN.
        if np.isnan(coords[mask]).any():
            raise PoseEstimationError("coords marked observed contain NaN")
        if not np.isnan(coords[~mask]).all():
            raise PoseEstimationError("coords marked missing are not NaN (zero-filled?)")


_REGISTRY: dict[str, type[PoseEstimator]] = {}


def register(cls: type[PoseEstimator]) -> type[PoseEstimator]:
    _REGISTRY[cls.name] = cls
    return cls


def create(name: str, **kwargs) -> PoseEstimator:
    if name not in _REGISTRY:
        # Import side-effect registers the built-ins.
        from . import mediapipe_holistic  # noqa: F401
    if name not in _REGISTRY:
        raise PoseEstimationError(
            f"unknown pose estimator {name!r}; available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    from . import mediapipe_holistic  # noqa: F401

    return sorted(_REGISTRY)
