"""Normalization, derived points, subset selection, temporal resampling.

Normalization is shoulder-anchored: each frame is translated so the midpoint of
the shoulders is the origin, then scaled by the inter-shoulder distance. That
removes the signer's position in frame and their apparent size (distance from
camera), both of which are nuisance variables for sign recognition -- and both
of which are *identity cues*, so leaving them in would inflate the
signer-identification numbers for reasons that have nothing to do with the
keypoints under study.

What normalization deliberately does NOT remove: limb proportions, resting
posture, and movement dynamics. Those are the real identity signal this project
is trying to measure.

A note on z. MediaPipe's z is not metric and not consistent across the four
sub-models (pose z is hip-relative; face and hand z are local to their own
crops). We scale z by the same shoulder width for dimensional consistency and
flag it here as a known limitation rather than pretending it is depth.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from . import layout
from .subsets import Subset

__all__ = ["normalize", "shoulder_frame", "chest_midpoint", "select_subset", "impute_linear", "resample_time", "resample_mask", "motion_energy", "trim_idle", "NormalizationReport", "Standardizer"]


@dataclass
class NormalizationReport:
    """Per-clip record of how normalization went, for the extraction log."""

    n_frames: int
    frames_with_shoulders: int
    frames_backfilled: int
    fallback_used: bool
    mean_shoulder_px: float

    @property
    def shoulder_coverage(self) -> float:
        return self.frames_with_shoulders / self.n_frames if self.n_frames else 0.0


MIN_SHOULDER_SCALE = 1e-4


def shoulder_frame(
    coords: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, NormalizationReport]:
    """Per-frame origin and scale from the shoulders.

    Frames where either shoulder is missing inherit the nearest frame that has
    both (backfilled forward, then backward). A clip with no usable frame at
    all falls back to a fixed centre/scale and is flagged.
    """
    T = coords.shape[0]
    li, ri = layout.LEFT_SHOULDER, layout.RIGHT_SHOULDER

    ok = mask[:, li] & mask[:, ri]
    centre = np.full((T, 3), np.nan, dtype=np.float64)
    scale = np.full(T, np.nan, dtype=np.float64)

    if ok.any():
        left = coords[ok][:, li, :].astype(np.float64)
        right = coords[ok][:, ri, :].astype(np.float64)
        centre[ok] = (left + right) / 2.0
        # Scale from the x/y extent only: z is not metric (see module docstring).
        scale[ok] = np.linalg.norm(left[:, :2] - right[:, :2], axis=1)

    # Degenerate shoulder distance (signer fully side-on) is unusable.
    scale[np.where(scale < MIN_SHOULDER_SCALE)] = np.nan
    usable = ~np.isnan(scale)

    fallback = False
    backfilled = 0
    if not usable.any():
        # Nothing to anchor on. Normalized coords stay in raw [0,1] image space,
        # shifted to centre-of-frame; flagged so the clip can be excluded.
        fallback = True
        centre[:] = np.array([0.5, 0.5, 0.0])
        scale[:] = 0.25
    else:
        idx = np.where(usable)[0]
        # Nearest-valid-frame fill (forward then backward).
        nearest = np.searchsorted(idx, np.arange(T), side="left").clip(0, len(idx) - 1)
        prev = np.maximum(nearest - 1, 0)
        choose_prev = np.abs(np.arange(T) - idx[prev]) <= np.abs(np.arange(T) - idx[nearest])
        src = np.where(choose_prev, idx[prev], idx[nearest])
        fill = ~usable
        backfilled = int(fill.sum())
        centre[fill] = centre[src[fill]]
        scale[fill] = scale[src[fill]]

    report = NormalizationReport(
        n_frames=T,
        frames_with_shoulders=int(usable.sum()),
        frames_backfilled=backfilled,
        fallback_used=fallback,
        mean_shoulder_px=float(np.nanmean(scale)) if not fallback else float("nan"),
    )
    return centre, scale, report


def normalize(
    coords: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, NormalizationReport]:
    """Shoulder-centred, shoulder-scaled coordinates. NaNs stay NaN."""
    centre, scale, report = shoulder_frame(coords, mask)
    out = (coords.astype(np.float64) - centre[:, None, :]) / scale[:, None, None]
    out[~mask] = np.nan  # never let arithmetic resurrect a missing point
    return out.astype(np.float32), report


def chest_midpoint(coords: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic point midway between the shoulders.

    Used by the Laines/lab_68 subset, which counts 67 real landmarks plus this
    one derived point. Observed only when both shoulders are observed.
    """
    li, ri = layout.LEFT_SHOULDER, layout.RIGHT_SHOULDER
    ok = mask[:, li] & mask[:, ri]
    point = np.full((coords.shape[0], 3), np.nan, dtype=np.float32)
    point[ok] = (coords[ok][:, li, :] + coords[ok][:, ri, :]) / 2.0
    return point, ok


DERIVED_FUNCS = {"chest_midpoint": chest_midpoint}


def select_subset(
    coords: np.ndarray, mask: np.ndarray, subset: Subset
) -> tuple[np.ndarray, np.ndarray]:
    """Gather a subset's landmarks, appending any derived points last.

    Returns (T, subset.n_points, 3) and (T, subset.n_points).
    """
    idx = np.asarray(subset.indices, dtype=int)
    sel_coords = coords[:, idx, :]
    sel_mask = mask[:, idx]

    for name in subset.derived:
        point, ok = DERIVED_FUNCS[name](coords, mask)
        sel_coords = np.concatenate([sel_coords, point[:, None, :]], axis=1)
        sel_mask = np.concatenate([sel_mask, ok[:, None]], axis=1)

    assert sel_coords.shape[1] == subset.n_points, (
        f"{subset.name}: expected {subset.n_points} points, got {sel_coords.shape[1]}"
    )
    return sel_coords, sel_mask


def impute_linear(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill gaps per landmark by linear interpolation along time.

    Leading/trailing gaps are edge-held. Landmarks never observed in the whole
    clip are filled with 0.0 -- which, post-normalization, is the shoulder
    midpoint, i.e. a neutral body-centre guess. Without normalization the
    same 0.0 is the image's top-left corner, which is why the standardized
    ablation uses spt.features.Standardizer to re-centre it.

    The mask is cached alongside but is not an input to any model: a model
    sees a filled point exactly as it sees an observed one.
    """
    T, N, _ = coords.shape
    out = coords.copy()
    frames = np.arange(T)
    for n in range(N):
        seen = mask[:, n]
        if seen.all():
            continue
        if not seen.any():
            out[:, n, :] = 0.0
            continue
        for c in range(3):
            out[:, n, c] = np.interp(frames, frames[seen], coords[seen, n, c])
    return out


def resample_time(arr: np.ndarray, n_out: int) -> np.ndarray:  # noqa: D401
    """Resample along axis 0 to exactly `n_out` steps by linear interpolation.

    Used instead of cropping/padding so every clip contributes its whole
    gesture and sequence length never becomes a label cue. (LSA64 clip length
    correlates with the sign, and with the signer's pace -- padding to a fixed
    length would hand the model a shortcut.)
    """
    if n_out < 1:
        raise ValueError(f"n_out must be >= 1, got {n_out}")
    T = arr.shape[0]
    if T == n_out:
        return arr.copy()
    if T == 1:
        return np.repeat(arr, n_out, axis=0)
    src = np.linspace(0.0, T - 1, num=T)
    dst = np.linspace(0.0, T - 1, num=n_out)
    flat = arr.reshape(T, -1).astype(np.float64)
    out = np.empty((n_out, flat.shape[1]), dtype=np.float64)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(dst, src, flat[:, j])
    return out.reshape((n_out,) + arr.shape[1:]).astype(arr.dtype)


def resample_mask(mask: np.ndarray, n_out: int) -> np.ndarray:
    """Nearest-neighbour resample for a boolean mask."""
    T = mask.shape[0]
    if T == n_out:
        return mask.copy()
    src_idx = np.clip(np.round(np.linspace(0, T - 1, n_out)).astype(int), 0, T - 1)
    return mask[src_idx]


def motion_energy(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-frame hand motion magnitude, used for trimming idle frames.

    This reproduces what the upstream "cut" version of LSA64 does -- remove
    leading/trailing frames with no hand movement -- but from the keypoints,
    so it works on the raw videos.
    """
    hands = list(range(layout.LHAND_START, layout.LHAND_END)) + list(
        range(layout.RHAND_START, layout.RHAND_END)
    )
    pts = coords[:, hands, :2]
    valid = mask[:, hands]
    T = coords.shape[0]
    energy = np.zeros(T, dtype=np.float64)
    if T < 2:
        return energy
    delta = np.diff(pts, axis=0)
    both = valid[1:] & valid[:-1]
    mag = np.linalg.norm(delta, axis=2)
    mag[~both] = np.nan
    # A frame pair with no hand observed at all is an all-NaN slice; nanmean
    # warns and returns NaN, which nan_to_num then turns into zero energy.
    # That is the behaviour we want, so the warning is noise.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        per_frame = np.nanmean(mag, axis=1)
    energy[1:] = np.nan_to_num(per_frame, nan=0.0)
    energy[0] = energy[1]
    return energy


def trim_idle(
    coords: np.ndarray, mask: np.ndarray, *, quantile: float = 0.15, pad: int = 3
) -> tuple[int, int]:
    """Return (start, end) frame bounds with idle head/tail removed."""
    energy = motion_energy(coords, mask)
    T = len(energy)
    if T < 8 or not np.isfinite(energy).any() or energy.max() <= 0:
        return 0, T
    threshold = np.quantile(energy[energy > 0], quantile) if (energy > 0).any() else 0.0
    active = np.where(energy > threshold)[0]
    if active.size == 0:
        return 0, T
    start = max(0, int(active[0]) - pad)
    end = min(T, int(active[-1]) + pad + 1)
    if end - start < 4:  # never trim to nothing
        return 0, T
    return start, end


@dataclass
class Standardizer:
    """Per-(point, channel) z-scoring with statistics from training clips only.

    One affine map shared by every clip, so it changes the input *scale* --
    what an optimiser sees -- without removing any difference between clips.
    That is what lets the normalization ablation turn shoulder normalization
    off without also turning the inputs into ~5x smaller image coordinates.

    Landmarks never observed in a clip are excluded from the fit (the imputer
    stores them as 0.0, which in raw image space is the top-left corner) and
    are mapped to 0 -- the training mean -- so "missing" is a neutral value
    whether or not shoulder normalization ran.

    `observed` is (N, P): whether point p was seen at least once in clip n.
    """

    mean: np.ndarray          # (P, C)
    std: np.ndarray           # (P, C)

    @staticmethod
    def _check(x: np.ndarray, observed: np.ndarray) -> None:
        if x.ndim != 4 or observed.shape != (x.shape[0], x.shape[2]):
            raise ValueError(
                f"expected x (N, T, P, C) and observed (N, P); "
                f"got {x.shape} and {observed.shape}"
            )

    @classmethod
    def fit(cls, x: np.ndarray, observed: np.ndarray) -> "Standardizer":
        cls._check(x, observed)
        w = np.broadcast_to(observed[:, None, :, None], x.shape).astype(np.float64)
        n = w.sum(axis=(0, 1))
        safe_n = np.maximum(n, 1.0)
        mean = (x * w).sum(axis=(0, 1)) / safe_n
        var = (((x - mean) ** 2) * w).sum(axis=(0, 1)) / safe_n
        std = np.sqrt(var)
        # A point never observed in training, or a constant channel, carries
        # no scale to learn: leave it unscaled rather than divide by ~0.
        std = np.where((std > 1e-8) & (n > 0), std, 1.0)
        mean = np.where(n > 0, mean, 0.0)
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, x: np.ndarray, observed: np.ndarray) -> np.ndarray:
        self._check(x, observed)
        z = (x - self.mean) / self.std
        z = np.where(observed[:, None, :, None], z, 0.0)
        return np.ascontiguousarray(z, dtype=np.float32)
