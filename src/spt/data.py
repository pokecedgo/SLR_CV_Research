"""Clip cache and torch Dataset.

Preprocessing that is identical across the grid -- trimming, normalization,
imputation, temporal resampling -- is done ONCE for all 543 landmarks and
cached. Each (subset x split x model x seed) run then slices that one array.
Otherwise the same 3200 .npz files would be decoded ~500 times over a full
grid, and extraction cost would dominate training cost.

Cache shape: coords (N, T, 543, 3) float32, mask (N, T, 543) bool.
At T=32 that is ~670MB for LSA64, which fits in RAM and on disk comfortably.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, layout
from .extract import load_clip, npz_path
from .subsets import Subset

__all__ = ["ClipCache", "build_cache", "subset_tensor", "ArrayDataset", "make_label_encoder"]


@dataclass
class ClipCache:
    """All clips, preprocessed to a fixed length, for every landmark."""

    coords: np.ndarray   # (N, T, 543, 3) float32
    mask: np.ndarray     # (N, T, 543) bool
    clip_ids: list[str]
    config_key: str

    def __len__(self) -> int:
        return len(self.clip_ids)

    @property
    def n_frames(self) -> int:
        return self.coords.shape[1]


def _cache_key(cfg, clip_ids: list[str]) -> str:
    """Identity of a cache: preprocessing settings plus the exact clip list."""
    payload = {
        "n_frames": cfg.features.n_frames,
        "normalize": cfg.features.normalize,
        "impute": cfg.features.impute,
        "trim": cfg.extraction.trim_idle,
        "clips": hashlib.sha256("|".join(sorted(clip_ids)).encode()).hexdigest()[:16],
    }
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def build_cache(cfg, df: pd.DataFrame, *, verbose: bool = True) -> ClipCache:
    """Load, preprocess and cache every clip in `df`."""
    kp_dir = cfg.paths.resolve("keypoints_dir")
    clip_ids = df["clip_id"].tolist()
    key = _cache_key(cfg, clip_ids)
    cache_file = kp_dir.parent / f"clip_cache_{key}.npz"

    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as z:
                ids = [str(s) for s in z["clip_ids"]]
                if ids == clip_ids:
                    if verbose:
                        print(f"[cache] reusing {cache_file.name} "
                              f"({len(ids)} clips, T={z['coords'].shape[1]})")
                    return ClipCache(z["coords"], z["mask"], ids, key)
        except Exception:
            pass  # corrupt cache -> rebuild

    T = cfg.features.n_frames
    N = len(clip_ids)
    coords = np.zeros((N, T, layout.N_TOTAL, 3), dtype=np.float32)
    mask = np.zeros((N, T, layout.N_TOTAL), dtype=bool)

    missing: list[str] = []
    for i, clip_id in enumerate(clip_ids):
        path = npz_path(kp_dir, clip_id)
        if not path.exists():
            missing.append(clip_id)
            continue
        c, m, _ = load_clip(path, trim=cfg.extraction.trim_idle)

        if cfg.features.normalize:
            c, _ = features.normalize(c, m)
        if cfg.features.impute:
            c = features.impute_linear(c, m)
        else:
            c = np.nan_to_num(c, nan=0.0)

        coords[i] = features.resample_time(c, T)
        mask[i] = features.resample_mask(m, T)

        if verbose and (i + 1) % 400 == 0:
            print(f"  [cache] {i + 1}/{N}", flush=True)

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} clip(s) have no extracted keypoints, e.g. {missing[:5]}. "
            "Run scripts/extract_keypoints.py first."
        )

    if not np.isfinite(coords).all():
        bad = int((~np.isfinite(coords)).any(axis=(1, 2, 3)).sum())
        raise ValueError(
            f"{bad} clip(s) still contain non-finite values after preprocessing; "
            "imputation should have removed every NaN"
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, coords=coords, mask=mask, clip_ids=np.array(clip_ids))
    tmp.replace(cache_file)
    if verbose:
        print(f"[cache] wrote {cache_file.name} "
              f"({coords.nbytes / 1e6:.0f}MB, {N} clips, T={T})")

    return ClipCache(coords, mask, clip_ids, key)


def subset_tensor(
    cache: ClipCache, subset: Subset, *, use_velocity: bool = True
) -> np.ndarray:
    """Slice the cache to one subset. Returns (N, T, P, C).

    C = 3 (x, y, z), or 6 with per-frame velocity appended. Velocity is
    computed after subsetting so it only ever reflects visible points.
    """
    idx = np.asarray(subset.indices, dtype=int)
    out = cache.coords[:, :, idx, :]

    if subset.derived:
        li, ri = layout.LEFT_SHOULDER, layout.RIGHT_SHOULDER
        for name in subset.derived:
            if name != "chest_midpoint":
                raise ValueError(f"unsupported derived point {name!r}")
            mid = (cache.coords[:, :, li, :] + cache.coords[:, :, ri, :]) / 2.0
            out = np.concatenate([out, mid[:, :, None, :]], axis=2)

    if use_velocity:
        vel = np.zeros_like(out)
        vel[:, 1:] = np.diff(out, axis=1)
        out = np.concatenate([out, vel], axis=3)

    assert out.shape[2] == subset.n_points, (
        f"{subset.name}: expected {subset.n_points} points, got {out.shape[2]}"
    )
    return np.ascontiguousarray(out, dtype=np.float32)


def subset_observed(cache: ClipCache, subset: Subset) -> np.ndarray:
    """(N, P): whether each subset point was observed at least once per clip.

    Points never observed were filled with 0.0 by the imputer; this is what
    lets the standardizer exclude them from its fit. The derived chest
    midpoint is observed when both shoulders are.
    """
    idx = np.asarray(subset.indices, dtype=int)
    seen = cache.mask[:, :, idx].any(axis=1)
    for name in subset.derived:
        if name != "chest_midpoint":
            raise ValueError(f"unsupported derived point {name!r}")
        li, ri = layout.LEFT_SHOULDER, layout.RIGHT_SHOULDER
        both = (cache.mask[:, :, li] & cache.mask[:, :, ri]).any(axis=1)
        seen = np.concatenate([seen, both[:, None]], axis=1)
    return seen


class ArrayDataset:
    """Minimal torch Dataset over in-memory arrays.

    Defined without importing torch at module level so the data layer stays
    importable (and testable) in environments without torch.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        import torch

        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.y = torch.from_numpy(np.ascontiguousarray(y)).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]


def make_label_encoder(values: np.ndarray) -> tuple[dict, np.ndarray]:
    """Map arbitrary ids to contiguous 0..K-1, returning (mapping, encoded)."""
    uniq = np.array(sorted(set(values.tolist())))
    mapping = {int(v): i for i, v in enumerate(uniq)}
    encoded = np.array([mapping[int(v)] for v in values], dtype=np.int64)
    return mapping, encoded
