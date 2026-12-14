"""Resumable, parallel keypoint extraction.

One .npz per clip holding RAW (un-normalized) landmarks plus the missing mask.
Normalization, trimming and subset selection all happen at load time, so those
choices can change without re-running a multi-hour extraction over 3200 videos.

Stored per clip:
    coords      (T, 543, 3) float32   NaN where unobserved
    mask        (T, 543)    bool      True where observed
    visibility  (T, 543)    float32
    meta        json blob            fps, trim bounds, shoulder coverage, ...
"""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import features
from .pose.base import create as create_estimator

__all__ = ["ExtractResult", "extract_all", "load_clip", "npz_path", "is_valid_npz"]

# Keep per-worker native thread pools small: we parallelise across processes,
# and oversubscribing cores makes MediaPipe slower, not faster.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


@dataclass
class ExtractResult:
    clip_id: str
    ok: bool
    n_frames: int = 0
    seconds: float = 0.0
    shoulder_coverage: float = 0.0
    left_hand_coverage: float = 0.0
    right_hand_coverage: float = 0.0
    face_coverage: float = 0.0
    trim_start: int = 0
    trim_end: int = 0
    skipped: bool = False
    error: str = ""


def npz_path(keypoints_dir: Path, clip_id: str) -> Path:
    return Path(keypoints_dir) / f"{clip_id}.npz"


def is_valid_npz(path: Path) -> bool:
    """Cheap integrity check so a run interrupted mid-write is redone."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return {"coords", "mask", "visibility"} <= set(z.files)
    except Exception:
        return False


# --------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------
_ESTIMATOR = None
_CFG: dict = {}


def _init_worker(estimator_name: str, estimator_kwargs: dict, cfg: dict) -> None:
    """Build one estimator per process. MediaPipe graphs are not fork-safe,
    so this runs inside the child (spawn) rather than being inherited."""
    global _ESTIMATOR, _CFG
    _ESTIMATOR = create_estimator(estimator_name, **estimator_kwargs)
    _CFG = cfg


def _extract_one(task: tuple[str, str, str]) -> dict:
    """task = (clip_id, video_path, out_path)."""
    clip_id, video_path, out_path = task
    out = Path(out_path)
    t0 = time.time()

    try:
        if not _CFG.get("overwrite", False) and is_valid_npz(out):
            return asdict(ExtractResult(clip_id=clip_id, ok=True, skipped=True))

        coords, mask, visibility = _ESTIMATOR.process_video(video_path)

        # Trim bounds are computed and stored, not applied.
        if _CFG.get("trim_idle", True):
            start, end = features.trim_idle(coords, mask)
        else:
            start, end = 0, coords.shape[0]

        _, norm_report = features.normalize(coords, mask)

        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()

        meta = {
            "clip_id": clip_id,
            "source": str(video_path),
            "fps": fps,
            "n_frames": int(coords.shape[0]),
            "trim_start": int(start),
            "trim_end": int(end),
            "shoulder_coverage": norm_report.shoulder_coverage,
            "normalization_fallback": norm_report.fallback_used,
            "mean_shoulder_scale": norm_report.mean_shoulder_px,
            "estimator": _ESTIMATOR.name,
        }

        dtype = np.dtype(_CFG.get("dtype", "float32"))
        tmp = out.with_name(out.name + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        # Pass an open file handle, not a path: np.savez_compressed appends
        # ".npz" to any path that does not already end in it, which would write
        # "<clip>.npz.tmp.npz" and make the rename below fail.
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                coords=coords.astype(dtype),
                mask=mask,
                visibility=visibility.astype(np.float32),
                meta=np.array(json.dumps(meta)),
            )
        tmp.replace(out)  # atomic: a killed run never leaves a half-written npz

        from . import layout

        lh = slice(layout.LHAND_START, layout.LHAND_END)
        rh = slice(layout.RHAND_START, layout.RHAND_END)
        fc = slice(layout.FACE_START, layout.FACE_END)
        return asdict(ExtractResult(
            clip_id=clip_id,
            ok=True,
            n_frames=int(coords.shape[0]),
            seconds=time.time() - t0,
            shoulder_coverage=norm_report.shoulder_coverage,
            left_hand_coverage=float(mask[:, lh].any(axis=1).mean()),
            right_hand_coverage=float(mask[:, rh].any(axis=1).mean()),
            face_coverage=float(mask[:, fc].any(axis=1).mean()),
            trim_start=int(start),
            trim_end=int(end),
        ))

    except Exception as exc:  # one bad video must not kill the run
        return asdict(ExtractResult(
            clip_id=clip_id,
            ok=False,
            seconds=time.time() - t0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
        ))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def extract_all(
    tasks: list[tuple[str, str, str]],
    *,
    estimator_name: str,
    estimator_kwargs: dict,
    cfg: dict,
    workers: int = 6,
    progress_every: int = 25,
    log_path: Path | None = None,
) -> list[dict]:
    """Run extraction over `tasks`, returning one result dict per clip."""
    results: list[dict] = []
    if not tasks:
        return results

    t0 = time.time()
    n = len(tasks)

    def _report(i: int, r: dict) -> None:
        if i % progress_every and i != n:
            return
        done = i
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed else 0.0
        eta = (n - done) / rate if rate else float("nan")
        fails = sum(1 for x in results if not x["ok"])
        print(
            f"  [{done}/{n}] {rate:.2f} clips/s  eta {eta / 60:.1f} min  "
            f"failed={fails}  last={r['clip_id']}",
            flush=True,
        )

    if workers <= 1:
        _init_worker(estimator_name, estimator_kwargs, cfg)
        for i, task in enumerate(tasks, 1):
            r = _extract_one(task)
            results.append(r)
            _report(i, r)
    else:
        ctx = get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(estimator_name, estimator_kwargs, cfg),
            maxtasksperchild=200,  # guards against native memory creep
        ) as pool:
            for i, r in enumerate(pool.imap_unordered(_extract_one, tasks, chunksize=4), 1):
                results.append(r)
                _report(i, r)

    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(json.dumps(results, indent=2))

    return results


def load_clip(
    path: Path | str, *, trim: bool = True
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load one .npz. Returns (coords, mask, meta), optionally idle-trimmed."""
    with np.load(path, allow_pickle=False) as z:
        coords = z["coords"].astype(np.float32)
        mask = z["mask"]
        meta = json.loads(str(z["meta"]))
    if trim:
        a, b = int(meta.get("trim_start", 0)), int(meta.get("trim_end", coords.shape[0]))
        if 0 <= a < b <= coords.shape[0]:
            coords, mask = coords[a:b], mask[a:b]
    return coords, mask, meta
