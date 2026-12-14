#!/usr/bin/env python3
"""Run the pose estimator over every video. Resumable and parallel.

    python scripts/extract_keypoints.py --config configs/default.yaml
    python scripts/extract_keypoints.py --config configs/smoke.yaml --workers 4

Safe to interrupt and re-run: completed clips are skipped, and each .npz is
written atomically so a kill mid-write cannot leave a corrupt file.
Failures are logged to <keypoints_dir>/../extraction_log.json and listed at
the end; they never abort the run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import pandas as pd  # noqa: E402

from spt.config import load_config  # noqa: E402
from spt.extract import extract_all, is_valid_npz, npz_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="process at most N clips")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    meta_csv = cfg.paths.resolve("metadata_csv")
    if not meta_csv.exists():
        sys.exit(f"{meta_csv} not found -- run scripts/build_metadata.py first")

    df = pd.read_csv(meta_csv)
    data_root = cfg.paths.resolve("data_root")
    kp_dir = cfg.paths.resolve("keypoints_dir")
    kp_dir.mkdir(parents=True, exist_ok=True)

    workers = args.workers if args.workers is not None else cfg.extraction.workers
    overwrite = args.overwrite or cfg.extraction.overwrite

    tasks = []
    already = 0
    for row in df.itertuples():
        out = npz_path(kp_dir, row.clip_id)
        if not overwrite and is_valid_npz(out):
            already += 1
            continue
        video = data_root / row.path
        tasks.append((row.clip_id, str(video), str(out)))

    if args.limit:
        tasks = tasks[: args.limit]

    print(f"[extract] {len(df)} clips total | {already} already done | "
          f"{len(tasks)} to process | workers={workers}")
    print(f"[extract] estimator={cfg.pose.estimator} dtype={cfg.extraction.dtype} "
          f"trim_idle={cfg.extraction.trim_idle}")
    if not tasks:
        print("[extract] nothing to do")
        return 0

    estimator_kwargs = {
        "min_detection_confidence": cfg.pose.min_detection_confidence,
        "min_tracking_confidence": cfg.pose.min_tracking_confidence,
        "model_complexity": cfg.pose.model_complexity,
    }
    worker_cfg = {
        "trim_idle": cfg.extraction.trim_idle,
        "dtype": cfg.extraction.dtype,
        "overwrite": overwrite,
    }

    t0 = time.time()
    log_path = kp_dir.parent / "extraction_log.json"
    results = extract_all(
        tasks,
        estimator_name=cfg.pose.estimator,
        estimator_kwargs=estimator_kwargs,
        cfg=worker_cfg,
        workers=workers,
        log_path=log_path,
    )
    elapsed = time.time() - t0

    ok = [r for r in results if r["ok"] and not r["skipped"]]
    failed = [r for r in results if not r["ok"]]

    print(f"\n[extract] {len(ok)} extracted, {len(failed)} failed in {elapsed / 60:.1f} min")
    if ok:
        import statistics as st

        print(f"          mean {st.mean(r['n_frames'] for r in ok):.0f} frames/clip, "
              f"{st.mean(r['seconds'] for r in ok):.2f}s/clip")
        print("          coverage -- "
              f"shoulders {st.mean(r['shoulder_coverage'] for r in ok):.1%}, "
              f"face {st.mean(r['face_coverage'] for r in ok):.1%}, "
              f"L hand {st.mean(r['left_hand_coverage'] for r in ok):.1%}, "
              f"R hand {st.mean(r['right_hand_coverage'] for r in ok):.1%}")

    if failed:
        print(f"\n[FAILED] {len(failed)} clips (full detail in {log_path.name}):")
        for r in failed[:10]:
            print(f"  {r['clip_id']}: {r['error'].splitlines()[0]}")
        if len(failed) > 10:
            print(f"  ... and {len(failed) - 10} more")
        print("Re-run this command to retry only the failures.")

    print(f"\n[log] {log_path}")
    print("\nNext: python scripts/run_grid.py --config " + args.config)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
