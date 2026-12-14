#!/usr/bin/env python3
"""Show pipeline progress: extraction, grid runs, and what is still missing.

    make status

Safe to run while a grid is in flight -- it reads the incremental
`results*_partial.csv` snapshots as well as finished files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import pandas as pd  # noqa: E402

from spt.config import load_config  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402


def bar(done: int, total: int, width: int = 28) -> str:
    if total <= 0:
        return "-" * width
    filled = int(width * done / total)
    return "#" * filled + "." * (width - filled)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()
    cfg = load_config(args.config)

    print(f"config: {args.config}  (tag={cfg.tag})\n")

    # ---------------------------------------------------------- extraction
    meta_csv = cfg.paths.resolve("metadata_csv")
    kp_dir = cfg.paths.resolve("keypoints_dir")
    if meta_csv.exists():
        n_clips = len(pd.read_csv(meta_csv))
        n_npz = len(list(kp_dir.glob("*.npz"))) if kp_dir.exists() else 0
        pct = 100 * n_npz / n_clips if n_clips else 0
        print(f"extraction  [{bar(n_npz, n_clips)}] {n_npz}/{n_clips}  ({pct:.1f}%)")
        if kp_dir.exists():
            size = sum(p.stat().st_size for p in kp_dir.glob("*.npz"))
            print(f"            {size / 1e9:.2f} GB of keypoints")
    else:
        print("extraction  no metadata.csv yet -- run `make metadata`")

    # --------------------------------------------------------------- grid
    results_dir = cfg.paths.resolve("results_dir")
    n_subsets = len(load_subsets())
    print()
    if not results_dir.exists():
        print("grid        not started")
        return 0

    found = sorted(results_dir.glob("results*.csv"))
    if not found:
        print("grid        not started")
        return 0

    for p in found:
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if df.empty:
            continue
        state = "running" if p.stem.endswith("_partial") else "complete"
        models = ", ".join(sorted(df.model.unique()))
        done_subsets = df.subset.nunique()
        print(f"{p.name:26s} {state:9s} {len(df):4d} runs  "
              f"{done_subsets}/{n_subsets} subsets  [{models}]")

        by_task = df.groupby("task").accuracy.agg(["count", "mean"])
        for task, row in by_task.iterrows():
            print(f"    {task:18s} {int(row['count']):4d} runs, mean acc {row['mean']:.3f}")
        if df.train_seconds.sum():
            print(f"    wall time so far: {df.train_seconds.sum() / 3600:.2f} h")

    figs = results_dir / "figures"
    n_figs = len(list(figs.glob("*.png"))) if figs.exists() else 0
    print(f"\nfigures     {n_figs} png")
    print(f"RESULTS.md  {'present' if (REPO_ROOT / 'RESULTS.md').exists() else 'not written yet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
