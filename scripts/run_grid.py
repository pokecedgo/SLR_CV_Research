#!/usr/bin/env python3
"""Run the whole experiment grid and write results.

    python scripts/run_grid.py --config configs/default.yaml

Writes:
    <results_dir>/results.csv        one row per (subset, split, model, seed)
    <results_dir>/aggregated.csv     mean/std across seeds
    <results_dir>/tradeoff.csv       the table behind the main figure
    <results_dir>/confusion/*.npy    per-run confusion matrices
    <results_dir>/run_info_<stem>.json  config, versions, git commit, timings
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

from spt.buildinfo import build_info  # noqa: E402
from spt.config import load_config  # noqa: E402
from spt.runner import aggregate, run_grid, run_info_path, tradeoff_table  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg.paths.resolve("results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(cfg.paths.results_name).stem      # e.g. "results" or "results_resnet"
    partial = results_dir / f"{stem}_partial.csv"

    t0 = time.time()
    results = run_grid(cfg, verbose=not args.quiet, progress_path=partial)
    elapsed = time.time() - t0

    results_path = results_dir / cfg.paths.results_name
    results.to_csv(results_path, index=False)
    aggregate(results).to_csv(results_dir / f"aggregated_{stem}.csv", index=False)
    tradeoff_table(results).to_csv(results_dir / f"tradeoff_{stem}.csv", index=False)

    if partial.exists():
        partial.unlink()

    import mediapipe
    import numpy
    import torch

    info = {
        "config_file": args.config,
        "tag": cfg.tag,
        "spt_version": __spt_version__,
        "git_commit": git_commit(),
        "uncommitted_code": build_info().local_changes,
        "elapsed_minutes": round(elapsed / 60, 2),
        "n_runs": len(results),
        "seeds": cfg.seeds,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "mediapipe": mediapipe.__version__,
        "device": results.device.iloc[0] if len(results) else "n/a",
    }
    run_info_path(results_dir, cfg.paths.results_name).write_text(json.dumps(info, indent=2))

    print(f"\n[ok] {len(results)} runs in {elapsed / 60:.1f} min")
    print(f"     {results_path}")
    print(f"     {results_dir / f'aggregated_{stem}.csv'}")
    print(f"     {results_dir / f'tradeoff_{stem}.csv'}")
    print("\nNext: python scripts/make_plot.py --config " + args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
