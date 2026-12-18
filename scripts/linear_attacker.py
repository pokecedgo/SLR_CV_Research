#!/usr/bin/env python3
"""Identify signers with a linear model on each clip's average pose.

    python scripts/linear_attacker.py

Uses the 5 sign folds of configs/signer_folds.yaml, so every run pairs with one
of the main BiGRU's. Runs on the CPU in a few minutes. Writes
results/results_linear.csv, which `make analysis` and `make results` pick up
as one more attacker.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402
from spt.config import load_config  # noqa: E402
from spt.linear import run_linear_attacker  # noqa: E402
from spt.runner import write_run_info  # noqa: E402

RESULTS_NAME = "results_linear.csv"
TAG = "lsa64-linear"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/signer_folds.yaml")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg.paths.resolve("results_dir")
    t0 = time.time()
    results = run_linear_attacker(cfg, tag=TAG)
    results.to_csv(results_dir / RESULTS_NAME, index=False)
    write_run_info(results_dir, cfg, RESULTS_NAME, results, tag=TAG,
                   config_file=args.config, elapsed_seconds=time.time() - t0)
    print(f"[ok] {len(results)} runs -> {results_dir / RESULTS_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
