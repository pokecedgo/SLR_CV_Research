#!/usr/bin/env python3
"""Run one round: one dataset + one keypoint subset.

    python scripts/run_round.py --subset fingertips_10 --preset quick

The Rounds page starts this in the background. It calls scripts/run_grid.py
unchanged and records which step is running, for the flow chart.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402
from spt.studio import live  # noqa: E402
from spt.studio.store import load_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", help="a run folder prepared by the app")
    ap.add_argument("--subset")
    ap.add_argument("--preset", choices=live.PRESETS, default="quick")
    ap.add_argument("--dataset", default="lsa64")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.subset:
        try:
            run_dir = live.new_run(args.subset, args.preset, args.dataset,
                                   load_settings(), REPO_ROOT / "results")
        except live.RoundError as e:
            sys.exit(str(e))
    else:
        ap.error("give a run folder or --subset")
    status = live.execute(run_dir)
    print(f"{status['state']}: {status['error'] or run_dir}")
    return 0 if status["state"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
