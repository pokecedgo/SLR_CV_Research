#!/usr/bin/env python3
"""One-off: give the attack study's larger BiGRU its own id, `bigru_large`.

The 2026-12-14 attack grid (`configs/attack.yaml`) trained a BiGRU with
hidden 384 / 3 layers under the plain name "bigru" -- the same id as the main
grid's hidden 160 / 2 layer model. This script relabels what that grid wrote,
so it matches what the grid writes now that the config carries
`label: bigru_large`:

  * rows of results_attack.csv with tag lsa64-attack and model bigru
  * the grid's per-run confusion (.npy) and verification (.npz) files,
    `<subset>__signer_id_held_out_signs_fold{1,2,3}__bigru__s0.*`

Those files sit at the same paths the signer-folds grid used for its own
seed-0 runs, which they overwrote. A file is renamed only if it was written
after the signer-folds grid finished, i.e. only if it is the attack's. The
signer-folds originals are regenerated separately (see the commit message).

Nothing is deleted, numbers are not touched, and running it twice is a no-op.

    python scripts/migrations/label_attack_bigru.py [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TAG, OLD, NEW = "lsa64-attack", "bigru", "bigru_large"
# The main grid's BiGRU has ~0.78M parameters; the attack's ~7.1M. A row is
# relabelled only if its parameter count says it is the large model.
LARGE_MIN_PARAMS = 2_000_000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    csv = RESULTS / "results_attack.csv"
    df = pd.read_csv(csv)
    sel = (df.tag == TAG) & (df.model == OLD)
    small = sel & (df.n_parameters < LARGE_MIN_PARAMS)
    if small.any():
        sys.exit(f"refusing: {int(small.sum())} '{OLD}' row(s) in {csv.name} "
                 f"look like the main grid's model, not the attack's")
    print(f"{csv.name}: relabel {int(sel.sum())} row(s) {OLD} -> {NEW}")
    if not args.dry_run and sel.any():
        df.loc[sel, "model"] = NEW
        df.to_csv(csv, index=False)

    cutoff = os.path.getmtime(RESULTS / "results_signerfolds.csv")
    attack_rows = df[(df.tag == TAG) & df.model.isin([OLD, NEW])]
    moved = skipped = 0
    for sub_dir, ext in [("confusion", "npy"), ("verification", "npz")]:
        for r in attack_rows.itertuples():
            src = RESULTS / sub_dir / f"{r.subset}__{r.split_name}__{OLD}__s{r.seed}.{ext}"
            dst = src.with_name(src.name.replace(f"__{OLD}__", f"__{NEW}__"))
            if not src.exists() or dst.exists():
                continue
            if os.path.getmtime(src) <= cutoff:
                skipped += 1     # predates the attack grid: not its file
                continue
            moved += 1
            if not args.dry_run:
                src.rename(dst)
    print(f"per-run files: renamed {moved}, left alone {skipped}"
          + (" (dry run)" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
