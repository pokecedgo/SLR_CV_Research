#!/usr/bin/env python3
"""Build the metadata CSV: path, sign_id, signer_id, repetition (+ labels).

    python scripts/build_metadata.py --config configs/default.yaml

The LSA64 archive ships no README, so the filename field order is *inferred*
from the inventory: the three fields have distinct cardinalities (64 signs,
10 signers, 5 repetitions), which determines the mapping uniquely. The
resolved order is printed and recorded so it is auditable.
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
from spt.datasets import build_adapter  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None, help="override metadata CSV path")
    ap.add_argument("--non-strict", action="store_true",
                    help="warn instead of failing on inventory problems")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    adapter = build_adapter(cfg)
    out_path = Path(args.out) if args.out else (REPO_ROOT / cfg.paths.metadata_csv)

    print(f"[dataset] {adapter.name}  root={adapter.root}")

    sub = cfg.subsample
    if sub.active:
        if cfg.dataset.field_order == "auto":
            sys.exit(
                "subsample is active but dataset.field_order is 'auto'.\n"
                "Field order is inferred from full-corpus cardinalities (64/10/5), "
                "which a slice cannot satisfy. Build the full metadata CSV first "
                "to learn the order, then set it explicitly in the smoke config."
            )
        print(f"[subsample] signs={sub.signs or 'all'} signers={sub.signers or 'all'} "
              f"reps={sub.repetitions or 'all'}")

        original_discover = adapter.discover

        def filtered_discover():
            recs = original_discover()
            if sub.signs:
                recs = [r for r in recs if r.sign_id in set(sub.signs)]
            if sub.signers:
                recs = [r for r in recs if r.signer_id in set(sub.signers)]
            if sub.repetitions:
                recs = [r for r in recs if r.repetition in set(sub.repetitions)]
            if not recs:
                sys.exit("subsample filter matched zero clips")
            return recs

        adapter.discover = filtered_discover  # type: ignore[method-assign]

    # Cardinality checks are meaningless on a slice, so relax them there.
    strict = not args.non_strict and not sub.active
    records = adapter.write_metadata_csv(out_path, strict=strict)

    order = getattr(adapter, "resolved_order", None)
    if order:
        if cfg.dataset.field_order == "auto":
            print(f"[filename order] INFERRED from inventory cardinalities: {order}")
            print("                 (64 signs / 10 signers / 5 repetitions are distinct,")
            print("                  so this assignment is the only one consistent with the data)")
        else:
            print(f"[filename order] taken from config (not inferred): {order}")

    readme = getattr(adapter, "archive_readme", lambda: None)()
    print(f"[archive README] {'found -- cross-check it' if readme else 'none shipped in the archive'}")

    df = pd.read_csv(out_path)
    print(f"\n[ok] wrote {out_path.relative_to(REPO_ROOT)}  ({len(df)} rows)")
    print(f"     signs={df.sign_id.nunique()}  signers={df.signer_id.nunique()}  "
          f"reps={df.repetition.nunique()}")
    print(f"     clips per (sign, signer) cell: "
          f"{df.groupby(['sign_id', 'signer_id']).size().unique().tolist()}")
    if df.sign_label.notna().any() and (df.sign_label.astype(str) != "").any():
        sample = df.drop_duplicates("sign_id").head(5)[["sign_id", "sign_label"]]
        print("     labels: " + ", ".join(f"{r.sign_id}={r.sign_label}" for r in sample.itertuples()))

    print("\nNext: python scripts/extract_keypoints.py --config " + args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
