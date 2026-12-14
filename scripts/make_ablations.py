#!/usr/bin/env python3
"""Compare the preprocessing ablations against their matched control.

    python scripts/make_ablations.py

Two preprocessing choices sit inside every privacy number this study reports,
and neither is neutral:

  normalization  centres on the shoulders and scales by shoulder width, which
                 deletes where the signer stands and how large they appear
  velocity       appends per-frame deltas, which adds signing pace

Both are identity cues. A reviewer is entitled to ask whether the privacy
result is an artefact of them. This reads the control and ablation grids --
identical except for one flag each -- and reports the delta.

Writes results/ablations/ABLATIONS.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ABLATIONS = {
    "results_nonorm.csv": (
        "No shoulder normalization",
        "Position in frame and apparent body size are restored. Both are "
        "identity cues that the main pipeline deliberately removes.",
    ),
    "results_novel.csv": (
        "No velocity channels",
        "Signing pace and smoothness are withheld. Motion dynamics identify "
        "people independently of anatomy.",
    ),
}


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for task, key in (("sign_recognition", "sign"), ("signer_id", "signer")):
        d = df[df.task == task]
        out[f"{key}_acc"] = float(d.accuracy.mean()) if len(d) else np.nan
        out[f"{key}_n"] = int(len(d))
    d = df[df.task == "signer_id"]
    out["eer"] = float(d.eer.mean()) if len(d) and d.eer.notna().any() else np.nan
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/ablations")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    abl_dir = REPO_ROOT / args.dir
    control_path = abl_dir / "results_control.csv"
    if not control_path.exists():
        sys.exit(f"{control_path} not found -- run `make ablations` first")
    control = pd.read_csv(control_path)

    parts = ["# Preprocessing ablations\n\n"]
    parts.append(
        "Each row is the identical grid -- same 5 subsets, folds, seeds and "
        "training budget -- with exactly one preprocessing flag changed. "
        "Differences are therefore attributable to that flag and nothing "
        "else.\n\n"
    )

    c = summarise(control)
    parts.append(
        f"**Control** (normalization on, velocity on): sign "
        f"{c['sign_acc']:.3f}, signer-ID {c['signer_acc']:.3f}, "
        f"EER {c['eer']:.3f} over {c['sign_n'] + c['signer_n']} runs.\n\n"
    )

    head = ("| Ablation | Sign accuracy | Δ | Signer-ID | Δ | EER | Δ |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n")
    body = ""
    rows = []
    for fname, (label, _why) in ABLATIONS.items():
        path = abl_dir / fname
        if not path.exists():
            body += f"| {label} | not run | | | | | |\n"
            continue
        a = summarise(pd.read_csv(path))
        body += (
            f"| {label} | {a['sign_acc']:.3f} | {a['sign_acc'] - c['sign_acc']:+.3f} "
            f"| {a['signer_acc']:.3f} | {a['signer_acc'] - c['signer_acc']:+.3f} "
            f"| {a['eer']:.3f} | {a['eer'] - c['eer']:+.3f} |\n"
        )
        rows.append({"ablation": label, **a,
                     "d_sign": a["sign_acc"] - c["sign_acc"],
                     "d_signer": a["signer_acc"] - c["signer_acc"],
                     "d_eer": a["eer"] - c["eer"]})
        print(f"[ablation] {label}: sign {a['sign_acc'] - c['sign_acc']:+.3f}, "
              f"signer-ID {a['signer_acc'] - c['signer_acc']:+.3f}")

    parts.append(head + body)
    parts.append("\n## What each result means\n\n")
    for fname, (label, why) in ABLATIONS.items():
        parts.append(f"**{label}.** {why}\n\n")

    for r in rows:
        if r["ablation"].startswith("No shoulder"):
            if r["d_signer"] > 0.02:
                parts.append(
                    f"Turning normalization off raises signer-ID by "
                    f"**{r['d_signer']:+.3f}**. That is the identity which "
                    "shoulder-centring and scaling were suppressing, and it means "
                    "the headline privacy figures are *conditional on* that "
                    "normalization. A deployment that skips it leaks more.\n\n"
                )
            elif r["d_signer"] < -0.02:
                parts.append(
                    f"Turning normalization off *lowers* signer-ID by "
                    f"**{r['d_signer']:+.3f}**, which is the opposite of the "
                    "expected direction -- most likely the unnormalised inputs are "
                    "simply harder to fit. This should be investigated before the "
                    "normalization choice is defended in print.\n\n"
                )
            else:
                parts.append(
                    "Normalization barely moves signer-ID "
                    f"({r['d_signer']:+.3f}), so the privacy result is not an "
                    "artefact of it. That is the convenient outcome and is worth "
                    "stating explicitly.\n\n"
                )
        if r["ablation"].startswith("No velocity"):
            if r["d_signer"] < -0.02 and r["d_sign"] > -0.03:
                parts.append(
                    f"Dropping velocity lowers signer-ID by **{r['d_signer']:+.3f}** "
                    f"while sign accuracy moves {r['d_sign']:+.3f}. Pace is "
                    "carrying identity that recognition does not need -- a cheap "
                    "privacy win available at deployment.\n\n"
                )
            else:
                parts.append(
                    f"Dropping velocity changes signer-ID by {r['d_signer']:+.3f} "
                    f"and sign accuracy by {r['d_sign']:+.3f}; motion dynamics are "
                    "not a separable privacy lever here.\n\n"
                )

    out = abl_dir / "ABLATIONS.md"
    out.write_text("".join(parts))
    if rows:
        pd.DataFrame(rows).to_csv(abl_dir / "ablation_summary.csv", index=False)
    print(f"\n[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
