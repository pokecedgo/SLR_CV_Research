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
from spt.analysis import FIT_THRESHOLD, fit_quality  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

#: (control file, ablation file, label, what changes). Each ablation is read
#: against its own control, never another's.
ABLATIONS = [
    ("results_control.csv", "results_nonorm.csv",
     "No shoulder normalization",
     "Position in frame and apparent body size are restored. Both are "
     "identity cues that the main pipeline deliberately removes."),
    ("results_control.csv", "results_novel.csv",
     "No velocity channels",
     "Signing pace and smoothness are withheld. Motion dynamics identify "
     "people independently of anatomy."),
    ("results_std_control.csv", "results_std_nonorm.csv",
     "No shoulder normalization, standardized inputs",
     "The same swap with both arms z-scored from training statistics. That "
     "removes the input-scale and missing-hand side effects of switching "
     "normalization off while keeping position and size, so this is the "
     "comparison that isolates normalization."),
    ("results_control.csv", "results_std_control.csv",
     "Standardized inputs",
     "Every coordinate is z-scored with training statistics. Nothing is added "
     "or removed; only the scale the network sees changes."),
]
CONTROL_LABELS = {
    "results_control.csv": "normalization on, velocity on",
    "results_std_control.csv": "normalization on, velocity on, standardized inputs",
}


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for task, key in (("sign_recognition", "sign"), ("signer_id", "signer")):
        d = df[df.task == task]
        out[f"{key}_acc"] = float(d.accuracy.mean()) if len(d) else np.nan
        out[f"{key}_n"] = int(len(d))
    d = df[df.task == "signer_id"]
    out["eer"] = float(d.eer.mean()) if len(d) and d.eer.notna().any() else np.nan
    q = fit_quality(df).get("signer_id", {})
    out["signer_fit"] = q.get("loss_vs_chance", np.nan)
    out["signer_fitted"] = q.get("fitted", True)
    return out


def interpret(r: dict) -> str:
    """One paragraph per ablation, refusing to read an unfitted model."""
    label, d = r["ablation"], r["d_signer"]
    if not (r["signer_fitted"] and r["control_fitted"]):
        return (
            f"**{label}: not interpretable.** The signer-ID model did not fit "
            f"its training data (loss at {r['signer_fit']:.2f} of chance), so "
            f"the {d:+.3f} change in signer-ID measures failed training, not "
            "identity in the inputs. Do not cite it.\n\n"
        )
    if label == "Standardized inputs":
        if d > 0.02:
            return (
                f"**{label}:** signer-ID rises by **{d:+.3f}** and sign accuracy "
                f"moves {r['d_sign']:+.3f}. The identity was in the keypoints all "
                "along and the unstandardized network missed it, so its signer-ID "
                "figures understate what leaks.\n\n"
            )
        return (
            f"**{label}:** signer-ID changes by {d:+.3f}; input scale was not "
            "holding this attacker back.\n\n"
        )
    if "normalization" in label.lower():
        if d > 0.02:
            return (
                f"**{label}:** signer-ID rises by **{d:+.3f}**. That is the "
                "identity which shoulder-centring and scaling were suppressing, "
                "so the headline privacy figures are *conditional on* that "
                "normalization. A deployment that skips it leaks more.\n\n"
            )
        if d < -0.02:
            return (
                f"**{label}:** signer-ID *falls* by **{d:+.3f}** although both "
                "arms fitted, the opposite of the expected direction. Position "
                "and size are not helping this model identify signers.\n\n"
            )
        return (
            f"**{label}:** normalization barely moves signer-ID ({d:+.3f}), so "
            "the privacy result is not an artefact of it.\n\n"
        )
    if r["d_sign"] > -0.03 and d < -0.02:
        return (
            f"**{label}:** signer-ID falls by **{d:+.3f}** while sign accuracy "
            f"moves {r['d_sign']:+.3f}. That feature carries identity that "
            "recognition does not need -- a cheap privacy win.\n\n"
        )
    return (
        f"**{label}:** signer-ID changes by {d:+.3f} and sign accuracy by "
        f"{r['d_sign']:+.3f}; not a separable privacy lever here.\n\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/ablations")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    abl_dir = REPO_ROOT / args.dir
    controls = {}
    for cfile in dict.fromkeys(c for c, *_ in ABLATIONS):
        path = abl_dir / cfile
        if path.exists():
            controls[cfile] = summarise(pd.read_csv(path))
    if not controls:
        sys.exit(f"no control results in {abl_dir} -- run `make ablations` first")

    parts = ["# Preprocessing ablations\n\n"]
    parts.append(
        "Each row is an identical grid -- same 5 subsets, folds, seeds and "
        "training budget -- with exactly one preprocessing flag changed from "
        "its control. Differences are therefore attributable to that flag.\n\n"
    )
    for cfile, c in controls.items():
        parts.append(
            f"**Control** ({CONTROL_LABELS.get(cfile, cfile)}): sign "
            f"{c['sign_acc']:.3f}, signer-ID {c['signer_acc']:.3f}, "
            f"EER {c['eer']:.3f} over {c['sign_n'] + c['signer_n']} runs; "
            f"signer-ID training loss at {c['signer_fit']:.2f} of chance.\n\n"
        )

    head = ("| Ablation | Sign accuracy | Δ | Signer-ID | Δ | EER | Δ | Fit |\n"
            "|---|---:|---:|---:|---:|---:|---:|---|\n")
    body = ""
    rows = []
    for cfile, afile, label, _why in ABLATIONS:
        path = abl_dir / afile
        if cfile not in controls or not path.exists():
            body += f"| {label} | not run | | | | | | |\n"
            continue
        c = controls[cfile]
        a = summarise(pd.read_csv(path))
        fit = (f"{a['signer_fit']:.2f}" if a["signer_fitted"]
               else f"**{a['signer_fit']:.2f} — did not fit**")
        body += (
            f"| {label} | {a['sign_acc']:.3f} | {a['sign_acc'] - c['sign_acc']:+.3f} "
            f"| {a['signer_acc']:.3f} | {a['signer_acc'] - c['signer_acc']:+.3f} "
            f"| {a['eer']:.3f} | {a['eer'] - c['eer']:+.3f} | {fit} |\n"
        )
        rows.append({"ablation": label, "control": cfile, **a,
                     "control_fitted": c["signer_fitted"],
                     "d_sign": a["sign_acc"] - c["sign_acc"],
                     "d_signer": a["signer_acc"] - c["signer_acc"],
                     "d_eer": a["eer"] - c["eer"]})
        print(f"[ablation] {label}: sign {a['sign_acc'] - c['sign_acc']:+.3f}, "
              f"signer-ID {a['signer_acc'] - c['signer_acc']:+.3f}"
              + ("" if a["signer_fitted"] else "  (did not fit)"))
    parts.append(head + body)
    parts.append(
        f"\n*Fit* is the signer-ID model's final training loss as a fraction of "
        f"chance-level loss, ln(10). Above {FIT_THRESHOLD} the model has not "
        f"learned its own training set, and its test accuracy says nothing "
        f"about how much identity the inputs carry.\n"
    )

    parts.append("\n## What each result means\n\n")
    for _c, _a, label, why in ABLATIONS:
        parts.append(f"**{label}.** {why}\n\n")
    for r in rows:
        parts.append(interpret(r))

    out = abl_dir / "ABLATIONS.md"
    out.write_text("".join(parts))
    if rows:
        pd.DataFrame(rows).to_csv(abl_dir / "ablation_summary.csv", index=False)
    print(f"\n[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
