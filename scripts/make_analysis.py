#!/usr/bin/env python3
"""Statistical analysis: worst-case attacker, CIs, and paired significance tests.

    python scripts/make_analysis.py --config configs/default.yaml

Writes <results_dir>/analysis/:
    worst_case_attacker.csv   per subset, the strongest identity extraction
    comparisons.csv           paired tests for the claims the paper makes
    ANALYSIS.md               the same, written out

These are the three things a mean +/- std table cannot answer: how much the
privacy result depends on which adversary you train, whether a difference
survives a test that respects the pairing, and how wide the interval actually
is with only three seeds.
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

from spt.analysis import (  # noqa: E402
    attacker_sensitivity,
    compare_subsets,
    worst_case_attacker,
)
from spt.config import load_config  # noqa: E402
from spt.runner import load_all_results  # noqa: E402

# The comparisons the write-up actually relies on.
CLAIMS = [
    # (a, b, task, what the comparison is for)
    ("one_hand_21", "all_543", "sign_recognition",
     "A 21-point hand subset matches or beats the full 543-point set"),
    ("fingertips_10", "all_543", "sign_recognition",
     "Ten fingertips match the full set"),
    ("body_hands_no_face", "hands_plus_shoulders", "signer_id",
     "Adding upper-body pose raises identity leakage"),
    ("body_hands_no_face", "hands_plus_shoulders", "sign_recognition",
     "...while sign accuracy is unaffected"),
    ("bh_plus_full_face", "body_hands_no_face", "signer_id",
     "Adding the full face raises identity leakage"),
    ("bh_plus_lips", "body_hands_no_face", "signer_id",
     "Adding lips alone raises identity leakage"),
    ("all_543", "dos_santos_75", "signer_id",
     "The full set leaks more identity than pose+hands"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg.paths.resolve("results_dir")
    try:
        res = load_all_results(results_dir)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    out_dir = results_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts: list[str] = ["# Statistical analysis\n"]

    models = sorted(res.model.unique())
    parts.append(
        f"Built from {len(res)} runs across {len(models)} model(s): "
        f"{', '.join(f'`{m}`' for m in models)}.\n"
    )

    # ------------------------------------------------- worst-case attacker
    wc = worst_case_attacker(res)
    print(f"[analysis] {len(res)} runs, attackers: {models}")
    if not wc.empty:
        wc.to_csv(out_dir / "worst_case_attacker.csv", index=False)
        sens = attacker_sensitivity(res)

        parts.append("\n## Worst-case attacker\n")
        parts.append(
            "A privacy figure is a statement about one adversary. An attacker "
            "picks their own architecture, so the reportable number per subset "
            "is the **maximum** identity recovered by any model tried. Every "
            "figure below should be read as *at least this much leaks*, never "
            "*only this much leaks*.\n\n"
        )
        head = ("| Subset | Pts | Weakest attacker | Strongest attacker | "
                "Worst-case signer-ID | Best EER for attacker | Spread |\n"
                "|---|---:|---|---|---:|---:|---:|\n")
        body = "".join(
            f"| `{r.subset}` | {int(r.n_points)} | {r.weakest_signer_acc:.3f} "
            f"({r.weakest_attacker}) | **{r.worst_case_signer_acc:.3f}** "
            f"({r.worst_case_attacker}) | {r.worst_case_signer_acc:.3f} | "
            f"{r.best_eer_for_attacker:.3f} | {r.spread:+.3f} |\n"
            for r in wc.itertuples()
        )
        parts.append(head + body)

        if sens:
            parts.append(
                f"\nAcross the {sens['subsets_with_multiple_attackers']} subsets "
                f"with more than one adversary, swapping the attacker changes "
                f"signer-ID accuracy by **{sens['mean_spread']:.3f} on average** "
                f"and up to **{sens['max_spread']:.3f}** "
                f"(`{sens['max_spread_subset']}`). Mean over subsets: "
                f"{sens['mean_weakest']:.3f} for the weakest adversary vs "
                f"**{sens['mean_worst_case']:.3f}** for the strongest.\n\n"
                "That spread is the headline caveat of this study: a privacy "
                "claim derived from a single model is not a property of the "
                "keypoints.\n"
            )
            print(f"[analysis] attacker spread: mean {sens['mean_spread']:.3f}, "
                  f"max {sens['max_spread']:.3f} ({sens['max_spread_subset']})")
    else:
        parts.append("\n## Worst-case attacker\n\nNo identification runs found.\n")

    # ----------------------------------------------------- paired comparisons
    parts.append("\n## Paired comparisons\n")
    parts.append(
        "Sign-flip permutation test over matched pairs, with a bootstrap CI over "
        "the same paired differences, at two levels:\n\n"
        "- **Runs** pairs every (split, seed, model). Seeds of one split share "
        "all their training and test clips, so these pairs are not independent "
        "and this p-value is optimistic.\n"
        "- **Splits** averages over seeds first, so one pair is one model on one "
        "split. This is the conservative test and the one to cite. "
        "UNDERPOWERED means there are too few splits for *any* effect to reach "
        "p < 0.05; read the CI instead.\n\n"
    )
    rows = []
    head = ("| Claim | Comparison | Mean A | Mean B | Difference [95% CI] | "
            "p, runs (n) | p, splits (n) | Verdict, splits |\n"
            "|---|---|---:|---:|---|---:|---:|---|\n")
    body = ""
    for a, b, task, claim in CLAIMS:
        runs = compare_subsets(res, a, b, task=task)
        cmp = compare_subsets(res, a, b, task=task, unit="split")
        if runs is None or cmp is None:
            body += (f"| {claim} | `{a}` vs `{b}` | – | – | not enough paired "
                     "runs | – | – | – |\n")
            continue
        verdict = f"**{cmp.verdict}**" if cmp.significant else cmp.verdict
        body += (
            f"| {claim} | `{a}` vs `{b}` ({task.replace('_', ' ')}) | "
            f"{cmp.mean_a:.3f} | {cmp.mean_b:.3f} | "
            f"{cmp.diff:+.3f} [{cmp.ci_lo:+.3f}, {cmp.ci_hi:+.3f}] | "
            f"{runs.p_value:.4f} ({runs.n_pairs}) | "
            f"{cmp.p_value:.4f} ({cmp.n_pairs}) | {verdict} |\n"
        )
        rows.append({
            "claim": claim, "subset_a": a, "subset_b": b, "task": task,
            "mean_a": cmp.mean_a, "mean_b": cmp.mean_b, "diff": cmp.diff,
            "ci_lo": cmp.ci_lo, "ci_hi": cmp.ci_hi,
            "p_splits": cmp.p_value, "n_splits": cmp.n_pairs,
            "p_runs": runs.p_value, "n_runs": runs.n_pairs,
            "underpowered": cmp.underpowered, "significant": cmp.significant,
        })
        print(f"[analysis] {cmp.describe()}")
    parts.append(head + body)

    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "comparisons.csv", index=False)

    n_seeds = res.seed.nunique()
    parts.append(
        f"\n**On interval width.** With {n_seeds} seeds a standard deviation is "
        "almost uninformative; the intervals above come from resampling the "
        "paired run differences. A difference whose CI straddles zero should "
        "not be reported as an effect, however large the point estimate.\n"
    )

    (out_dir / "ANALYSIS.md").write_text("".join(parts))
    print(f"\n[ok] wrote {out_dir / 'ANALYSIS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
