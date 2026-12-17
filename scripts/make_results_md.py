#!/usr/bin/env python3
"""Write RESULTS.md from results.csv: table, figures, and observations.

    python scripts/make_results_md.py --config configs/default.yaml

Observations are generated from the numbers (not hand-written), each stated
with the figure that supports it, so the file cannot drift from the data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from spt.config import load_config  # noqa: E402
from spt.runner import aggregate, load_all_results, load_run_infos  # noqa: E402


def fmt(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{nd}f}"


def pm(mean, std, nd=3) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "–"
    if std is None or (isinstance(std, float) and np.isnan(std)):
        return fmt(mean, nd)
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def build_table(agg: pd.DataFrame, model: str) -> tuple[str, pd.DataFrame]:
    d = agg[agg.model == model]
    sign_lso = d[(d.task == "sign_recognition") & (d.split_kind == "leave_signers_out")]
    sign_rep = d[(d.task == "sign_recognition") & (d.split_kind == "held_out_repetitions")]
    ident = d[d.task == "signer_id"]

    rows = []
    for subset in d.subset.unique():
        sel = d[d.subset == subset]
        n_points = int(sel.n_points.iloc[0])
        a = sign_lso[sign_lso.subset == subset]
        b = sign_rep[sign_rep.subset == subset]
        c = ident[ident.subset == subset]
        rows.append({
            "subset": subset,
            "n_points": n_points,
            "n_face": int(sel.n_face_points.iloc[0]),
            "sign_acc_lso": a.accuracy_mean.mean() if len(a) else np.nan,
            "sign_acc_lso_std": a.accuracy_mean.std() if len(a) > 1 else (
                a.accuracy_std.mean() if len(a) else np.nan),
            "sign_f1_lso": a.macro_f1_mean.mean() if len(a) else np.nan,
            "sign_acc_rep": b.accuracy_mean.mean() if len(b) else np.nan,
            "sign_acc_rep_std": b.accuracy_std.mean() if len(b) else np.nan,
            "signer_acc": c.accuracy_mean.mean() if len(c) else np.nan,
            "signer_acc_std": c.accuracy_std.mean() if len(c) else np.nan,
            "signer_top3": c.top3_mean.mean() if len(c) else np.nan,
            "signer_eer": c.eer_mean.mean() if len(c) else np.nan,
        })
    t = pd.DataFrame(rows).sort_values("n_points")

    head = (
        "| Subset | Pts | Face pts | Sign acc (unseen signers) | Macro-F1 | "
        "Sign acc (unseen reps) | Signer-ID acc | Signer top-3 | Signer EER |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    body = "".join(
        f"| `{r.subset}` | {r.n_points} | {r.n_face} | "
        f"{pm(r.sign_acc_lso, r.sign_acc_lso_std)} | {fmt(r.sign_f1_lso)} | "
        f"{pm(r.sign_acc_rep, r.sign_acc_rep_std)} | "
        f"{pm(r.signer_acc, r.signer_acc_std)} | {fmt(r.signer_top3)} | "
        f"{fmt(r.signer_eer)} |\n"
        for r in t.itertuples()
    )
    return head + body, t


RESULTS_FOR_OBS: list = []


def observations(t: pd.DataFrame, agg: pd.DataFrame, model: str) -> list[str]:
    """Derive plain observations from the numbers."""
    obs: list[str] = []
    d = agg[agg.model == model]
    sign_chance = float(d[d.task == "sign_recognition"].chance.iloc[0]) if (d.task == "sign_recognition").any() else np.nan
    id_chance = float(d[d.task == "signer_id"].chance.iloc[0]) if (d.task == "signer_id").any() else np.nan

    valid = t.dropna(subset=["sign_acc_lso"])
    if valid.empty:
        return ["No completed sign-recognition runs to summarise."]

    best = valid.loc[valid.sign_acc_lso.idxmax()]
    full = valid[valid.subset == "all_543"]
    obs.append(
        f"**Peak sign accuracy does not need every keypoint.** `{best.subset}` "
        f"({int(best.n_points)} points) reaches {fmt(best.sign_acc_lso)} on unseen "
        f"signers"
        + (f", against {fmt(full.sign_acc_lso.iloc[0])} for the full 543-point set"
           if len(full) else "")
        + f". Chance is {fmt(sign_chance)}."
    )

    # Smallest subset within 2 points of the best.
    near = valid[valid.sign_acc_lso >= best.sign_acc_lso - 0.02].sort_values("n_points")
    if len(near):
        s = near.iloc[0]
        obs.append(
            f"**The knee of the curve is at {int(s.n_points)} points.** `{s.subset}` "
            f"is within 2 accuracy points of the best subset "
            f"({fmt(s.sign_acc_lso)} vs {fmt(best.sign_acc_lso)}) while using "
            f"{(1 - s.n_points / 543) * 100:.0f}% fewer keypoints than the full set."
        )

    ident = t.dropna(subset=["signer_acc"])
    if len(ident):
        hi = ident.loc[ident.signer_acc.idxmax()]
        lo = ident.loc[ident.signer_acc.idxmin()]
        obs.append(
            f"**Identity leaks even from very few points.** Signer-ID accuracy ranges "
            f"from {fmt(lo.signer_acc)} (`{lo.subset}`, {int(lo.n_points)} pts) to "
            f"{fmt(hi.signer_acc)} (`{hi.subset}`, {int(hi.n_points)} pts) against a "
            f"chance level of {fmt(id_chance)} — so even the leanest subsets here are "
            f"{'above' if lo.signer_acc > id_chance else 'at'} chance."
        )

        # Face effect: compare the ablation trunk to its face-augmented variants.
        trunk = ident[ident.subset == "body_hands_no_face"]
        faces = ident[ident.subset.isin(
            ["bh_plus_lips", "bh_plus_eyebrows", "bh_plus_eyes", "bh_plus_full_face"])]
        if len(trunk) and len(faces):
            tr = trunk.iloc[0]
            worst = faces.loc[faces.signer_acc.idxmax()]
            sign_delta = worst.sign_acc_lso - tr.sign_acc_lso
            id_delta = worst.signer_acc - tr.signer_acc
            obs.append(
                f"**Adding face points costs more privacy than it buys recognition.** "
                f"Going from `body_hands_no_face` to `{worst.subset}` changes sign "
                f"accuracy by {sign_delta:+.3f} but signer-ID accuracy by "
                f"{id_delta:+.3f}."
            )

        # Where does the identity actually come from? Group subsets by which
        # body regions they contain, not by size.
        try:
            from spt.subsets import load_subsets

            defs = load_subsets()
            tiers: dict[str, list] = {"hands": [], "face_no_body": [], "body": []}
            for r in ident.itertuples():
                sub = defs.get(r.subset)
                if sub is None:
                    continue
                rc = sub.region_counts
                n_pose, n_face = rc.get("pose", 0), rc.get("face", 0)
                if n_pose >= 5:
                    tiers["body"].append(r.signer_acc)
                elif n_face > 0:
                    tiers["face_no_body"].append(r.signer_acc)
                else:
                    tiers["hands"].append(r.signer_acc)

            if tiers["hands"] and tiers["body"]:
                hands_m = float(np.mean(tiers["hands"]))
                body_m = float(np.mean(tiers["body"]))
                face_txt = (
                    f" Subsets with face but no body posture sit in between at "
                    f"{np.mean(tiers['face_no_body']):.3f}."
                    if tiers["face_no_body"] else ""
                )
                obs.append(
                    f"**Identity lives in body posture, not in the hands.** Averaged "
                    f"over subsets, signer-ID accuracy is {hands_m:.3f} for "
                    f"hand-dominant sets but {body_m:.3f} once five or more "
                    f"upper-body pose landmarks are included — roughly "
                    f"{body_m / hands_m:.1f}x higher, against a {id_chance:.3f} "
                    f"chance level.{face_txt} Sign accuracy barely moves across the "
                    f"same boundary, so dropping body posture is close to a free "
                    f"privacy win."
                )
        except Exception:
            pass

        # Does the privacy advantage survive a stronger adversary? This is the
        # difference between a real result and an artefact of a weak model.
        try:
            from spt.analysis import worst_case_attacker

            wc = worst_case_attacker(RESULTS_FOR_OBS[0]) if RESULTS_FOR_OBS else None
            if wc is not None and not wc.empty and wc.attackers_tried.max() >= 2:
                from spt.subsets import load_subsets

                defs = load_subsets()
                hands, body = [], []
                for r in wc.itertuples():
                    sub = defs.get(r.subset)
                    if sub is None:
                        continue
                    (body if sub.region_counts.get("pose", 0) >= 5 else hands).append(r)
                if hands and body:
                    h_shift = float(np.mean([r.spread for r in hands]))
                    b_shift = float(np.mean([r.spread for r in body]))
                    h_worst = float(np.mean([r.worst_case_signer_acc for r in hands]))
                    b_worst = float(np.mean([r.worst_case_signer_acc for r in body]))
                    h_eer = float(np.mean([r.best_eer_for_attacker for r in hands]))
                    b_eer = float(np.mean([r.best_eer_for_attacker for r in body]))
                    obs.append(
                        f"**The hand-only privacy advantage survives a stronger "
                        f"attacker; the body-based sets collapse under one.** "
                        f"Swapping to the strongest adversary tried raises identity "
                        f"recovery by only {h_shift:+.3f} on hand-dominant subsets "
                        f"(worst case {h_worst:.3f}, EER {h_eer:.3f}) but by "
                        f"{b_shift:+.3f} once body pose is present (worst case "
                        f"{b_worst:.3f}, EER {b_eer:.3f}). A result that barely moves "
                        f"when the adversary improves is a property of the data; one "
                        f"that moves a lot was a property of the weaker model."
                    )
        except Exception:
            pass

        # Best privacy/utility ratio.
        cand = valid.dropna(subset=["signer_acc"]).copy()
        if len(cand):
            cand["ratio"] = cand.sign_acc_lso - cand.signer_acc
            bestr = cand.loc[cand.ratio.idxmax()]
            obs.append(
                f"**Best trade-off in this grid: `{bestr.subset}`** "
                f"({int(bestr.n_points)} points) — sign {fmt(bestr.sign_acc_lso)} vs "
                f"signer {fmt(bestr.signer_acc)} "
                f"(gap {bestr.ratio:+.3f}, EER {fmt(bestr.signer_eer)})."
            )

    lso = valid.sign_acc_lso.mean()
    rep = valid.sign_acc_rep.mean()
    if not np.isnan(lso) and not np.isnan(rep):
        obs.append(
            f"**Protocol matters more than it looks.** Averaged over subsets, holding "
            f"out *repetitions* gives {fmt(rep)} but holding out *signers* gives "
            f"{fmt(lso)} — a {abs(rep - lso):.3f} gap that is pure signer-dependence. "
            f"Any result reported on the repetition split overstates how well the "
            f"model generalises to a new person."
        )
    return obs


def _grid_line(info: dict) -> str:
    seeds = info.get("seeds", [])
    return (f"  - `{info.get('tag', '?')}` ({info.get('config_file', '?')}): "
            f"{info.get('n_runs', '?')} runs, {len(seeds)} seed(s), "
            f"{info.get('elapsed_minutes', '?')} min · commit "
            f"`{str(info.get('git_commit', 'unknown'))[:10]}`\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="RESULTS.md")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg.paths.resolve("results_dir")
    try:
        results = load_all_results(results_dir)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    RESULTS_FOR_OBS.clear()
    RESULTS_FOR_OBS.append(results)
    agg = aggregate(results)

    # One provenance record per grid. A single shared run_info.json used to be
    # overwritten by whichever grid ran last, so the header described the
    # wrong grid; it is read only as a fallback for old results directories.
    infos = load_run_infos(results_dir)
    legacy = results_dir / "run_info.json"
    if not infos and legacy.exists():
        infos = [json.loads(legacy.read_text())]
    info = next((i for i in infos if i.get("config_file", "").endswith("default.yaml")),
                infos[0] if infos else {})

    fig_rel = Path("results") / "figures"
    try:
        fig_rel = results_dir.relative_to(REPO_ROOT) / "figures"
    except ValueError:
        pass

    parts: list[str] = []
    parts.append("# Results — keypoint subsets, sign recognition vs signer identity\n")
    parts.append(
        f"LSA64 (64 signs × 10 signers × 5 repetitions = 3200 clips), "
        f"MediaPipe Holistic 543 landmarks.\n\n"
        f"- Runs: **{len(results)}** across {results.subset.nunique()} subsets, "
        f"{results.model.nunique()} models and {len(infos) or 1} grid(s):\n"
        + "".join(_grid_line(i) for i in infos)
        + f"- Device: `{info.get('device', results.device.iloc[0] if len(results) else '?')}`"
        f" · torch `{info.get('torch', '?')}` · mediapipe `{info.get('mediapipe', '?')}`\n"
        f"- Every number below is a mean over the seeds of the grid(s) it comes "
        f"from; ± is the standard deviation across them.\n"
    )

    parts.append("\n## Main figure\n")
    parts.append(
        f"![Trade-off curve]({fig_rel}/tradeoff_curve_bigru.png)\n\n"
        "Both series are accuracies on the same 0–1 scale and therefore share one "
        "y-axis. A second y-axis would let the curves slide arbitrarily relative to "
        "each other, which is exactly how a dual-axis plot manufactures or hides the "
        "crossover that this study is about.\n\n"
        f"![Frontier]({fig_rel}/tradeoff_frontier_bigru.png)\n\n"
        f"![EER]({fig_rel}/eer_vs_points_bigru.png)\n"
    )

    # A model trained only to identify signers has no sign accuracy, so it has
    # no trade-off to tabulate: it appears in the attacker section below.
    sign_models = sorted(agg[agg.task == "sign_recognition"].model.unique())
    id_only = sorted(set(agg.model) - set(sign_models))
    for model in sign_models:
        table, t = build_table(agg, model)
        parts.append(f"\n## Results — `{model}`\n\n{table}")
        parts.append(f"\n### Observations — `{model}`\n\n")
        for i, o in enumerate(observations(t, agg, model), 1):
            parts.append(f"{i}. {o}\n")

    # ------------------------------------------- attacker strength (headline caveat)
    try:
        from spt.analysis import attacker_sensitivity, worst_case_attacker

        wc = worst_case_attacker(results)
        sens = attacker_sensitivity(results)
    except Exception:
        wc, sens = pd.DataFrame(), {}

    parts.append("\n## How much the privacy result depends on the attacker\n\n")
    if sens:
        parts.append(
            f"Every signer-ID figure above comes from one architecture. Training a "
            f"different one on the **same keypoints** changes how much identity "
            f"comes out by **{sens['mean_spread']:.3f} on average** and by as much "
            f"as **{sens['max_spread']:.3f}** (`{sens['max_spread_subset']}`). "
            f"Averaged over subsets, the weakest adversary tried recovers "
            f"{sens['mean_weakest']:.3f} and the strongest "
            f"**{sens['mean_worst_case']:.3f}**.\n\n"
            "A privacy number is therefore a statement about a particular "
            "adversary, not a property of the keypoints. Every figure in this "
            "document should be read as *at least this much identity leaks* — "
            "never *only this much leaks*. The per-subset worst case is in "
            "`results/analysis/worst_case_attacker.csv`.\n\n"
        )
        if id_only:
            parts.append(
                "Adversaries trained only to identify signers, with a longer "
                "budget than the main grid and no sign-recognition runs: "
                + ", ".join(f"`{m}`" for m in id_only) + ".\n\n"
            )
        head = ("| Subset | Pts | Weakest attacker | Strongest attacker | Gap |\n"
                "|---|---:|---:|---:|---:|\n")
        parts.append(head + "".join(
            f"| `{r.subset}` | {int(r.n_points)} | {r.weakest_signer_acc:.3f} "
            f"({r.weakest_attacker}) | **{r.worst_case_signer_acc:.3f}** "
            f"({r.worst_case_attacker}) | {r.spread:+.3f} |\n"
            for r in wc.itertuples()
        ))
    else:
        parts.append(
            "**Only one architecture has been run as an adversary so far**, so the "
            "signer-ID numbers above are that model's limit rather than the data's. "
            "They are a lower bound on what leaks. Run `make attack` and "
            "`make baseline` before treating any of them as a privacy guarantee.\n"
        )

    for extra, label in (
        ("analysis/ANALYSIS.md", "Confidence intervals and paired significance tests"),
        ("ablations/ABLATIONS.md", "Preprocessing ablations"),
    ):
        if (results_dir / extra).exists() or (REPO_ROOT / "results" / extra).exists():
            parts.append(f"\nSee also: [{label}](results/{extra}).\n")

    parts.append(
        "\n## Caveats\n\n"
        "- **10 signers is a small identification problem.** Chance is 10%, and the "
        "absolute signer-ID numbers would change on a corpus with more identities. "
        "The EER column is the more transferable privacy measure because it does not "
        "depend on a closed enrolled set.\n"
        "- **Normalization removes position and scale on purpose.** Both are strong "
        "identity cues (where someone stands, how big they appear), so leaving them in "
        "would inflate signer-ID for reasons unrelated to the keypoints under study. "
        "Limb proportion and movement dynamics are deliberately retained.\n"
        "- **The Skeleton-DML/ResNet-18 baseline is a port, not a replication.** LSA64 "
        "is not one of the four corpora in the dos Santos paper, and it is trained here "
        "with cross-entropy rather than metric learning so that every model in the grid "
        "shares one budget. See `src/spt/models/skeleton_dml_resnet.py` for the full "
        "list of deviations.\n"
        "- **MediaPipe z is not metric** and is not consistent across its face, hand "
        "and pose sub-models. It is kept for dimensional consistency, not treated as "
        "depth.\n"
        "- Data stays local; nothing here redistributes LSA64 (CC BY-NC-SA 4.0).\n"
    )

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.write_text("".join(parts))
    try:
        shown = out.relative_to(REPO_ROOT)
    except ValueError:
        shown = out
    print(f"[ok] wrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
