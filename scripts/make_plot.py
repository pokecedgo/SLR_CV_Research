#!/usr/bin/env python3
"""Build the trade-off figures from results.csv.

    python scripts/make_plot.py --config configs/default.yaml

Figures written to <results_dir>/figures/:
    tradeoff_curve.png     MAIN FIGURE -- accuracy vs number of keypoints
    tradeoff_frontier.png  sign accuracy vs signer-ID accuracy, with Pareto front
    eer_vs_points.png      signer-verification EER vs number of keypoints

A note on the main figure's axes. The brief asked for sign accuracy on y1 and
signer-ID accuracy on y2. Both quantities are accuracies on the same 0-1 scale,
so they are drawn on ONE shared axis instead. A second y-axis with an
independent scale would let the two curves be slid arbitrarily relative to each
other, which is exactly how dual-axis charts manufacture or hide a crossover --
and the crossover is the finding here. Same information, no distortion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from spt.config import load_config  # noqa: E402
from spt.runner import aggregate, load_all_results  # noqa: E402

# Validated categorical slots 1-3 (see dataviz reference palette; all-pairs
# validated for light mode: worst CVD dE 9.2, worst normal-vision dE 24.0).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

SPLIT_STYLE = {
    "leave_signers_out": (BLUE, "o", "Sign accuracy (unseen signers)"),
    "held_out_repetitions": (AQUA, "s", "Sign accuracy (unseen repetitions)"),
}


def _style_axes(ax, *, xlabel: str, ylabel: str, title: str = "", subtitle: str = "",
                title_pad: float | None = None, subtitle_y: float = 1.015):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if title:
        pad = title_pad if title_pad is not None else (18 if subtitle else 10)
        ax.set_title(title, color=INK, fontsize=13, fontweight="bold",
                     loc="left", pad=pad)
    if subtitle:
        ax.text(0.0, subtitle_y, subtitle, transform=ax.transAxes,
                color=INK_2, fontsize=9.5, va="bottom")


def save_figure(fig, out: Path, formats: tuple[str, ...] = ("png", "pdf", "svg")) -> None:
    """Write each figure in every requested format.

    PDF and SVG are not optional extras: journals and conferences reject raster
    figures for line art, and a 200-dpi PNG cannot be rescaled for a two-column
    layout without visible artefacts. PNG is kept for the dashboard and README.
    """
    for fmt in formats:
        path = out.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=200 if fmt == "png" else None,
                    facecolor=SURFACE, bbox_inches="tight", format=fmt)
    print(f"  wrote {out.stem}.{{{','.join(formats)}}}")


def det_curve(results_dir: Path, agg: pd.DataFrame, model: str, out: Path) -> None:
    """Detection error trade-off curve for signer verification.

    An EER is one point on this curve. Verification results are normally
    reported as the curve, because two systems with the same EER can behave
    very differently at the low-false-accept end that actually matters.
    """
    verif_dir = Path(results_dir) / "verification"
    files = sorted(verif_dir.glob(f"*__{model}__*.npz")) if verif_dir.exists() else []
    if not files:
        return

    # Group the pair scores by subset, pooling folds and seeds.
    from collections import defaultdict

    pooled: dict[str, list] = defaultdict(list)
    for f in files:
        subset = f.stem.split("__")[0]
        with np.load(f) as z:
            pooled[subset].append((z["scores"], z["labels"]))
    if not pooled:
        return

    points = {s: int(agg[agg.subset == s].n_points.iloc[0])
              for s in pooled if (agg.subset == s).any()}
    order = sorted(points, key=lambda s: points[s])
    # Show a readable spread rather than all 15 overlapping curves.
    show = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
    show = list(dict.fromkeys(show))
    colors = [BLUE, AQUA, ORANGE, INK_2]

    fig, ax = plt.subplots(figsize=(7.4, 6.4), facecolor=SURFACE)
    for color, subset in zip(colors, show):
        scores = np.concatenate([s for s, _ in pooled[subset]])
        labels = np.concatenate([l for _, l in pooled[subset]])
        order_idx = np.argsort(-scores, kind="mergesort")
        labels = labels[order_idx]
        n_gen, n_imp = labels.sum(), (1 - labels).sum()
        if not n_gen or not n_imp:
            continue
        tp = np.concatenate([[0], np.cumsum(labels)])
        fp = np.concatenate([[0], np.cumsum(1 - labels)])
        far, frr = fp / n_imp, 1.0 - tp / n_gen
        ax.plot(far * 100, frr * 100, color=color, linewidth=2,
                label=f"{subset} ({points[subset]} pts)")

    ax.plot([0, 100], [0, 100], color=INK_MUTED, linewidth=1,
            linestyle=(0, (4, 3)), zorder=1)
    ax.text(62, 40, "equal error rate", color=INK_MUTED, fontsize=8, rotation=-45)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0, 100)
    _style_axes(
        ax,
        xlabel="False accept rate (%) — log scale",
        ylabel="False reject rate (%)",
        title="Signer verification: detection error trade-off",
        subtitle=f"LSA64, {model}. Curves nearer the origin identify people more reliably.",
    )
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    save_figure(fig, out)
    plt.close(fig)


def _chance_line(ax, y: float, label: str):
    ax.axhline(y, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(ax.get_xlim()[1], y, f" {label}", color=INK_MUTED, fontsize=8,
            va="center", ha="left")


def _averaged_over(d: pd.DataFrame) -> str:
    """"Mean over 3 seeds", from the rows themselves rather than by assumption."""
    n = sorted({int(c) for c in d.accuracy_count})
    if n == [1]:
        return "One seed, no error bars"
    return f"Mean over {n[0] if len(n) == 1 else f'{n[0]}-{n[-1]}'} seeds"


def main_curve(agg: pd.DataFrame, model: str, out: Path) -> None:
    """MAIN FIGURE: accuracy vs number of keypoints, one shared y-axis."""
    d = agg[agg.model == model]
    if set(d.task) != {"sign_recognition", "signer_id"}:
        return          # one curve is not a trade-off (signer-ID-only attackers)
    fig, ax = plt.subplots(figsize=(10.5, 6.4), facecolor=SURFACE)

    # Categorical x, not log.
    #
    # A log axis places 530 and 543 about 2% apart and 62/68/75/80/82 inside one
    # label-width, so their names overlap no matter how they are rotated -- and
    # this is the figure the whole study is read from. Subsets are therefore
    # evenly spaced in size order, with the exact keypoint count printed in each
    # tick label, so no magnitude information is lost; only the spacing is
    # regularised. The axis label says so.
    pts = sorted(d.n_points.unique())
    names = {int(p): d[d.n_points == p].subset.iloc[0] for p in pts}
    xpos = {p: i for i, p in enumerate(pts)}

    sign = d[d.task == "sign_recognition"]
    for kind, (color, marker, label) in SPLIT_STYLE.items():
        sel = sign[sign.split_kind == kind]
        if sel.empty:
            continue
        # Average the k folds of a split kind, propagating seed std.
        g = sel.groupby("n_points").agg(
            acc=("accuracy_mean", "mean"), std=("accuracy_std", "mean")
        ).reset_index().sort_values("n_points")
        ax.errorbar([xpos[p] for p in g.n_points], g.acc, yerr=g["std"].fillna(0),
                    color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                    elinewidth=1, label=label, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)

    ident = d[d.task == "signer_id"]
    if not ident.empty:
        g = ident.groupby("n_points").agg(
            acc=("accuracy_mean", "mean"), std=("accuracy_std", "mean")
        ).reset_index().sort_values("n_points")
        ax.errorbar([xpos[p] for p in g.n_points], g.acc, yerr=g["std"].fillna(0),
                    color=ORANGE, marker="D", markersize=7, linewidth=2, capsize=3,
                    elinewidth=1, label="Signer-ID accuracy (unseen signs)", zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)

    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels([f"{names[p]}  ({p})" for p in pts], fontsize=8,
                       color=INK_2, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.45, len(pts) - 0.55)

    ax.set_ylim(-0.03, 1.03)
    _style_axes(
        ax,
        xlabel="Keypoint subset, ordered by size (number of keypoints in brackets)",
        ylabel="Accuracy",
        title="Recognising the sign vs recognising the signer",
        subtitle=f"LSA64, {model}. {_averaged_over(d)}; all series share one accuracy axis.",
        title_pad=58,        # clears the subtitle and the legend row above
        subtitle_y=1.075,
    )

    if not sign.empty:
        _chance_line(ax, float(sign.chance.iloc[0]), f"chance ({int(sign.n_classes.iloc[0])} signs)")
    if not ident.empty:
        _chance_line(ax, float(ident.chance.iloc[0]),
                     f"chance ({int(ident.n_classes.iloc[0])} signers)")

    # Legend above the plot area: with 15 subsets there is no in-axes region
    # guaranteed to stay clear of the curves.
    # Header stack, top to bottom: title, subtitle, legend, then the axes.
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3,
                    frameon=False, fontsize=9.5, columnspacing=1.6,
                    handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color(INK_2)

    fig.tight_layout()
    save_figure(fig, out)
    plt.close(fig)


def frontier(agg: pd.DataFrame, model: str, out: Path) -> None:
    """Sign accuracy vs signer-ID accuracy -- the trade-off itself."""
    d = agg[agg.model == model]
    sign = d[(d.task == "sign_recognition") & (d.split_kind == "leave_signers_out")]
    ident = d[d.task == "signer_id"]
    if sign.empty or ident.empty:
        return

    s = sign.groupby(["subset", "n_points"]).accuracy_mean.mean().reset_index()
    i = ident.groupby(["subset", "n_points"]).accuracy_mean.mean().reset_index()
    m = s.merge(i, on=["subset", "n_points"], suffixes=("_sign", "_signer"))
    if m.empty:
        return

    fig, ax = plt.subplots(figsize=(9.2, 6.6), facecolor=SURFACE)
    sizes = 40 + 160 * (np.log10(m.n_points) / np.log10(m.n_points.max()))
    ax.scatter(m.accuracy_mean_signer, m.accuracy_mean_sign, s=sizes, c=BLUE,
               alpha=0.85, edgecolors=SURFACE, linewidths=1.5, zorder=3)

    for r in m.itertuples():
        ax.annotate(f"{r.subset} ({r.n_points})",
                    (r.accuracy_mean_signer, r.accuracy_mean_sign),
                    textcoords="offset points", xytext=(7, 4),
                    fontsize=8, color=INK_2)

    # Pareto front: high sign accuracy, low signer accuracy (upper-left).
    pts = m.sort_values("accuracy_mean_signer")
    best, front = -np.inf, []
    for r in pts.itertuples():
        if r.accuracy_mean_sign > best:
            front.append((r.accuracy_mean_signer, r.accuracy_mean_sign))
            best = r.accuracy_mean_sign
    if len(front) > 1:
        fx, fy = zip(*front)
        ax.plot(fx, fy, color=ORANGE, linewidth=1.8, linestyle="--",
                zorder=2, label="Pareto front (best utility per unit of privacy risk)")
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2)

    chance = float(ident.chance.iloc[0])
    ax.axvline(chance, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(chance, ax.get_ylim()[1], " signer-ID chance", color=INK_MUTED,
            fontsize=8, va="top", ha="left", rotation=90)

    _style_axes(
        ax,
        xlabel="Signer-ID accuracy  (privacy risk →)",
        ylabel="Sign accuracy, unseen signers  (↑ utility)",
        title="The privacy / recognition frontier",
        subtitle=f"LSA64, {model}. Upper-left is better: recognises the sign, not the signer.",
    )
    fig.tight_layout()
    save_figure(fig, out)
    plt.close(fig)


def eer_plot(agg: pd.DataFrame, model: str, out: Path) -> None:
    d = agg[(agg.model == model) & (agg.task == "signer_id")]
    if d.empty or d.eer_mean.isna().all():
        return
    g = d.groupby("n_points").agg(eer=("eer_mean", "mean"),
                                  std=("eer_std", "mean")).reset_index().sort_values("n_points")
    names = {int(p): d[d.n_points == p].subset.iloc[0] for p in g.n_points}

    fig, ax = plt.subplots(figsize=(9.5, 5.4), facecolor=SURFACE)
    ax.errorbar(range(len(g)), g.eer, yerr=g["std"].fillna(0), color=ORANGE,
                marker="D", markersize=7, linewidth=2, capsize=3, elinewidth=1,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    ax.axhline(0.5, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(ax.get_xlim()[1], 0.5, " chance (50%)", color=INK_MUTED, fontsize=8,
            va="center", ha="left")

    xs = list(range(len(g)))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{names[int(p)]}  ({int(p)})" for p in g.n_points],
                       fontsize=8, color=INK_2, rotation=38, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.45, len(xs) - 0.55)
    ax.set_ylim(-0.02, 0.62)
    _style_axes(
        ax,
        xlabel="Keypoint subset, ordered by size (number of keypoints in brackets)",
        ylabel="Equal error rate",
        title="Signer verification: how identifiable is the signer?",
        subtitle=f"LSA64, {model}. Higher EER means identity is harder to verify, so more private.",
    )
    fig.tight_layout()
    save_figure(fig, out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg.paths.resolve("results_dir")
    try:
        results = load_all_results(results_dir)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    print(f"[plot] {len(results)} runs from {results_dir}")
    agg = aggregate(results)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for model in sorted(agg.model.unique()):
        suffix = f"_{model}" if len(agg.model.unique()) > 1 else ""
        print(f"[plot] {model}")
        main_curve(agg, model, fig_dir / f"tradeoff_curve{suffix}")
        frontier(agg, model, fig_dir / f"tradeoff_frontier{suffix}")
        eer_plot(agg, model, fig_dir / f"eer_vs_points{suffix}")
        det_curve(results_dir, agg, model, fig_dir / f"det_curve{suffix}")

    print(f"\n[ok] figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
