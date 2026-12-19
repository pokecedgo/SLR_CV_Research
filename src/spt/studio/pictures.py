"""Pictures for the weekly emails and the paper, drawn from saved results.

Everything comes from result tables and a generic figure. Nothing here opens a
video, a frame or a keypoint file, so a picture can never show a participant.
"""

from __future__ import annotations

import io
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.figure import Figure

from .body import BONES, body_points, kept_points
from .rounds import SIGN_PROTOCOL, Round, load_rounds, pct

SIGN, WHO, STRONG = "#2a78d6", "#eb6834", "#a83c10"
INK, SOFT, RULE, FAINT = "#10151c", "#5a626e", "#dfe3e8", "#c9d0d8"
SANS = ["Helvetica Neue", "Arial", "DejaVu Sans"]
SERIF = ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"]


class NoData(RuntimeError):
    """The results a picture needs do not exist yet."""


@dataclass(frozen=True)
class Data:
    results_dir: Path
    rounds: list[Round]             # full rounds of the main model, fewest points first

    @classmethod
    def load(cls, results_dir: Path, settings: dict) -> Data:
        main = settings["rounds"]["primary_model"]
        full = {}
        for r in load_rounds(results_dir, settings):
            if r.model == main and not r.quick:
                full[r.dataset, r.subset] = r           # a later round replaces an earlier one
        if not full:
            raise NoData("No full rounds are finished yet.")
        return cls(Path(results_dir), sorted(full.values(), key=lambda r: r.n_points))


@dataclass(frozen=True)
class Picture:
    name: str                       # shown in the menu
    near: str                       # placed after the first paragraph with these words
    draw: Callable[[Data], Figure]
    alt: str


# ------------------------------------------------------------------- drawing
def png(fig: Figure, dpi: int = 200) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()


def _sheet(title: str, sub: str, foot: str, height: float = 5.4) -> Figure:
    """An empty picture with its headline, one line under it, and a footnote."""
    fig = Figure(figsize=(9.4, height), facecolor="white")
    fig.text(.04, 1 - .34 / height, title, fontsize=17, fontweight="bold", color=INK, va="center")
    fig.text(.04, 1 - .67 / height, sub, fontsize=11, color=SOFT, va="center")
    fig.text(.04, .2 / height, foot, fontsize=8.5, color=SOFT, va="center")
    return fig


def _axes(fig: Figure, left=.04, right=.96, top=1.0, bottom=.75):
    """Axes placed in inches from the top and bottom, so headlines never collide."""
    h = fig.get_size_inches()[1]
    return fig.add_axes((left, bottom / h, right - left, 1 - (top + bottom) / h))


def _clean(ax, grid: str) -> None:
    ax.grid(True, axis=grid, color=RULE, linewidth=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=SOFT, length=0)


def _percent(axis) -> None:
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))


def _where(d: Data) -> str:
    r = d.rounds[0]
    return f"{r.dataset.upper()}: {r.n_signs} signs, {r.n_signers} signers, {r.n_clips:,} videos."


def draw_body(ax, subset: str, color: str = SIGN, size: float = 5) -> None:
    pts, keep = body_points(), kept_points(subset)
    for a, b in BONES:
        ax.plot(*zip(pts[a], pts[b]), color=FAINT, linewidth=.8, solid_capstyle="round", zorder=1)
    head = matplotlib.patches.Ellipse(*_head(pts), facecolor="none", edgecolor=FAINT, linewidth=.8)
    ax.add_patch(head)
    ax.scatter([pts[i][0] for i in keep], [pts[i][1] for i in keep], s=size, color=color,
               linewidths=0, zorder=3)
    # Stop just below the hips, unless the set keeps points on the legs.
    ax.set_xlim(18, 182)
    ax.set_ylim(252, 10)
    ax.set_aspect("equal")
    ax.axis("off")


def _head(pts) -> tuple[tuple[float, float], float, float]:
    xs, ys = [p[0] for p in pts[:468]], [p[1] for p in pts[:468]]
    return (((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2),
            1.12 * (max(xs) - min(xs)), 1.1 * (max(ys) - min(ys)))


def _rows(fig: Figure, rows: list[tuple], colors: tuple[str, str], names: tuple[str, str],
          chance: float | None, left: float = .33):
    """One line per keypoint set, with two dots joined by a bar."""
    ax = _axes(fig, left=left, right=.95, top=1.4, bottom=.85)
    for y, (_, a, b) in enumerate(rows):
        ax.plot([a, b], [y, y], color=FAINT, linewidth=3, zorder=1, solid_capstyle="round")
        ax.scatter([a], [y], s=52, color=colors[0], zorder=3, edgecolors="white")
        ax.scatter([b], [y], s=52, color=colors[1], zorder=3, edgecolors="white")
    if chance is not None:
        ax.axvline(chance, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        ax.text(chance, -.95, f" guessing, {pct(chance)}", fontsize=9, color=INK, va="center")
    ax.set_ylim(len(rows) - .4, -1.3 if chance is not None else -.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5, color=INK)
    _clean(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    _percent(ax.xaxis)
    _key(fig, list(zip(colors, names)))
    return ax


def _key(fig: Figure, items: list[tuple[str, str]]) -> None:
    h, x = fig.get_size_inches()[1], .04
    for color, name in items:
        fig.text(x, 1 - 1.04 / h, "●", color=color, fontsize=11, va="center")
        fig.text(x + .02, 1 - 1.04 / h, name, color=INK, fontsize=10.5, va="center")
        x += .05 + .0093 * len(name)


def _name(r: Round) -> str:
    return f"{r.title.removesuffix(f' ({r.n_points})')}, {r.n_points}"


# -------------------------------------------------------------- the pictures
def splits(d: Data) -> Figure:
    res = pd.read_csv(d.results_dir / "results.csv")
    res = res[(res.task == "sign_recognition") & (res.model == d.rounds[0].model)]
    by = res.groupby(["subset", "split_kind"]).accuracy.mean().unstack()
    new, same = by[SIGN_PROTOCOL], by["held_out_repetitions"]
    fig = _sheet(f"New signers are harder: {pct(new.mean())}, not {pct(same.mean())}",
                 f"Signs read correctly with each keypoint set. Averages over {len(by)} sets: "
                 f"{100 * same.mean():.1f}% and {100 * new.mean():.1f}%.",
                 _where(d) + " The number after each name is how many points it keeps.", 6.6)
    rows = [(_name(r), new[r.subset], same[r.subset]) for r in d.rounds if r.subset in by.index]
    ax = _rows(fig, rows, (SIGN, "#8fa3b8"),
               ("People the model has never seen", "People it has seen, new repetition"), None)
    ax.set_xlim(.75, 1.0)
    ax.set_xlabel("Signs read correctly (scale starts at 75%)", color=SOFT, fontsize=9.5)
    return fig


def keypoint_sets(d: Data) -> Figure:
    n = len(d.rounds)
    cols = 5
    rows = -(-n // cols)
    fig = _sheet(f"{n} keypoint sets, from {d.rounds[0].n_points} points to "
                 f"{d.rounds[-1].n_points}",
                 "Blue dots are the points the model is allowed to see. Everything else is "
                 "thrown away.", "The figure is a drawing, not a real signer.", 1.35 + 2.3 * rows)
    h = fig.get_size_inches()[1]
    w = .92 / cols
    for i, r in enumerate(d.rounds):
        x, top = .04 + w * (i % cols), 1 - (.95 + 2.3 * (i // cols)) / h
        ax = fig.add_axes((x, top - 1.65 / h, w, 1.65 / h))
        draw_body(ax, r.subset, size=3 if r.n_points > 100 else 5)
        fig.text(x + w / 2, top - 1.77 / h, f"{r.n_points}", ha="center", va="center",
                 fontsize=13, fontweight="bold", color=INK)
        fig.text(x + w / 2, top - 1.87 / h, textwrap.fill(r.title.removesuffix(f' ({r.n_points})'), 25), ha="center", va="top",
                 fontsize=8.5, color=SOFT, linespacing=1.1)
    return fig


def tradeoff(d: Data) -> Figure:
    best = max(d.rounds, key=lambda r: r.sign_norm - max(r.signer_norm, r.strongest_norm))
    fig = _sheet(f"{best.n_points} points keep signs readable and the signer hard to name",
                 f"With {best.title.lower()}, the sign is right {pct(best.sign_acc)} of the time "
                 f"and the signer {pct(best.strongest_acc)} (guessing gets "
                 f"{pct(best.signer_chance)}).",
                 _where(d) + " Signs are tested on new people, signers on new signs.", 5.8)
    _curve(_axes(fig, left=.08, right=.95, top=1.4, bottom=1.4), d.rounds, 9)
    _key(fig, [(SIGN, "Sign read correctly"), (WHO, "Signer named, main model"),
               (STRONG, "Signer named, strongest model")])
    return fig


def _curve(ax, rounds: list[Round], fs: float, names: bool = True) -> None:
    """Sign and signer scores, one evenly spaced column per keypoint set."""
    xs = range(len(rounds))
    ax.plot(xs, [max(r.strongest_acc, r.signer_acc) for r in rounds], color=STRONG,
            linewidth=1.3, linestyle=(0, (3, 2)), marker="o", markersize=3)
    for f, c in (("signer_acc", WHO), ("sign_acc", SIGN)):
        ax.plot(xs, [getattr(r, f) for r in rounds], color=c, linewidth=2, marker="o",
                markersize=5.5, markeredgecolor="white")
    chance = rounds[0].signer_chance
    ax.axhline(chance, color=INK, linewidth=.9, linestyle=(0, (4, 3)), zorder=0)
    ax.text(len(rounds) - .55, chance - .02, "guessing the signer", ha="right", va="top",
            fontsize=fs - 1, color=INK)
    ax.set_xlim(-.5, len(rounds) - .5)
    ax.set_ylim(0, 1.03)
    if names:
        ax.set_xticks(list(xs), [textwrap.fill(f"{r.n_points}  {r.title}", 21) for r in rounds],
                      rotation=38, ha="right", rotation_mode="anchor", fontsize=fs - 1.5)
    else:
        ax.set_xticks(list(xs), [str(r.n_points) for r in rounds], fontsize=fs)
        ax.set_xlabel("Number of keypoints kept", fontsize=fs)
    ax.tick_params(axis="y", labelsize=fs)
    _clean(ax, "y")
    _percent(ax.yaxis)


def attackers(d: Data) -> Figure:
    rows = [(_name(r), min(a["accuracy"] for a in r.attackers),
             max(a["accuracy"] for a in r.attackers)) for r in d.rounds if len(r.attackers) > 1]
    if not rows:
        raise NoData("Only one model has been tried at naming the signer.")
    gap = max(rows, key=lambda r: r[2] - r[1])
    n = max(len(r.attackers) for r in d.rounds)
    fig = _sheet("How private a set looks depends on who is trying",
                 f"Same points, {n} different models naming the signer. Biggest gap: "
                 f"{gap[0].rsplit(',', 1)[0]}, {pct(gap[1])} to {pct(gap[2])}.",
                 _where(d) + " The models were not all trained alike. Every score means "
                 "“at least this much leaks”.", 6.6)
    ax = _rows(fig, rows, ("#f0ab8a", STRONG), ("Weakest model tried", "Strongest model tried"),
               d.rounds[0].signer_chance)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Signer named correctly", color=SOFT, fontsize=9.5)
    return fig


def spread(d: Data) -> Figure:
    r0 = d.rounds[0]
    fig = _sheet("How much each signer score moves between tests",
                 f"Dot: average. Bar: one standard deviation across {r0.signer_folds} groups of "
                 "signs held out for testing.",
                 _where(d) + f" Main model only, {r0.n_seeds} random starts per group.", 6.4)
    ax = _axes(fig, left=.33, right=.95, top=1.05, bottom=.85)
    for y, r in enumerate(d.rounds):
        ax.errorbar(r.signer_acc, y, xerr=r.signer_sd, fmt="o", color=WHO, markersize=7,
                    elinewidth=2.5, capsize=4, markeredgecolor="white")
    ax.axvline(r0.signer_chance, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    ax.text(r0.signer_chance, -.95, f" guessing, {pct(r0.signer_chance)}", fontsize=9, color=INK,
            va="center")
    ax.set_ylim(len(d.rounds) - .4, -1.3)
    ax.set_yticks(range(len(d.rounds)), [_name(r) for r in d.rounds], fontsize=9.5)
    _clean(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, 1)
    _percent(ax.xaxis)
    ax.set_xlabel("Signer named correctly", color=SOFT, fontsize=9.5)
    return fig


def preprocessing(d: Data) -> Figure:
    path = d.results_dir / "ablations" / "ablation_summary.csv"
    if not path.exists():
        raise NoData("The preprocessing checks have not been run yet.")
    t = pd.read_csv(path)
    # A pair where either model failed to learn its training data says nothing.
    t = t[t.signer_fitted & t.control_fitted]
    if t.empty:
        raise NoData("None of the preprocessing checks trained well enough to show.")
    plain = {"No velocity channels": "Without movement speed",
             "No shoulder normalization, standardized inputs": "Keeping position and body size",
             "Standardized inputs": "Putting every input on the same scale"}
    top = t.loc[t.d_signer.abs().idxmax()]
    name = plain.get(top.ablation, top.ablation)
    fig = _sheet("Which preparation steps change how easily a signer is named",
                 f"Biggest change: “{name}”, {100 * top.d_signer:+.0f} points. Each row changes "
                 "one step and nothing else.",
                 "LSA64, 5 keypoint sets averaged. Checks where a model failed to train are left "
                 "out.", 2.4 + .62 * len(t))
    rows = [(plain.get(r.ablation, r.ablation), r.signer_acc - r.d_signer, r.signer_acc)
            for r in t.itertuples()]
    ax = _rows(fig, rows, ("#8fa3b8", WHO), ("Before the change", "After the change"),
               d.rounds[0].signer_chance, left=.36)
    ax.set_xlim(0, .8)
    ax.set_xlabel("Signer named correctly", color=SOFT, fontsize=9.5)
    return fig


def few_vs_all(d: Data) -> Figure:
    best = max(d.rounds, key=lambda r: r.sign_norm - max(r.signer_norm, r.strongest_norm))
    most = d.rounds[-1]
    if best is most:
        raise NoData("This needs at least two different keypoint sets.")
    fig = _sheet("Fewer points: signs stay readable, the person gets harder to name",
                 "The best balance found so far, next to keeping every point.",
                 _where(d) + " Signer: the strongest model tried on those points.", 5.2)
    h = 5.2
    for i, r in enumerate((best, most)):
        x = .04 + .48 * i
        draw_body(fig.add_axes((x, .5 / h, .21, 3.55 / h)), r.subset, size=14 if i == 0 else 3)
        fig.text(x + .225, 1 - 1.5 / h, f"{r.n_points} points", fontsize=15, fontweight="bold",
                 color=INK)
        fig.text(x + .225, 1 - 1.75 / h, r.title, fontsize=10.5, color=SOFT)
        for j, (v, c, what, guess) in enumerate((
                (r.sign_acc, SIGN, "sign read correctly", r.sign_chance),
                (max(r.strongest_acc, r.signer_acc), WHO, "signer named", r.signer_chance))):
            y = 1 - (2.5 + 1.15 * j) / h
            fig.text(x + .225, y, pct(v), fontsize=30, fontweight="bold", color=c)
            fig.text(x + .225, y - .24 / h, f"{what} (guessing: {pct(guess)})", fontsize=9.5,
                     color=SOFT)
    return fig


PICTURES: dict[str, Picture] = {
    "splits": Picture("New people vs people it has seen", "holding out", splits,
                      "Sign accuracy for each keypoint set, on new people and on known people"),
    "keypoint_sets": Picture("Every keypoint set, drawn on a body", "keypoint count", keypoint_sets,
                             "A drawn figure for each keypoint set, showing the points it keeps"),
    "tradeoff": Picture("The trade-off curve", "trade-off", tradeoff,
                        "Sign and signer accuracy against the number of keypoints kept"),
    "attackers": Picture("Weakest vs strongest model at naming the signer", "stronger", attackers,
                         "Signer accuracy of the weakest and strongest model on each set"),
    "spread": Picture("How much each signer score moves", "paired", spread,
                      "Signer accuracy for each set with one standard deviation"),
    "preprocessing": Picture("What each preparation step changes", "normalisation", preprocessing,
                             "Signer accuracy before and after each preparation step"),
    "few_vs_all": Picture("A few points vs every point", "establishes", few_vs_all,
                          "The best balanced set beside the full set, with both scores"),
}


def draw(name: str, data: Data) -> bytes:
    with matplotlib.rc_context({"font.family": SANS}):
        return png(PICTURES[name].draw(data), 170)


# ---------------------------------------------------------- figures for the paper
COLUMN = 3.25                       # inches, the width of one column of text


def paper_curve(rounds: list[Round]) -> bytes:
    """Only called with locked-in rounds: nothing else may reach the paper."""
    with matplotlib.rc_context({"font.family": SERIF}):
        fig = Figure(figsize=(COLUMN, 2.5), facecolor="white")
        _curve(fig.add_axes((.13, .17, .85, .73)), sorted(rounds, key=lambda r: r.n_points),
               7.5, names=False)
        for x, c, t in ((.13, SIGN, "Sign"), (.31, WHO, "Signer, main model"),
                        (.68, STRONG, "Signer, strongest")):
            fig.text(x, .955, "●", color=c, fontsize=7, va="center")
            fig.text(x + .035, .955, t, color=INK, fontsize=7.5, va="center")
        return png(fig, 300)


def paper_points(rounds: list[Round]) -> tuple[bytes, float]:
    """The kept points of each locked-in set, and the picture's height / width."""
    rounds = sorted(rounds, key=lambda r: r.n_points)
    cols = min(4, max(2, len(rounds)))
    n_rows = -(-len(rounds) // cols)
    each = 1.5 if cols == 4 else 1.6
    with matplotlib.rc_context({"font.family": SERIF}):
        fig = Figure(figsize=(COLUMN, each * n_rows), facecolor="white")
        for i, r in enumerate(rounds):
            in_row = min(cols, len(rounds) - cols * (i // cols))
            x = (i % cols + (cols - in_row) / 2) / cols
            y = 1 - (i // cols + 1) / n_rows
            ax = fig.add_axes((x, y + .24 / n_rows, 1 / cols, .75 / n_rows))
            draw_body(ax, r.subset, size=1.2 if r.n_points > 100 else 3.5)
            fig.text(x + .5 / cols, y + .22 / n_rows, textwrap.fill(
                f"{r.title} ({r.n_points})", 17 if cols == 4 else 26), fontsize=7, ha="center",
                va="top", color=INK, linespacing=1.05)
        return png(fig, 300), each * n_rows / COLUMN
