"""Rounds: one dataset + one keypoint subset, read from saved results.

Every number comes from the functions the report already uses
(`tradeoff_table`, `worst_case_attacker`), so a report card can never disagree
with RESULTS.md. This module only names, compares and explains them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..analysis import worst_case_attacker
from ..config import load_config
from ..runner import load_all_results, load_run_infos, tradeoff_table
from ..subsets import load_subsets
from .store import read_json

SIGN_PROTOCOL = "leave_signers_out"
ROUNDS_DIR = "rounds"          # results/rounds/<run>/ holds rounds run from the app


@dataclass(frozen=True)
class Round:
    id: str
    dataset: str
    subset: str
    model: str
    n_points: int
    regions: dict
    sign_acc: float
    sign_chance: float
    sign_sd: float
    signer_acc: float
    signer_chance: float
    signer_sd: float
    n_signs: int
    n_signers: int
    n_runs: int
    n_seeds: int
    sign_folds: int
    signer_folds: int
    strongest_acc: float
    strongest_model: str
    n_attackers: int
    n_clips: int = 0
    attackers: tuple[dict, ...] = ()   # every model tried on signer ID, with its setup
    order: int = 0
    quick: bool = False
    finished: str = ""         # empty for rounds that predate the app
    title: str = ""
    points_phrase: str = ""

    @property
    def sign_norm(self) -> float:
        return normalise(self.sign_acc, self.sign_chance)

    @property
    def signer_norm(self) -> float:
        return normalise(self.signer_acc, self.signer_chance)

    @property
    def strongest_norm(self) -> float:
        return normalise(self.strongest_acc, self.signer_chance)


def normalise(acc: float, chance: float) -> float:
    """0 = random guessing, 1 = perfect. Can be slightly negative."""
    return (acc - chance) / (1 - chance)


# ------------------------------------------------------------------- loading
def describe_points(subset: str, regions: dict, settings: dict) -> tuple[str, str]:
    """(title, phrase) such as ("Both hands", "hand points")."""
    named = settings.get("subset_names", {}).get(subset)
    if named:
        return named["name"], named["points"]
    parts = []
    if regions.get("left_hand", 0) + regions.get("right_hand", 0):
        parts.append("hand")
    if regions.get("face", 0):
        parts.append("face")
    if regions.get("pose", 0):
        parts.append("body")
    words = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return subset, f"{words} points".strip()


def _datasets_by_tag(results_dir: Path) -> dict[str, str]:
    """Which dataset each grid ran on, from the config its run_info names."""
    out = {}
    for info in load_run_infos(results_dir):
        try:
            out[info["tag"]] = load_config(info["config_file"]).dataset.name
        except Exception:           # config renamed or removed since the run
            continue
    return out


def _attackers(results: pd.DataFrame, subset: str) -> tuple[dict, ...]:
    """Each attacker's own budget: they were not all trained alike."""
    d = results[(results.subset == subset) & (results.task == "signer_id")]
    out = []
    for model, g in d.groupby("model", sort=False):
        epochs = int(g.epochs.max())
        out.append({"model": str(model), "accuracy": float(g.accuracy.mean()),
                    "epochs": epochs if epochs > 1 else None,     # LDA has no epochs
                    "seeds": int(g.seed.nunique()), "folds": int(g.split_name.nunique())})
    return tuple(sorted(out, key=lambda a: -a["accuracy"]))


def _rounds_from(results: pd.DataFrame, dataset: str, settings: dict, *,
                 prefix: str = "", quick: bool = False, finished: str = "",
                 start: int = 0) -> list[Round]:
    table = tradeoff_table(results)
    sign_col, sd_col = f"sign_acc__{SIGN_PROTOCOL}", f"sign_acc_std__{SIGN_PROTOCOL}"
    if not {sign_col, "signer_acc"} <= set(table):
        return []
    table = table.dropna(subset=[sign_col, "signer_acc"])
    best = worst_case_attacker(results).set_index("subset")
    defs = load_subsets()
    seen = {k: i for i, k in enumerate(
        dict.fromkeys(zip(results.model, results.subset)))}

    rounds = []
    for r in table.itertuples():
        row = r._asdict()
        d = results[(results.subset == r.subset) & (results.model == r.model)]
        sign = d[(d.task == "sign_recognition") & (d.split_kind == SIGN_PROTOCOL)]
        ident = d[d.task == "signer_id"]
        regions = dict(defs[r.subset].region_counts) if r.subset in defs else {}
        title, phrase = describe_points(r.subset, regions, settings)
        top = best.loc[r.subset]
        rounds.append(Round(
            id=prefix + f"{dataset}:{r.subset}:{r.model}",
            dataset=dataset, subset=r.subset, model=r.model,
            n_points=int(r.n_points), regions=regions,
            sign_acc=float(row[sign_col]), sign_sd=float(row[sd_col]),
            sign_chance=float(sign.chance.iloc[0]),
            signer_acc=float(r.signer_acc), signer_sd=float(r.signer_acc_std),
            signer_chance=float(r.signer_chance),
            n_signs=int(sign.n_classes.iloc[0]), n_signers=int(ident.n_classes.iloc[0]),
            n_runs=len(sign) + len(ident), n_seeds=int(d.seed.nunique()),
            sign_folds=int(sign.split_name.nunique()),
            signer_folds=int(ident.split_name.nunique()),
            strongest_acc=float(top.worst_case_signer_acc),
            strongest_model=str(top.worst_case_attacker),
            n_attackers=int(top.attackers_tried),
            attackers=_attackers(results, r.subset),
            n_clips=int(ident[["n_train", "n_val", "n_test"]].iloc[0].sum()),
            order=start + seen[(r.model, r.subset)], quick=quick, finished=finished,
            title=title, points_phrase=phrase))
    return sorted(rounds, key=lambda r: r.order)


def load_rounds(results_dir: Path, settings: dict) -> list[Round]:
    """Every finished round, oldest first: the saved grids, then app rounds."""
    results_dir = Path(results_dir)
    rounds: list[Round] = []
    try:
        res = load_all_results(results_dir)
    except FileNotFoundError:
        res = pd.DataFrame()
    if len(res):
        by_tag = _datasets_by_tag(results_dir)
        names = res.tag.map(by_tag).fillna("lsa64")
        for dataset, d in res.groupby(names, sort=False):
            rounds += _rounds_from(d, str(dataset), settings, start=len(rounds))

    runs = [read_json(p, {}) | {"_dir": p.parent}
            for p in (results_dir / ROUNDS_DIR).glob("*/status.json")]
    for run in sorted((r for r in runs if r.get("state") == "done"),
                      key=lambda r: r["finished"]):
        try:
            d = load_all_results(run["_dir"])
        except FileNotFoundError:
            continue
        new = _rounds_from(d, run["dataset"], settings, prefix=f"{run['run_id']}/",
                           quick=run["preset"] == "quick", finished=run["finished"],
                           start=1000 + len(rounds))
        rounds += [_with_known_attackers(r, rounds) for r in new]
    return rounds


def _with_known_attackers(r: Round, earlier: list[Round]) -> Round:
    """An app round trains one attacker; earlier grids may have tried stronger
    ones on the same keypoints, and those still count."""
    from dataclasses import replace

    known = [e for e in earlier if (e.dataset, e.subset) == (r.dataset, r.subset)]
    best = max(known, key=lambda e: e.strongest_acc, default=None)
    if best is None or best.strongest_acc <= r.strongest_acc:
        return r
    return replace(r, strongest_acc=best.strongest_acc,
                   strongest_model=best.strongest_model, attackers=best.attackers,
                   n_attackers=max(best.n_attackers, r.n_attackers))


def previous_round(r: Round, rounds: list[Round]) -> Round | None:
    """The round run just before this one, on the same dataset and model."""
    before = [x for x in rounds if x.order < r.order
              and (x.dataset, x.model) == (r.dataset, r.model)]
    return before[-1] if before else None


# ------------------------------------------------------------------- reading
@dataclass(frozen=True)
class Verdict:
    colour: str                 # green | yellow | red
    headline: str
    reason: str
    rule: str = field(default="")


def pct(x: float) -> str:
    return "–" if x is None or math.isnan(x) else f"{100 * x:.0f}%"


def privacy_score(r: Round, settings: dict) -> float:
    """The signer score the light judges, on the 0 = guessing scale."""
    if settings["traffic_light"]["use_strongest_attacker"]:
        return max(r.signer_norm, r.strongest_norm)
    return r.signer_norm


def verdict(r: Round, settings: dict) -> Verdict:
    t = settings["traffic_light"]
    who = privacy_score(r, settings)
    cut = lambda v, c: pct(c + v * (1 - c))                      # noqa: E731
    rule = (
        f"Green: the sign is right at least {cut(t['sign_high'], r.sign_chance)} of the "
        f"time and the signer at most {cut(t['signer_near_chance'], r.signer_chance)}. "
        f"Red: the signer is right at least {cut(t['signer_easy'], r.signer_chance)} of "
        f"the time. Yellow: anything in between. With {r.n_signers} signers, guessing "
        f"gets {pct(r.signer_chance)}. Cut-offs are set in configs/studio/settings.yaml."
    )
    best = max(r.signer_acc, r.strongest_acc) if t["use_strongest_attacker"] else r.signer_acc
    if who >= t["signer_easy"]:
        return Verdict("red", "Easy to tell who is signing",
                       f"A model picked out the right person {pct(best)} of the time.", rule)
    readable, private = r.sign_norm >= t["sign_high"], who <= t["signer_near_chance"]
    if readable and private:
        return Verdict("green", "Readable and close to private",
                       "Signs are easy to read and naming the person is close to guessing.",
                       rule)
    if private:
        why = "The person is hard to identify, but too many signs are misread."
    elif readable:
        why = "Signs are easy to read, but the person is identified more often than guessing."
    else:
        why = "Some signs are misread, and the person is identified more often than guessing."
    return Verdict("yellow", "In between", why, rule)


def sentence(r: Round) -> str:
    """The round in one plain sentence, built from its numbers."""
    reads = "still guessed" if r.sign_norm >= .85 else "guessed"
    low = r.signer_norm <= .15
    join = ", but only" if low and r.sign_norm >= .6 else ", and"
    return (
        f"With {r.n_points} {r.points_phrase}, the computer {reads} the sign right "
        f"{pct(r.sign_acc)} of the time{join} picked out the signer "
        f"{pct(r.signer_acc)} of the time (random guessing = {pct(r.signer_chance)})."
    )


def strongest_note(r: Round) -> str:
    """A second sentence, only when another model did clearly better."""
    if r.strongest_acc - r.signer_acc < .05:
        return ""
    return (f"Another model tried on the same points picked out the signer "
            f"{pct(r.strongest_acc)} of the time, so that is the safer number to quote.")


def why_it_matters(r: Round, rounds: list[Round], settings: dict) -> str:
    """One line for the paper. The first rule that fits wins."""
    v = verdict(r, settings)
    peers = [x for x in rounds if not x.quick and x.dataset == r.dataset
             and x.model == r.model]
    hands = r.regions.get("left_hand", 0) + r.regions.get("right_hand", 0)
    face, body = r.regions.get("face", 0), r.regions.get("pose", 0)
    if r.quick:
        return ("This is a quick check with one split and one seed. Use it to explore; "
                "run the full round before drawing a conclusion.")
    if v.colour == "green":
        greens = [x for x in peers if verdict(x, settings).colour == "green"]
        if r.n_points == min((x.n_points for x in greens), default=r.n_points):
            return ("This is the smallest set so far that keeps signs readable while the "
                    "signer stays close to guessing, so it is your strongest candidate "
                    "for the paper's main claim.")
        return ("This supports the paper's main claim: signs can be read from few points "
                "without making the person easy to identify.")
    if r.sign_norm < settings["traffic_light"]["sign_high"] - .05 and r.n_points <= 10:
        return ("This marks the lower limit: with this few points, signs start to get "
                "lost, so the paper can say where cutting points stops being free.")
    best_sign = max((x.sign_acc for x in peers), default=r.sign_acc)
    if v.colour == "red" and face and body < 5:
        return ("The person is easy to identify here without any body points, so the paper "
                "can show that the face gives people away on its own.")
    if v.colour == "red" and best_sign - r.sign_acc >= .05:
        return ("More points made both numbers worse: signs are read less well and the "
                "person is easier to identify. That is a strong case for using fewer.")
    if r.strongest_acc - r.signer_acc >= .15:
        return ("One model missed identity that another one found, so the paper should "
                "argue that privacy has to be tested against several models.")
    if v.colour == "red":
        return ("Adding body or face points makes the signer easy to identify, which shows "
                "the privacy cost of keeping more than the hands.")
    if hands and not face:
        return ("This sits on the edge of the sweet spot, which helps the paper show where "
                "identity starts to leak in.")
    return "This fills in the middle of the curve, between the private and the exposed sets."


def compare(r: Round, prev: Round | None) -> dict | None:
    """Change in both numbers since the round before, in percentage points."""
    if prev is None:
        return None
    return {"title": prev.title, "n_points": prev.n_points,
            "sign": 100 * (r.sign_acc - prev.sign_acc),
            "signer": 100 * (r.signer_acc - prev.signer_acc)}
