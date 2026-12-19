"""The round guide: how many rounds each keypoint set needs, and what is next.

One full round already trains on every split with every seed, so the target is
small. The advice never looks at a score: deciding to run again because a number
was disappointing is how a study fools itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..subsets import load_subsets
from .rounds import Round, describe_points


@dataclass(frozen=True)
class Kind:
    """One type of round (one keypoint set) and how far along it is."""
    subset: str
    title: str
    n_points: int
    about: str
    core: bool              # one of the suggested types, or an optional extra
    full: int               # full rounds finished
    quick: int              # quick checks finished
    need: int               # full rounds that are enough
    most: int               # full rounds after which more tell you nothing
    in_paper: bool
    round_id: str = ""      # the round to open: the locked one, else the newest full one

    @property
    def enough(self) -> bool:
        return self.full >= self.need

    @property
    def state(self) -> str:
        """A few words for under the name."""
        if self.in_paper:
            return "In your paper"
        if self.enough:
            return "Enough rounds"
        return f"{self.full} of {self.need} rounds"


@dataclass(frozen=True)
class Step:
    action: str             # run | lock | done
    text: str
    kind: Kind | None = None


def kinds(rounds: list[Round], locked: list[str], settings: dict,
          dataset: str = "lsa64") -> list[Kind]:
    """Every type of round: the suggested ones first, each from fewest points up."""
    plan, subsets = settings["plan"], load_subsets()
    core = [k for k in plan["suggested"] if k in subsets]
    out = []
    for name, s in subsets.items():
        mine = [r for r in rounds if (r.dataset, r.subset) == (dataset, name)]
        full = [r for r in mine if not r.quick]
        used = [r for r in full if r.id in locked]
        out.append(Kind(
            subset=name, title=describe_points(name, dict(s.region_counts), settings)[0],
            n_points=s.n_points, about=plan["about"].get(name, ""), core=name in core,
            full=len(full), quick=len(mine) - len(full), need=plan["full_rounds_enough"],
            most=plan["full_rounds_most"], in_paper=bool(used),
            round_id=(used or full)[-1].id if full else ""))
    return sorted(out, key=lambda k: (not k.core, k.n_points))


def next_step(all_kinds: list[Kind], settings: dict) -> Step:
    """The one thing to do now: finish the rounds first, then fill the paper."""
    core = [k for k in all_kinds if k.core]
    for k in core:
        if not k.enough:
            left = k.need - k.full
            return Step("run", f"Run {left} full round{'s' if left > 1 else ''} of {k.title}.", k)
    for k in core:
        if not k.in_paper:
            return Step("lock", f"Open {k.title}, read its report card, then press “Lock in "
                                "this round”.", k)
    return Step("done", "Every suggested type is finished and in your paper. The optional "
                        "types below are only needed if you want to write about them.")


def advice(k: Kind) -> str:
    """What to do about one type, whatever its score was."""
    if not k.enough:
        left = k.need - k.full
        return f"Still needs {left} full round{'s' if left > 1 else ''}."
    if k.full >= k.most:
        return "You have the most that is useful. More rounds won’t tell you anything new."
    return ("You have enough. Move on to the next type. Running it again uses the same random "
            "starts, so the score comes out nearly the same.")
