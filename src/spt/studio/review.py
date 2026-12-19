"""A short, honest review of a suggested paper, by plain rules.

The rules read only a paper's title, abstract and publication record, and ask
one thing: how much would it help *this* study? "Strong" is kept rare. It needs
a close match to the study's question, a checked link, a peer-reviewed version
and an abstract on record. It is advice on what to read first, not a promise that
reviewers will agree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sources import _SIGN, Source, on_topic

STRONG, USEFUL, WEAK = "strong", "useful", "weak"
VERDICTS = {STRONG: "Strong fit for your paper",
            USEFUL: "Could help, but not a must",
            WEAK: "You can probably skip it"}
#: Points a close match needs. Who-is-signing papers reach it on their own.
ENOUGH = 4

_POINTS = r"(?:pose|skelet|key-?point|landmark)"
_HIDES = r"(?:privacy[ -]preserving|person[ -]independent|anonymous)"
#: "Body points hide the signer": the claim this study puts to the test.
_CLAIM = re.compile(rf"{_POINTS}[^.]{{0,120}}(?:{_HIDES}|remov\w+ the (?:original )?signer)|"
                    rf"{_HIDES}[^.]{{0,60}}{_POINTS}", re.I)
_METHOD = re.compile(r"evaluat|select|preprocess|normali[sz]|reconstruct|reduc|subset|"
                     r"ablation|importan|which ", re.I)
_SETUP = {"MediaPipe": r"mediapipe", "videos of single signs": r"\bisolated\b|word-level",
          "the LSA64 dataset": r"\blsa ?64\b"}


@dataclass(frozen=True)
class Review:
    level: str
    good: list[str]             # what it would bring to the paper
    watch: list[str]            # what to check before citing it
    where: list[str]            # sections it could be cited in

    @property
    def strong(self) -> bool:
        return self.level == STRONG

    @property
    def verdict(self) -> str:
        return VERDICTS[self.level]


def review(s: Source) -> Review:
    text = f"{s.title}. {s.abstract}"
    score, good, where = 0, [], []

    def found(points: int, why: str, *sections: str) -> None:
        nonlocal score
        score += points
        good.append(why)
        where.extend(x for x in sections if x not in where)

    core = True                 # its title is on one of the study's topics
    if on_topic("privacy", s.title):
        found(4, "It is about hiding or revealing who is signing, which is your main question.",
              "Introduction", "Related Work")
    elif on_topic("new_people", s.title):
        found(2, "It tests on signers the model has never seen, as you do.",
              "Related Work", "Methods")
    elif on_topic("keypoints", s.title) and _METHOD.search(s.title):
        found(3, "It studies how well body points work for reading signs, or how to prepare "
                 "them. You compare groups of those points.", "Related Work", "Methods")
    elif on_topic("keypoints", s.title):
        found(1, "It reads signs from body points, like your models.", "Related Work")
    elif on_topic("face", s.title):
        found(2, "It is about what the face adds to reading signs, which matters for your "
                 "face point groups.", "Related Work")
    else:
        core = False
    if _CLAIM.search(s.abstract):
        found(3, "It says body points help hide the signer. Your results test that idea, so "
                 "you can answer it.", "Discussion")
    if same := [name for name, rule in _SETUP.items() if re.search(rule, text, re.I)]:
        found(len(same), f"It shares your setup: {' and '.join(same)}.")

    watch = []
    if not s.checked:
        watch.append("Its link has not been opened and checked yet.")
    if not s.peer_reviewed:
        watch.append("Only a preprint is on record. Look for a peer-reviewed version before "
                     "you lean on it.")
    if not s.abstract:
        watch.append("No abstract is on record, so this review only read the title.")
    if not core:
        watch.append("Its main topic is something else.")

    if not _SIGN.search(text) or not good:
        level = WEAK
    elif core and score >= ENOUGH and not watch:
        level = STRONG
    else:
        level = USEFUL if core and score >= 2 else WEAK
    return Review(level, good or ["Nothing in its title or abstract matches your question "
                                  "closely."], watch, where if level != WEAK else [])


def best_first(suggested: list[Source]) -> list[tuple[Source, Review]]:
    """Suggestions with their reviews, strongest first, otherwise in order."""
    rank = list(VERDICTS)
    return sorted(((s, review(s)) for s in suggested), key=lambda x: rank.index(x[1].level))
