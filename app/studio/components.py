"""The three animated pieces: flow chart, report card and trade-off curve.

Each is a few hundred lines of plain JavaScript in assets/, with no library.
Data goes in as JSON and the scripts put it on the page as text, never as HTML.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import streamlit as st

from spt import layout
from spt.studio.glossary import tip
from spt.studio.live import DONE
from spt.studio.rounds import (
    Round, compare, pct, previous_round, sentence, strongest_note, verdict, why_it_matters,
)
from spt.studio.store import CONFIG_DIR
from spt.subsets import load_subsets

ASSETS = Path(__file__).with_name("assets")

#: What each box says when clicked: (title, what it does, why it matters).
STEP_TEXT = {
    "videos": ("Videos", "These are short clips of people signing one word each.",
               "Having the same words signed by different people is what lets the paper "
               "separate the sign from the signer."),
    "pose": ("Find the keypoints", "A program called MediaPipe finds {all} points on the "
             "body, hands and face in every frame, and the video itself is not used again.",
             "The paper asks what those points alone still give away."),
    "subset": ("Keep only these points", "Every point is thrown away except the {n} lit up "
               "here.", "This is the one thing that changes between rounds, so any change in "
               "the scores comes from it."),
    "sign_model": ("Guess the sign", "One model learns to name the sign from the kept "
                   "points, then is tested on people it has never seen.",
                   "A high score means the points are still useful."),
    "signer_model": ("Guess the signer", "A second model learns to name the person from the "
                     "same points, then is tested on signs it has never seen.",
                     "A high score means the points give the person away."),
    "scores": ("Scores", "Both models’ scores are compared with random guessing.",
               "A score only means something for the paper next to what luck would get."),
    "curve": ("Trade-off curve", "This round becomes one point on the curve.",
              "The shape of that curve is the paper’s main result."),
}

# Lines of the drawn figure, as pairs of keypoint numbers.
_P, _L, _R = layout.POSE_START, layout.LHAND_START, layout.RHAND_START
_FINGERS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11),
            (11, 12), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)]
_BODY = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
BONES = ([[_P + a, _P + b] for a, b in _BODY]
         + [[s + a, s + b] for s in (_L, _R) for a, b in _FINGERS])


def _register(name: str):
    read = lambda f: (ASSETS / f).read_text(encoding="utf-8")        # noqa: E731
    return st.components.v2.component(
        f"studio_{name}", html="", js=read("common.js") + read(f"{name}.js"),
        css=read("common.css") + read(f"{name}.css"))


_flow, _card, _curve = (_register(n) for n in ("flow", "card", "curve"))


@lru_cache(maxsize=1)
def _body() -> dict:
    body = json.loads((CONFIG_DIR / "body_layout.json").read_text())
    pts = body["points"]
    (ax, ay), (bx, by) = pts[_P + 11], pts[_P + 12]
    # One extra point some sets add: the middle of the chest, between the shoulders.
    return {"points": [*pts, [(ax + bx) / 2, (ay + by) / 2]]}


def kept_points(subset: str) -> list[int]:
    s = load_subsets().get(subset)
    return [*s.indices, *([layout.N_TOTAL] if s.derived else [])] if s else []


def _text(subset: str) -> dict:
    n = len(kept_points(subset))
    return {k: {"title": t, "what": what.format(n=n, all=layout.N_TOTAL), "why": why}
            for k, (t, what, why) in STEP_TEXT.items()}


def mini_curve(rounds: list[Round], here: str = "") -> list[dict]:
    """The small curve inside the last box: full rounds, fewest points first."""
    pts = sorted((r for r in rounds if not r.quick or r.id == here), key=lambda r: r.n_points)
    return [{"sign": r.sign_acc, "who": r.signer_acc, "here": r.id == here} for r in pts]


def saved_steps(r: Round) -> dict:
    """A finished round's boxes, all ticked, with its real numbers."""
    note = {
        "videos": f"{r.n_clips:,} videos, {r.n_signers} people",
        "pose": f"{layout.N_TOTAL} points per frame", "subset": f"{r.title}: {r.n_points} points",
        "sign_model": f"Right {pct(r.sign_acc)} of the time",
        "signer_model": f"Right {pct(r.signer_acc)} of the time",
        "scores": "", "curve": "Point added"}
    return {k: {"state": DONE, "note": v} for k, v in note.items()}


def flow_chart(subset: str, steps: dict, run_key: str, curve: list[dict], *,
               scores: dict | None = None, live: bool = False, replay: int = 0,
               error: str = "", key: str = "flow") -> None:
    _flow(key=key, data={
        "runKey": run_key, "live": live, "replay": replay, "steps": steps, "error": error,
        "text": _text(subset), "body": _body(), "bones": BONES, "kept": kept_points(subset),
        "scores": scores, "curve": curve})


def card_data(r: Round, rounds: list[Round], settings: dict, locked: bool) -> dict:
    v, prev = verdict(r, settings), previous_round(r, rounds)
    c = compare(r, prev)
    facts = [
        ("Sign accuracy", f"{100 * r.sign_acc:.1f}%", "recognition_accuracy"),
        ("Signer ID accuracy", f"{100 * r.signer_acc:.1f}%", "signer_id"),
        ("Chance level (signer)", f"{100 * r.signer_chance:.0f}%", "chance_level"),
        ("Signers", f"{r.n_signers}", "signers"),
        ("Keypoints", f"{r.n_points}", "keypoint"),
        ("Repeats", f"{r.n_runs} runs", "seed")]
    badge = ({"kind": "in", "text": "In your paper"} if locked else
             {"kind": "", "text": "Quick check" if r.quick else "Not in paper yet"})
    return {
        "id": r.id, "sentence": sentence(r), "extra": strongest_note(r),
        "verdict": {"colour": v.colour, "headline": v.headline, "rule": v.rule},
        "sign": {"value": r.sign_acc, "chance": r.sign_chance},
        "who": {"value": r.signer_acc, "chance": r.signer_chance, "strongest": r.strongest_acc},
        "compare": {"title": c["title"], "n_points": c["n_points"], "sign": c["sign"],
                    "who": c["signer"]} if c else None,
        "why": why_it_matters(r, rounds, settings), "badge": badge,
        "facts": [{"label": a, "value": b, "tip": tip(t)} for a, b, t in facts],
        "tips": {"chance": tip("chance_level"), "strongest": tip("strongest_attacker")}}


def report_card(data: dict, key: str = "card") -> None:
    _card(key=key, data=data)


def curve_data(rounds: list[Round], settings: dict, locked: list[str]) -> dict:
    points = []
    for r in rounds:
        v = verdict(r, settings)
        points.append({
            "id": r.id, "dataset": r.dataset, "subset": r.subset, "title": r.title,
            "n": r.n_points, "sign": r.sign_acc, "who": r.signer_acc,
            "strong": max(r.strongest_acc, r.signer_acc), "signChance": r.sign_chance,
            "whoChance": r.signer_chance, "colour": v.colour, "headline": v.headline,
            "quick": r.quick, "locked": r.id in locked})
    return {"points": points, "datasets": list(dict.fromkeys(r.dataset for r in rounds)),
            "tips": {"normal": tip("normalised_score")}}


def tradeoff_curve(data: dict, key: str = "curve") -> None:
    _curve(key=key, data=data)
