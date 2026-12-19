"""The draft laid out as a conference paper: what goes where, as plain data.

`document` describes the paper once. The app draws it as two-column A4 pages
and `paper.to_latex` writes the same table and figures, so they cannot differ.
Only locked-in rounds are ever passed in.
"""

from __future__ import annotations

import base64

from . import pictures
from .paper import AI_DRAFT, SECTIONS, SUBHEADS, Paper, _cited, short_cite
from .rounds import Round
from .sources import Library, Source, _surname
from .writer import CITE, NEEDS, round_slot


def results_table(rounds: list[Round]) -> dict:
    """Table 1: one row per locked-in keypoint set, and what guessing would get."""
    rounds = sorted(rounds, key=lambda r: r.n_points)
    score = lambda a, sd: f"{100 * a:.1f}" + (f" ± {100 * sd:.1f}" if sd == sd else "")  # noqa: E731
    tried = {r.n_attackers for r in rounds}
    models = f"the {tried.pop()} models" if len(tried) == 1 else "the models"
    r0 = rounds[0]
    return {
        "caption": "Accuracy (%) for each keypoint set, as mean ± standard deviation across "
                   "held-out splits. Sign: naming the sign, for signers not seen in training. "
                   "Signer: naming the signer, with the main model and with the strongest of "
                   f"{models} tried. High is good for Sign and low is good for Signer.",
        "head": ["Keypoints kept", "N", "Sign", "Signer, main", "Signer, strongest"],
        "rows": [[r.title.removesuffix(f" ({r.n_points})"), str(r.n_points),
                  score(r.sign_acc, r.sign_sd), score(r.signer_acc, r.signer_sd),
                  f"{100 * max(r.strongest_acc, r.signer_acc):.1f}"] for r in rounds],
        "foot": ["Chance", "", f"{100 * r0.sign_chance:.1f}", f"{100 * r0.signer_chance:.1f}",
                 f"{100 * r0.signer_chance:.1f}"]}


def figures(rounds: list[Round]) -> list[dict]:
    """The paper's figures: {name, section, png, ratio, caption}."""
    if not rounds:
        return []
    png, ratio = pictures.paper_points(rounds)
    many = len(rounds) > 1
    out = [{"name": "keypoints", "section": "methods", "png": png, "ratio": ratio,
            "caption": ("The keypoints kept in each set" if many else
                        "The keypoints kept in this study so far")
            + " (blue), drawn on a generic figure. The number of points is in brackets."}]
    if len({r.n_points for r in rounds}) > 1:
        out.append({
            "name": "curve", "section": "results", "png": pictures.paper_curve(rounds),
            "ratio": 2.5 / pictures.COLUMN,
            "caption": "Accuracy at naming the sign and the signer against the number of "
                       "keypoints kept. The dashed black line is chance for the signer."})
    return out


# ------------------------------------------------------------------ the page
def tokens(text: str, library: Library) -> list[dict]:
    """A paragraph as words, citations and [needs source] marks."""
    out, at = [], 0

    def words(part: str) -> None:
        for i, piece in enumerate(part.split(NEEDS)):
            if i:
                out.append({"needs": True})
            if piece:
                out.append({"t": piece})
    for m in CITE.finditer(text):
        words(text[at:m.start()])
        found = [library.get(k.strip().lstrip("@")) for k in m[1].split(";")]
        good = [s for s in found if s]
        if good:
            out.append({"cite": [{"key": s.key, "label": short_cite(s), "title": s.title}
                                 for s in good]})
        if len(good) < len(found):
            out += [{"t": " "}, {"needs": True}]
        at = m.end()
    words(text[at:])
    return out


def reference(s: Source) -> dict:
    """As in the example paper: Surname, I. (year). Title. Venue."""
    names = [_short_name(a) for a in s.authors] or ["Unknown"]
    who = names[0] if len(names) == 1 else (
        ", ".join(names[:-1]) + ("," if len(names) > 2 else "") + f" and {names[-1]}")
    return {"key": s.key, "who": f"{who} ({s.year}). {s.title.rstrip('.')}. ",
            "venue": f"{s.venue.rstrip('.')}."}


def _short_name(name: str) -> str:
    last = _surname(name)
    first = name[: len(name) - len(last)].replace("-", " -").split()
    if not first or "," in name:
        return name
    initials = " ".join(f"{w[:2] if w[0] == '-' else w[0]}." for w in first).replace(" -", "-")
    return f"{last}, {initials}"


def _run_in(p: dict, by_slot: dict[str, Round]) -> str:
    """Bold words that open a paragraph, such as the round it describes."""
    r = by_slot.get(p["slot"])
    if r:
        return f"{r.title.removesuffix(f' ({r.n_points})')} ({r.n_points} points)."
    return "All sets together." if p["slot"] == "results.overview" and len(by_slot) > 1 else ""


def document(paper: Paper, library: Library, rounds: list[Round]) -> dict:
    """Everything on the page, in reading order. `rounds` are the locked-in ones."""
    by_slot = {round_slot(r.id): r for r in rounds}
    changed = {c["slot"] for c in paper.d["changes"] if c["kind"] != "removed"}
    figs = figures(rounds)

    def para(p: dict) -> dict:
        return {"kind": "p", "lead": _run_in(p, by_slot), "tokens": tokens(p["text"], library),
                "ai": p["status"] == AI_DRAFT, "changed": p["slot"] in changed,
                "check": p["check_numbers"]}

    blocks, n, n_fig = [], 0, 0
    for name, title in SECTIONS.items():
        ps = paper.section(name)
        if name == "abstract" or not ps:
            continue
        n += 1
        blocks.append({"kind": "h1", "text": f"{n}", "title": title.upper()})
        sub = 0
        here = [f for f in figs if f["section"] == name]
        for i, p in enumerate(ps):
            if p["slot"] in SUBHEADS:
                sub += 1
                blocks.append({"kind": "h2", "text": f"{n}.{sub}", "title": SUBHEADS[p["slot"]]})
            blocks.append(para(p))
            if i == 0 and name == "results" and rounds:
                blocks.append({"kind": "table", "label": "Table 1", **results_table(rounds)})
            if i == (0 if name == "results" else len(ps) - 1):
                for f in here:
                    n_fig += 1
                    blocks.append({
                        "kind": "fig", "label": f"Figure {n_fig}", "caption": f["caption"],
                        "ratio": f["ratio"], "src": "data:image/png;base64,"
                        + base64.b64encode(f["png"]).decode()})
    refs = sorted(_cited(paper, library), key=lambda s: short_cite(s).lower())
    if refs:
        blocks.append({"kind": "h1", "text": "", "title": "REFERENCES"})
        blocks += [{"kind": "ref", **reference(s)} for s in refs]
    return {"title": paper.d["title"], **paper.front,
            "abstract": [para(p) for p in paper.section("abstract")], "blocks": blocks}
