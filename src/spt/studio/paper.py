"""The living paper: locked rounds, draft paragraphs, versions, export.

Two promises are kept here. Only locked rounds reach the paper, and a paragraph
the user has edited or approved is never overwritten: a newer automatic version
is offered beside it instead.
"""

from __future__ import annotations

import copy
import difflib
import html
import io
import re
import unicodedata
import uuid
import zipfile
from pathlib import Path

from . import writer
from .rounds import Round, verdict
from .sources import Library, Source, _surname, find_papers, search_plan
from .store import STATE_DIR, now, read_json, write_json
from .writer import CITE, LIVE_SLOTS, NEEDS, SLOTS, round_slot, slot_section

SECTIONS = {"abstract": "Abstract", "introduction": "Introduction",
            "related_work": "Related Work", "methods": "Methods", "results": "Results",
            "discussion": "Discussion", "limitations": "Limitations"}
#: Numbered headings inside a section, by the paragraph they stand above.
SUBHEADS = {"related_work.recognition": "Choosing Keypoints for Sign Recognition",
            "related_work.privacy": "Hiding Who Is Signing", "methods.data": "Dataset",
            "methods.pipeline": "Keypoints and Models", "methods.tests": "How We Test",
            "methods.subsets": "Keypoint Subsets"}
FRONT = {"authors": "", "affiliation": "", "keywords": "Sign Language Recognition, Keypoints, "
         "Pose Estimation, Signer Identification, Privacy"}
AI_DRAFT, EDITED, APPROVED = "ai_draft", "edited", "approved"
TITLE = "How Many Keypoints Recognise a Sign, but Not the Signer?"


class Paper:
    def __init__(self, state_dir: Path = STATE_DIR):
        self.state_dir = Path(state_dir)
        self.dir = self.state_dir / "paper"
        d = read_json(self.dir / "draft.json", None) or {
            "version": 0, "title": TITLE, "locked": [], "paragraphs": [],
            "findings": [], "note": "", "changes": [], "updated": ""}
        self.d = d

    # ------------------------------------------------------------- reading
    @property
    def locked(self) -> list[str]:
        return self.d["locked"]

    @property
    def front(self) -> dict:
        """Authors, affiliation and keywords. Never sent to the AI."""
        return FRONT | self.d.get("front", {})

    def is_locked(self, round_id: str) -> bool:
        return round_id in self.locked

    def section(self, name: str) -> list[dict]:
        """Paragraphs of a section, in reading order."""
        order = {s: i for i, s in enumerate(SLOTS)}
        lock = {round_slot(r): i for i, r in enumerate(self.locked)}

        def rank(p):
            s = p["slot"]
            if s in lock:
                return (0, lock[s])              # each round, then the overview
            return (1, order.get(s, 99))
        return sorted((p for p in self.d["paragraphs"] if p["section"] == name), key=rank)

    def paragraph(self, slot: str) -> dict | None:
        return next((p for p in self.d["paragraphs"] if p["slot"] == slot), None)

    def open_finding(self) -> dict | None:
        return next((f for f in self.d["findings"] if f["status"] == "new"), None)

    # ------------------------------------------------------------ versions
    def _commit(self, before: dict, note: str, follow_up: bool = False) -> None:
        """Save a new version, remembering what changed since the last one.

        A `follow_up` finishes the change before it, so both stay highlighted.
        """
        old = {p["slot"]: p["text"] for p in before["paragraphs"]}
        if follow_up:
            for c in before["changes"]:
                old.pop(c["slot"], None)
                if c["kind"] != "added":
                    old[c["slot"]] = c["old"]
            note = f"{before['note']} {note}"
        new = {p["slot"]: p["text"] for p in self.d["paragraphs"]}
        self.d["changes"] = [
            {"slot": s, "section": slot_section(s) if not s.startswith("own.")
             else self._section_of(s, before),
             "kind": "added" if s not in old else "removed" if s not in new else "changed",
             "old": old.get(s, "")}
            for s in dict.fromkeys([*new, *old]) if old.get(s) != new.get(s)]
        self.d["version"] = self._next_version(before)
        self.d["note"], self.d["updated"] = note, now()
        write_json(self.dir / "versions" / f"{self.d['version']:05d}.json", self.d)
        self._save()

    def _next_version(self, before: dict) -> int:
        return max([before["version"], *self._version_numbers()]) + 1

    def _section_of(self, slot: str, before: dict) -> str:
        return next(p["section"] for p in [*self.d["paragraphs"], *before["paragraphs"]]
                    if p["slot"] == slot)

    def _save(self) -> None:
        write_json(self.dir / "draft.json", self.d)

    def _version_numbers(self) -> list[int]:
        return sorted(int(p.stem) for p in (self.dir / "versions").glob("*.json"))

    def versions(self) -> list[dict]:
        """Newest first: number, time, note and how many paragraphs changed."""
        out = []
        for n in reversed(self._version_numbers()):
            v = read_json(self.dir / "versions" / f"{n:05d}.json", {})
            out.append({"version": n, "updated": v["updated"], "note": v["note"],
                        "changes": len(v["changes"]), "locked": len(v["locked"])})
        return out

    def roll_back(self, n: int) -> None:
        """Bring back version n, as a new version. Nothing is erased.

        The locked rounds go back with the text, so the paper never describes a
        round that is not locked.
        """
        v = read_json(self.dir / "versions" / f"{n:05d}.json", None)
        if v is None:
            raise ValueError(f"there is no version {n}")
        before = self.d
        self.d = copy.deepcopy(v) | {"front": before.get("front", {})}
        for f in self.d["findings"]:         # do not pop old cards up again
            if f["status"] == "new":
                f["status"] = "dismissed"
        self._commit(before, f"Went back to version {n}.")

    # ----------------------------------------------------- locking a round
    def _slots_to_write(self, new: str | None) -> list[str]:
        missing = [s for s in SLOTS if self.paragraph(s) is None]
        rounds = [round_slot(r) for r in self.locked
                  if r == new or self.paragraph(round_slot(r)) is None]
        wanted = set(missing) | set(LIVE_SLOTS)
        return rounds + [s for s in SLOTS if s in wanted]

    def estimate(self, r: Round, rounds: list[Round], library: Library,
                 settings: dict) -> float:
        """Rough US dollars to write the update for locking r. Sends nothing."""
        trial = copy.copy(self)
        trial.d = self.d | {"locked": [*self.locked, r.id]}
        by_id = {x.id: x for x in rounds}
        prompt = writer.build_prompt(
            trial._slots_to_write(r.id), [by_id[i] for i in trial.locked if i in by_id], r,
            library.sources, {p["slot"]: p["text"] for p in self.d["paragraphs"]
                              if p["status"] != AI_DRAFT}, settings)
        return writer.estimate(len(prompt) + len(writer.SYSTEM), settings,
                               writer.Ledger(self.state_dir))

    def lock(self, r: Round, rounds: list[Round], library: Library, settings: dict,
             client=None) -> writer.Draft:
        """Add a round to the paper and rewrite the sections it affects."""
        if r.quick and not settings["rounds"]["allow_locking_quick_checks"]:
            raise ValueError("A quick check cannot go into the paper. Run the full round.")
        if self.is_locked(r.id):
            raise ValueError("That round is already in the paper.")
        before = copy.deepcopy(self.d)
        self.locked.append(r.id)
        return self._rewrite(before, r, rounds, library, settings, client)

    def unlock(self, r_id: str, rounds: list[Round], library: Library, settings: dict,
               client=None) -> writer.Draft:
        """Take a round out, along with every paragraph that is only about it."""
        before = copy.deepcopy(self.d)
        self.locked.remove(r_id)
        self.d["paragraphs"] = [p for p in self.d["paragraphs"] if p.get("round") != r_id]
        self.d["findings"] = [f for f in self.d["findings"] if f["round"] != r_id]
        return self._rewrite(before, None, rounds, library, settings, client)

    def _rewrite(self, before: dict, new: Round | None, rounds: list[Round],
                 library: Library, settings: dict, client) -> writer.Draft:
        by_id = {r.id: r for r in rounds}
        locked = [by_id[i] for i in self.locked if i in by_id]
        colour = verdict(new, settings).colour if new else ""
        topics = search_plan(new, colour)[0] if new else []
        if not locked:
            # Nothing to report: automatic text goes, the user's own text stays.
            self.d["paragraphs"] = [p for p in self.d["paragraphs"]
                                    if p["status"] != AI_DRAFT]
            out = writer.Draft({}, None, "No rounds are locked in, so the automatic text "
                               "was removed.", "template")
        else:
            slots = self._slots_to_write(new.id if new else None)
            kept = {p["slot"]: p["text"] for p in self.d["paragraphs"]
                    if p["status"] != AI_DRAFT}
            out = writer.write(slots, locked, new, library.sources, kept, settings, topics,
                               self.state_dir, client)
            for slot, text in out.paragraphs.items():
                self._put(slot, text, out)
        if new and out.finding:
            self.d["findings"].append(
                {"id": uuid.uuid4().hex[:8], "round": new.id, "status": "new",
                 "origin": out.origin, "time": now(), **out.finding})
        if new and out.finding:
            self.d["findings"][-1]["version"] = self._next_version(before)
        self._commit(before, out.what_changed)
        return out

    def _put(self, slot: str, text: str, out: writer.Draft) -> None:
        p = self.paragraph(slot)
        warn = out.warnings.get(slot, [])
        if p is None:
            rid = next((r for r in self.locked if round_slot(r) == slot), None)
            self.d["paragraphs"].append(
                {"slot": slot, "section": slot_section(slot), "text": text, "round": rid,
                 "origin": out.origin, "status": AI_DRAFT, "check_numbers": warn,
                 "offer": None})
        elif p["status"] == AI_DRAFT:
            p.update(text=text, origin=out.origin, check_numbers=warn)
        elif text != p["text"]:
            p["offer"] = {"text": text, "origin": out.origin, "check_numbers": warn}

    # --------------------------------------------------- the user's changes
    def edit(self, slot: str, text: str) -> None:
        p, before = self.paragraph(slot), copy.deepcopy(self.d)
        if text.strip() == p["text"]:
            return
        p.update(text=text.strip(), status=EDITED, check_numbers=[])
        self._commit(before, f"You edited {SECTIONS[p['section']]}.")

    def approve(self, slot: str) -> None:
        self.paragraph(slot).update(status=APPROVED, check_numbers=[])
        self._save()

    def take_offer(self, slot: str, accept: bool) -> None:
        p, before = self.paragraph(slot), copy.deepcopy(self.d)
        offer, p["offer"] = p["offer"], None
        if accept:
            p.update(text=offer["text"], origin=offer["origin"], status=AI_DRAFT,
                     check_numbers=offer["check_numbers"])
            self._commit(before, f"Took the newer draft in {SECTIONS[p['section']]}.")
        else:
            self._save()

    def add_own(self, section: str, text: str) -> None:
        before = copy.deepcopy(self.d)
        self.d["paragraphs"].append(
            {"slot": f"own.{uuid.uuid4().hex[:8]}", "section": section,
             "text": text.strip(), "round": None, "origin": "you", "status": EDITED,
             "check_numbers": [], "offer": None})
        self._commit(before, f"You added a paragraph to {SECTIONS[section]}.")

    def delete(self, slot: str) -> None:
        p, before = self.paragraph(slot), copy.deepcopy(self.d)
        self.d["paragraphs"].remove(p)
        self._commit(before, f"You removed a paragraph from {SECTIONS[p['section']]}.")

    def set_title(self, title: str) -> None:
        self.d["title"] = title.strip() or TITLE
        self._save()

    def set_front(self, **fields: str) -> None:
        self.d["front"] = self.front | {k: v.strip() for k, v in fields.items() if k in FRONT}
        self._save()

    # ------------------------------------------------------------ findings
    def answer_finding(self, finding_id: str, add: bool) -> None:
        f = next(x for x in self.d["findings"] if x["id"] == finding_id)
        f["status"] = "added" if add else "dismissed"
        if not add:
            self._save()
            return
        before = copy.deepcopy(self.d)
        link = (f" This connects to earlier work [@{f['source_key']}] because "
                f"{_lower_first(f['because'])}" if f["source_key"] and f["because"] else "")
        text = f["headline"].rstrip(".") + "." + link
        self.d["paragraphs"].append(
            {"slot": f"discussion.finding.{f['id']}", "section": "discussion",
             "text": text if text.endswith(".") else text + ".", "round": f["round"],
             "origin": f["origin"], "status": AI_DRAFT, "check_numbers": [], "offer": None})
        self._commit(before, "Added a finding to the Discussion.",
                     follow_up=before["version"] == f.get("version"))


def _lower_first(s: str) -> str:
    """"It shows" -> "it shows", but leave names and acronyms alone."""
    return s[0].lower() + s[1:] if re.match(
        r"(It|They|The|This|That|Their|Both|We|Our)\b", s) else s


def search_after_lock(r: Round, library: Library, settings: dict, api_key: str = "") -> dict:
    return find_papers(r, verdict(r, settings).colour, settings, library, api_key)


# ------------------------------------------------------------------ rendering
def diff_html(old: str, new: str) -> str:
    """Word-level diff as safe HTML: <ins> for new words, <del> for old ones."""
    a, b = re.findall(r"\S+\s*", old), re.findall(r"\S+\s*", new)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
        gone, came = html.escape("".join(a[i1:i2])), html.escape("".join(b[j1:j2]))
        if op == "equal":
            out.append(came)
        else:
            out += [f"<del>{gone}</del>" if gone else "", f"<ins>{came}</ins>" if came else ""]
    return "".join(out)


def short_cite(s: Source) -> str:
    last = [_surname(a) for a in s.authors] or ["Unknown"]
    who = last[0] if len(last) == 1 else (
        f"{last[0]} & {last[1]}" if len(last) == 2 else f"{last[0]} et al.")
    return f"{who}, {s.year}"


def render_citations(text: str, library: Library, link) -> str:
    """Replace [@key] using link(source). A source since removed shows as missing."""
    def one(m):
        keys = [k.strip().lstrip("@") for k in m[1].split(";")]
        found = [library.get(k) for k in keys]
        good = "; ".join(link(s) for s in found if s)
        return (f"({good})" if good else "") + ("" if all(found) else " " + NEEDS)
    return CITE.sub(one, text)


# --------------------------------------------------------------------- export
def _cited(paper: Paper, library: Library) -> list[Source]:
    keys = dict.fromkeys(k for name in SECTIONS for p in paper.section(name)
                         for k in writer.cited_keys(p["text"]))
    return [s for k in keys if (s := library.get(k))]


def to_markdown(paper: Paper, library: Library) -> str:
    out = [f"# {paper.d['title']}\n"]
    for name, title in SECTIONS.items():
        ps = paper.section(name)
        if not ps:
            continue
        out.append(f"\n## {title}\n")
        for p in ps:
            mark = "<!-- AI draft: rewrite in your own words -->\n" \
                if p["status"] == AI_DRAFT else ""
            out.append(f"\n{mark}" + render_citations(
                p["text"], library, lambda s: f"[{short_cite(s)}]({s.url})") + "\n")
    refs = sorted(_cited(paper, library), key=lambda s: short_cite(s).lower())
    if refs:
        out.append("\n## References\n\n")
        out += [f"- {', '.join(s.authors)} ({s.year}). {s.title}. *{s.venue}*. <{s.url}>\n"
                for s in refs]
    return "".join(out)


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "±": r"$\pm$", "×": r"$\times$", "≈": r"$\approx$",
        "≤": r"$\leq$", "≥": r"$\geq$", "–": "--", "—": "---", "“": "``", "”": "''",
        "‘": "`", "’": "'", "−": "$-$", "…": r"\ldots{}", "\u00a0": "~", "→": r"$\to$"}
_MARKS = {"\u0301": "'", "\u0300": "`", "\u0308": '"', "\u0302": "^", "\u0303": "~",
          "\u0327": "c", "\u030c": "v", "\u0304": "=", "\u0306": "u", "\u030a": "r",
          "\u030b": "H", "\u0328": "k", "\u0307": "."}
_LETTERS = {"ß": r"{\ss}", "ø": r"{\o}", "Ø": r"{\O}", "æ": r"{\ae}", "Æ": r"{\AE}",
            "ł": r"{\l}", "Ł": r"{\L}", "ı": r"{\i}"}


def tex(text: str) -> str:
    """Escape plain text for LaTeX, including accented names for BibTeX."""
    out = []
    for ch in text:
        if ch in _TEX or ch in _LETTERS:
            out.append(_TEX.get(ch) or _LETTERS[ch])
            continue
        base, *marks = unicodedata.normalize("NFD", ch)
        if marks and base.isascii() and all(m in _MARKS for m in marks):
            for m in marks:
                base = f"\\{_MARKS[m]}{{{base}}}"
            out.append(f"{{{base}}}")
        else:
            out.append(ch)
    return "".join(out)


def _tex_table(t: dict) -> str:
    row = lambda cells: " & ".join(tex(c) for c in cells) + r" \\"          # noqa: E731
    return "\n".join([
        "\n\\begin{table}[t]", f"\\caption{{{tex(t['caption'])}}}", "\\centering\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabularx}{\\columnwidth}{@{}Xrrrr@{}}", "\\toprule", row(t["head"]),
        "\\midrule", *[row(r) for r in t["rows"]], "\\midrule", row(t["foot"]),
        "\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])


def _tex_figure(f: dict) -> str:
    return ("\n\\begin{figure}[t]\n\\centering\n"
            f"\\includegraphics[width=\\columnwidth]{{figures/{f['name']}.png}}\n"
            f"\\caption{{{tex(f['caption'])}}}\n\\end{{figure}}\n")


def to_latex(paper: Paper, library: Library, rounds: list[Round] = (), figs=()) -> str:
    """Two columns, like the page in the app. `rounds` are the locked-in ones."""
    from .paper_page import results_table

    def body(text: str) -> str:
        out, at = [], 0
        for m in CITE.finditer(text):
            keys = [k.strip().lstrip("@") for k in m[1].split(";")]
            good = [k for k in keys if library.get(k)]
            out.append(tex(text[at:m.start()]))
            out.append(f"\\citep{{{','.join(good)}}}" if good else "")
            out.append("" if len(good) == len(keys) else " " + NEEDS)
            at = m.end()
        out.append(tex(text[at:]))
        return "".join(out).replace(NEEDS, r"\needssource{}")

    def block(p: dict) -> str:
        sub = f"\\subsection{{{SUBHEADS[p['slot']]}}}\n" if p["slot"] in SUBHEADS else ""
        mark = "% AI draft: rewrite in your own words\n" if p["status"] == AI_DRAFT else ""
        return sub + mark + body(p["text"])

    front = paper.front
    abstract = "\n\n".join(block(p) for p in paper.section("abstract"))
    out = [
        "% Exported from the research studio. For Overleaf with pdfLaTeX.\n"
        "\\documentclass[10pt,twocolumn,a4paper]{article}\n\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n\\usepackage{mathptmx}\n"
        "\\usepackage[margin=2cm,columnsep=0.8cm]{geometry}\n"
        "\\usepackage{xcolor,graphicx,booktabs,tabularx}\n\\usepackage[round]{natbib}\n"
        "\\usepackage{hyperref}\n\n"
        "% Marks a claim that still needs a paper from your Sources tab.\n"
        "\\newcommand{\\needssource}{\\textcolor{red}{[needs source]}}\n\n"
        "\\begin{document}\n\\twocolumn[{%\n\\begin{center}\n"
        f"{{\\Large\\bfseries {tex(paper.d['title'])}\\par}}\n\\vspace{{1.2em}}\n"
        f"{{\\large {tex(front['authors'])}\\par}}\n{{\\itshape {tex(front['affiliation'])}"
        "\\par}\n\\end{center}\n\\vspace{1em}\n"
        "\\noindent\\begin{tabular}{@{}p{0.11\\textwidth}p{0.85\\textwidth}@{}}\n"
        f"Keywords: & {tex(front['keywords'])} \\\\[6pt]\nAbstract: & {abstract} \\\\\n"
        "\\end{tabular}\n\\vspace{2em}}]\n"]
    for name, title in SECTIONS.items():
        ps = paper.section(name)
        if name == "abstract" or not ps:
            continue
        out.append(f"\n\\section{{{title}}}\n" + "\n\n".join(block(p) for p in ps) + "\n")
        if name == "results" and rounds:
            out.append(_tex_table(results_table(list(rounds))))
        out += [_tex_figure(f) for f in figs if f["section"] == name]
    if _cited(paper, library):
        out.append("\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n")
    out.append("\n\\end{document}\n")
    return "".join(out)


def to_bibtex(library: Library) -> str:
    """Every paper in the Sources tab, keyed as the draft cites it."""
    out = []
    for s in library.sources:
        conf = s.acl or re.search(r"proceedings|conference|workshop", s.venue, re.I)
        kind = "inproceedings" if conf else "article" if s.peer_reviewed else "misc"
        place = {"inproceedings": "booktitle", "article": "journal"}.get(kind, "howpublished")
        fields = {
            "title": f"{{{tex(s.title)}}}",
            "author": " and ".join(f"{_bib_name(a)}" for a in s.authors),
            "year": str(s.year), place: tex(s.venue), "doi": s.doi, "url": s.url}
        if s.arxiv and not s.peer_reviewed:
            fields |= {"eprint": s.arxiv, "archivePrefix": "arXiv",
                       "primaryClass": s.arxiv_category}
        out.append(f"@{kind}{{{s.key},\n" + "".join(
            f"  {k} = {{{v}}},\n" for k, v in fields.items() if v) + "}\n")
    return "\n".join(out)


def _bib_name(name: str) -> str:
    """"Daniele L. V. dos Santos" -> "dos Santos, Daniele L. V."."""
    last = _surname(name)
    first = name[: len(name) - len(last)].strip()
    return tex(f"{last}, {first}" if first and "," not in name else name)


def export_zip(paper: Paper, library: Library, rounds: list[Round] = ()) -> bytes:
    """main.tex, references.bib and the figures, for Overleaf's "Upload project"."""
    from .paper_page import figures

    figs = figures(list(rounds))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", to_latex(paper, library, rounds, figs))
        z.writestr("references.bib", to_bibtex(library))
        for f in figs:
            z.writestr(f"figures/{f['name']}.png", f["png"])
    return buf.getvalue()
