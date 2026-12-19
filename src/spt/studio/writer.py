"""Writes draft paragraphs: with Claude when allowed, from templates when not.

What can leave this computer is decided here and nowhere else. `facts()` builds
the whole payload from round numbers, settings and source metadata, and
`check_payload()` refuses anything that looks like a file, an image or a list of
coordinates. The API key is read from the environment by the SDK; it is never
stored, shown or logged.

What comes back is checked too: a citation to a paper that is not in Sources
becomes [needs source], and a number that is not in the facts is flagged.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import load_config
from .rounds import Round, pct, privacy_score, verdict
from .sources import TOPICS, Source, on_topic
from .store import STATE_DIR, now

CITE = re.compile(r"\[@([A-Za-z0-9_:\-]+(?:\s*;\s*@?[A-Za-z0-9_:\-]+)*)\]")
NEEDS = "[needs source]"
QUESTION = ("How does the number of keypoints kept change how well a sign can be "
            "recognised, and how easily the person signing can be identified?")

#: slot -> (section, what the paragraph is for)
SLOTS = {
    "abstract.main": ("abstract", "Four to six sentences: the problem, what was tested, "
                      "the main numbers so far, what they suggest."),
    "introduction.problem": ("introduction", "Why keypoints can reveal a signer, and why "
                             "that matters."),
    "introduction.question": ("introduction", "The research question and how this paper "
                              "answers it."),
    "related_work.recognition": ("related_work", "Earlier work on recognising signs from "
                                 "keypoints."),
    "related_work.privacy": ("related_work", "Earlier work on hiding who is signing."),
    "methods.data": ("methods", "The dataset: signs, signers, videos."),
    "methods.pipeline": ("methods", "Keypoint extraction, preparation and the two models."),
    "methods.tests": ("methods", "How test data was held out, and what chance level means."),
    "methods.subsets": ("methods", "The keypoint subsets tested in the included rounds."),
    "results.overview": ("results", "The pattern across all included rounds."),
    "discussion.main": ("discussion", "What the results mean for the research question, "
                        "compared with the sources."),
    "limitations.main": ("limitations", "What these results cannot show."),
}
#: Rewritten whenever a round is locked or unlocked, because each one says which or
#: how many rounds are included. The rest is written once.
LIVE_SLOTS = ("abstract.main", "introduction.question", "methods.subsets", "results.overview",
              "discussion.main", "limitations.main")


def round_slot(round_id: str) -> str:
    return f"results.round.{round_id}"


def slot_section(slot: str) -> str:
    return slot.split(".")[0]


# ---------------------------------------------------------------------- facts
def _p(x: float) -> float:
    return round(100 * x, 1)


def round_facts(r: Round, settings: dict) -> dict:
    v = verdict(r, settings)
    return {
        "id": r.id, "dataset": r.dataset, "subset_name": r.subset, "title": r.title,
        "keypoints": r.n_points, "kept": r.points_phrase, "model": r.model,
        "sign_accuracy_percent": _p(r.sign_acc),
        "sign_accuracy_sd_across_folds": _p(r.sign_sd),
        "sign_chance_percent": _p(r.sign_chance),
        "signer_id_accuracy_percent": _p(r.signer_acc),
        "signer_id_sd_across_folds": _p(r.signer_sd),
        "signer_chance_percent": _p(r.signer_chance),
        "signer_id_times_chance": round(r.signer_acc / r.signer_chance, 1),
        "strongest_attacker_percent": _p(r.strongest_acc),
        "strongest_attacker_model": r.strongest_model,
        "models_tried_as_attacker": r.n_attackers,
        "attackers": [{"model": a["model"], "signer_id_accuracy_percent": _p(a["accuracy"]),
                       "training_epochs": a["epochs"] or "not trained in epochs",
                       "seeds": a["seeds"], "folds": a["folds"]} for a in r.attackers],
        "reading": v.headline,
    }


def protocol_facts(r: Round, settings: dict) -> dict:
    """Settings of the study, read from the config the rounds were run with."""
    cfg = load_config(settings["rounds"]["base_configs"][r.dataset])
    return {
        "dataset": r.dataset, "signs": r.n_signs, "signers": r.n_signers,
        "videos": r.n_clips, "pose_estimator": cfg.pose.estimator,
        "keypoints_available": 543, "frames_per_clip": cfg.features.n_frames,
        "shoulder_normalisation": cfg.features.normalize,
        "velocity_channels": cfg.features.use_velocity,
        "settings_of_the_main_model_only": {
            "model": r.model, "training_epochs": cfg.training.epochs, "seeds": r.n_seeds},
        "sign_test": "signers never seen in training", "sign_folds": r.sign_folds,
        "signer_test": "signs never seen in training, same signers",
        "signer_folds": r.signer_folds,
    }


def facts(locked: list[Round], settings: dict) -> dict:
    out = {"research_question": QUESTION,
           "study": [], "rounds": [round_facts(r, settings) for r in locked]}
    for d in dict.fromkeys(r.dataset for r in locked):
        out["study"].append(protocol_facts(next(r for r in locked if r.dataset == d),
                                           settings))
    if len(locked) > 1:
        lo, hi = (f(locked, key=lambda r: privacy_score(r, settings)) for f in (min, max))
        top = max(locked, key=lambda r: r.sign_acc)
        out["across_rounds"] = {
            "rounds": len(locked), "best_sign_accuracy": top.title,
            "hardest_to_identify": lo.title, "easiest_to_identify": hi.title}
    return out


class UnsafePayload(RuntimeError):
    pass


def check_payload(value, where: str = "payload") -> None:
    """Refuse to send anything but short text, settings and single numbers."""
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str):
        if len(value) > 6000:
            raise UnsafePayload(f"{where} is too long to be a fact")
        if re.search(r"(^|\s)(/Users/|/home/|[A-Za-z]:\\)|\.(mp4|mov|avi|npz|npy|png|jpe?g)\b"
                     r"|data:image", value, re.I):
            raise UnsafePayload(f"{where} looks like a file")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            check_payload(v, f"{where}.{k}")
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 4 and all(isinstance(v, (int, float)) for v in value):
            raise UnsafePayload(f"{where} looks like raw coordinates")
        for i, v in enumerate(value):
            check_payload(v, f"{where}[{i}]")
        return
    raise UnsafePayload(f"{where} is a {type(value).__name__}, which is never sent")


# ------------------------------------------------------------ checking the text
def clean_citations(text: str, keys: set[str]) -> str:
    """Keep citations to real sources; turn any other into [needs source]."""
    def fix(m):
        wanted = [k.strip().lstrip("@") for k in m[1].split(";")]
        good = [k for k in wanted if k in keys]
        out = f"[@{'; @'.join(good)}]" if good else ""
        return (out + " " + NEEDS).strip() if len(good) < len(wanted) else out
    return CITE.sub(fix, text)


def cited_keys(text: str) -> list[str]:
    return [k.strip().lstrip("@") for m in CITE.finditer(text) for k in m[1].split(";")]


_NUM = re.compile(r"(?<![\w.@-])\d[\d,]*(?:\.\d+)?")


def _numbers(value) -> set[float]:
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, str):
        return {float(n.replace(",", "")) for n in _NUM.findall(value)}
    items = value.values() if isinstance(value, dict) else value
    return set().union(*(_numbers(v) for v in items)) if items else set()


def unsupported_numbers(text: str, allowed) -> list[str]:
    """Numbers in `text` that are not in the facts, even after rounding."""
    known = _numbers(allowed)
    ok = known | {float(round(k)) for k in known} | {0.0, 1.0, 2.0, 100.0}
    ok |= {float(int(k + .5)) for k in known}
    return list(dict.fromkeys(
        n for n in _NUM.findall(CITE.sub("", text))
        if float(n.replace(",", "")) not in ok))


# ------------------------------------------------------------------- templates
def _list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _about(sources: list[Source], topic: str, n: int = 3) -> list[Source]:
    """Sources on a topic: in the title, or more than in passing in the abstract."""
    first = TOPICS[topic][1][0]
    often = lambda s: (on_topic(topic, s.abstract)                # noqa: E731
                       and len(re.findall(first, s.abstract, re.I)) > 1)
    hits = [s for s in sources if on_topic(topic, s.title) or often(s)]
    return sorted(hits, key=lambda s: -on_topic(topic, s.title))[:n]


def _cite(sources: list[Source]) -> str:
    return f"[@{'; @'.join(s.key for s in sources)}]" if sources else NEEDS


def _authors(s: Source) -> str:
    from .sources import _surname

    last = [_surname(a) for a in s.authors]
    return (last[0] if len(last) == 1 else f"{last[0]} and {last[1]}" if len(last) == 2
            else f"{last[0]} et al.")


def round_paragraph(r: Round, settings: dict) -> str:
    text = (
        f"With {r.n_points} {r.points_phrase} ({r.title}), sign accuracy on signers never "
        f"seen in training was {_p(r.sign_acc)}% (± {_p(r.sign_sd)} across "
        f"{r.sign_folds} folds; chance {_p(r.sign_chance)}%). Signer ID accuracy was "
        f"{_p(r.signer_acc)}% (± {_p(r.signer_sd)} across {r.signer_folds} folds), against "
        f"a chance level of {_p(r.signer_chance)}%.")
    if r.n_attackers > 1 and r.strongest_acc - r.signer_acc >= .005:
        text += (f" The strongest of the {r.n_attackers} models tried on these points "
                 f"reached {_p(r.strongest_acc)}%, which is the figure a privacy claim "
                 "has to use.")
    elif r.n_attackers > 1:
        text += (f" None of the {r.n_attackers} models tried on these points identified "
                 "signers more often.")
    return text


def template_paragraphs(slots: list[str], locked: list[Round], sources: list[Source],
                        settings: dict) -> dict[str, str]:
    """Plain, correct paragraphs built from the numbers alone."""
    if not locked:
        return {}
    by_id = {round_slot(r.id): r for r in locked}
    study = facts(locked, settings)["study"][0]
    main = study["settings_of_the_main_model_only"]
    ranked = sorted(locked, key=lambda r: privacy_score(r, settings))
    lo, hi, best = ranked[0], ranked[-1], max(locked, key=lambda r: r.sign_acc)
    strong = lambda r: max(r.signer_acc, r.strongest_acc)         # noqa: E731
    green = [r for r in locked if verdict(r, settings).colour == "green"]

    if len(locked) == 1:
        overview = (f"So far one keypoint subset is included: {lo.title} "
                    f"({lo.n_points} points). More rounds are needed before a pattern "
                    "across subsets can be described.")
    else:
        overview = (
            f"Across the {len(locked)} subsets included so far, sign accuracy was highest "
            f"with {best.title} ({_p(best.sign_acc)}%). Signers were hardest to identify "
            f"from {lo.title} (at most {_p(strong(lo))}%) and easiest to identify from "
            f"{hi.title} ({_p(strong(hi))}%).")
    if green:
        few = min(green, key=lambda r: r.n_points)
        meaning = (f"These results suggest that signs can be read from few points while the "
                   f"signer stays hard to identify. With {few.n_points} "
                   f"{few.points_phrase}, sign accuracy was {_p(few.sign_acc)}% and no "
                   f"model tried identified the signer more than {_p(strong(few))}% of the "
                   f"time, against {_p(few.signer_chance)}% for guessing. That is still "
                   "above chance, so the risk is reduced and not removed.")
    else:
        meaning = ("None of the subsets included so far keeps signs readable while also "
                   "keeping the signer close to chance level.")
    privacy, points = _about(sources, "privacy"), _about(sources, "keypoints")
    described, hidden = (" ".join(filter(None, map(_about_source, group)))
                         for group in (points, privacy))
    text = {
        "abstract.main": (
            "Sign language software often works from body keypoints instead of video. "
            "Keypoints may still reveal who is signing. We measure sign recognition and "
            f"signer identification on the same keypoint subsets. {meaning}"),
        "introduction.problem": (
            "Many sign language systems reduce a video to keypoints, the positions of "
            "joints and facial landmarks in each frame. This removes the image of the "
            "person, but body proportions and posture remain, and these may be enough to "
            f"tell who is signing {_cite(privacy)}."),
        "introduction.question": (
            f"This paper asks: {QUESTION} We train one model to name the sign and another "
            "to name the signer on the same subset of keypoints, and compare both with "
            "random guessing."),
        "related_work.recognition": described or
            f"Earlier work has studied which keypoints are needed to recognise signs {NEEDS}.",
        "related_work.privacy": hidden or
            f"Earlier work has studied how to hide a signer's identity {NEEDS}.",
        "methods.data": (
            f"We use the {study['dataset'].upper()} dataset {_dataset_cite(study, sources)}, "
            f"with {study['signs']} signs performed by {study['signers']} signers in "
            f"{study['videos']:,} videos."),
        "methods.pipeline": (
            f"Keypoints were extracted with MediaPipe Holistic "
            f"{NEEDS}, which gives {study['keypoints_available']} points per frame. Every "
            f"clip was resampled to {study['frames_per_clip']} frames"
            + (" and centred and scaled by the shoulders" if study["shoulder_normalisation"]
               else "") + ". For each subset, all other points were removed, and two "
            "classifiers with the same design and the same training budget of "
            f"{main['training_epochs']} epochs were trained: one to name the sign, one to "
            "name the signer."),
        "methods.tests": (
            "Sign recognition was tested on signers who were not in the training data "
            f"({study['sign_folds']} folds). Signer identification was tested on signs that "
            f"were not in the training data ({study['signer_folds']} folds), so the model "
            f"could not rely on a familiar sign. Each test used {main['seeds']} random "
            "seeds. Chance level is 1 divided by the number of classes."),
        "methods.subsets": (
            "The subset included so far is " if len(locked) == 1 else
            f"The {len(locked)} subsets included so far are ") + _list(
            [f"{r.title} ({r.n_points} points)" for r in locked]) + ".",
        "results.overview": overview,
        "discussion.main": meaning,
        "limitations.main": (
            f"The study uses one dataset with {study['signers']} signers, so the results may "
            "not hold for other sign languages or larger groups. It tests single signs, and "
            "cannot show what is lost when facial grammar is removed. Signer ID is tested on "
            "people who are in the training data. A stronger identification model could do "
            "better than those tried here, so every signer ID score is a lower bound on what "
            "the keypoints reveal."),
    }
    return {s: (round_paragraph(by_id[s], settings) if s in by_id else text[s])
            for s in slots if s in by_id or s in text}


def _first(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())[0] if text.strip() else ""


def _about_source(s: Source) -> str:
    """"The authors test ..." -> "dos Santos et al. test ... [@key]."."""
    text = _first(s.summary)
    if not text.startswith("The authors "):
        return ""                 # an abstract's own words are not ours to paste in
    return f"{_authors(s)} {text[12:].rstrip('.')} [@{s.key}]."


def _dataset_cite(study: dict, sources: list[Source]) -> str:
    """The dataset's own paper, if the user has added it."""
    name = study["dataset"].lower()
    return _cite([s for s in sources if name in s.title.lower()][:1])


def template_finding(r: Round, sources: list[Source], topics: list[str],
                     settings: dict) -> dict:
    best = None
    for topic in topics:
        hits = _about(sources, topic, 1)
        if hits:
            best = (hits[0], TOPICS[topic][0])
            break
    return {
        "headline": f"{r.title}: the sign was right {pct(r.sign_acc)} of the time and the "
                    f"signer {pct(max(r.signer_acc, r.strongest_acc))}.",
        "source_key": best[0].key if best else "",
        "because": f"it is about {best[1]}, which is what this round measured." if best
                   else ""}


# ---------------------------------------------------------------- money
def price(model: str, settings: dict) -> tuple[float, float]:
    w = settings["writer"]
    return tuple(w["prices"].get(model, w["fallback_price"]))


def cost(model: str, tokens_in: int, tokens_out: int, settings: dict) -> float:
    i, o = price(model, settings)
    return (tokens_in * i + tokens_out * o) / 1e6


class Ledger:
    """One line per API call: when, what for, how many tokens, what it cost."""

    def __init__(self, state_dir: Path = STATE_DIR):
        self.path = Path(state_dir) / "ai_usage.jsonl"

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def add(self, purpose: str, model: str, tokens_in: int, tokens_out: int,
            usd: float) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"time": now(), "purpose": purpose, "model": model,
                                "tokens_in": tokens_in, "tokens_out": tokens_out,
                                "usd": round(usd, 6)}) + "\n")

    def month_total(self, month: str | None = None) -> float:
        month = month or dt.date.today().strftime("%Y-%m")
        return sum(e["usd"] for e in self.entries() if e["time"].startswith(month))


def estimate(prompt_chars: int, settings: dict, ledger: Ledger,
             purpose: str = "paper") -> float:
    """Rough cost of the next update, for the label next to the button.

    The exact input size is counted by the API just before sending.
    """
    past = [e["tokens_out"] for e in ledger.entries() if e["purpose"] == purpose][-5:]
    out = sum(past) / len(past) if past else 4000
    return cost(settings["writer"]["model"], prompt_chars // 3, int(out), settings)


# ---------------------------------------------------------------------- Claude
SYSTEM = """\
You draft paragraphs for a student's research paper about a trade-off: how many body \
keypoints are needed to recognise a sign, and how much those keypoints reveal about who \
is signing. The student will rewrite your draft in their own words.

You receive FACTS (measured numbers and study settings), SOURCES (the only papers that \
may be cited) and a list of SLOTS to write, one paragraph each.

Numbers. Every number you write must appear in FACTS, or in the abstract of a source you \
cite in that sentence. You may round to whole percent. Do not work out new numbers such \
as differences or ratios. State the chance level whenever you give a signer ID score.

Methods. Describe the dataset, models and settings only from FACTS. Leave out anything \
else you happen to know about them, even if you are sure of it. The attackers were not \
all trained alike: each has its own epochs, seeds and folds under "attackers". Never say \
that one setting holds for every model unless FACTS shows it does.

Citations. Cite only papers in SOURCES, written [@key] or [@key1; @key2], and only for \
something their title or abstract says. Where a claim needs a paper that is not in \
SOURCES (for example the dataset, the pose estimator or a model design), write \
[needs source] and do not name a paper.

Claims. Say what was measured and no more. "strongest_attacker_percent" is the best score \
any tried model reached at naming the signer; a claim about privacy has to rest on it and \
not on a weaker model's score. A score above chance means some identity still leaks. \
Signer ID results are lower bounds, since a better model might do better. Describe only \
the rounds in FACTS, and say so when there are too few to show a pattern.

Style. Clear academic English in short sentences that a first-year student could follow. \
Use "we". One paragraph per slot, no headings, no lists, no Markdown apart from the \
citation form above. Name keypoint subsets by their title, not their code name."""


@dataclass
class Draft:
    """What one writing pass produced, however it was written."""

    paragraphs: dict[str, str]
    finding: dict | None
    what_changed: str
    origin: str                       # "ai" or "template"
    usd: float = 0.0
    model: str = ""
    note: str = ""                    # why the AI was not used, if it was not
    warnings: dict[str, list[str]] = field(default_factory=dict)


class WriterUnavailable(RuntimeError):
    """The AI could not be used. The message says why, in plain words."""


def ai_status(settings: dict) -> tuple[bool, str]:
    if not settings["writer"]["enabled"]:
        return False, "AI writing is switched off."
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False, "No API key found. Add ANTHROPIC_API_KEY to .env and restart."
    return True, ""


def source_facts(sources: list[Source]) -> list[dict]:
    return [{"key": s.key, "title": s.title, "authors": s.authors, "year": s.year,
             "venue": s.venue, "abstract": s.abstract or s.summary} for s in sources]


def build_prompt(slots: list[str], locked: list[Round], new: Round | None,
                 sources: list[Source], kept: dict[str, str], settings: dict) -> str:
    """The whole message sent to the API, after the payload check."""
    by_id = {round_slot(r.id): r for r in locked}
    payload = {
        "FACTS": facts(locked, settings),
        "SOURCES": source_facts(sources),
        "SLOTS": [{"slot": s, "section": slot_section(s).replace("_", " "),
                   "about": (f"The result of the round “{by_id[s].title}”." if s in by_id
                             else SLOTS[s][1])} for s in slots],
        "ALREADY_WRITTEN_BY_THE_STUDENT": kept,
        "NEW_ROUND": new.id if new else None,
    }
    check_payload(payload)
    ask = (f"Write every slot. Also give the finding of NEW_ROUND in one plain sentence, "
           "the one source it connects to most directly, and why, completing the sentence "
           "“This connects to that paper because ...”. Use an empty source_key if none "
           "fits." if new else
           "Write every slot. There is no new round, so leave the finding fields empty.")
    return (f"{json.dumps(payload, indent=1, ensure_ascii=False)}\n\n{ask} In what_changed, "
            "say in one sentence what is new in this version of the draft. Paragraphs "
            "already written by the student are context: stay consistent with them and do "
            "not rewrite them.")


def _schema(slots: list[str], sources: list[Source]) -> dict:
    obj = lambda props: {"type": "object", "properties": props,   # noqa: E731
                         "required": list(props), "additionalProperties": False}
    text = {"type": "string"}
    return obj({
        "paragraphs": {"type": "array", "items": obj(
            {"slot": {"type": "string", "enum": slots}, "text": text})},
        "finding": obj({"headline": text, "because": text, "source_key": {
            "type": "string", "enum": [s.key for s in sources] + [""]}}),
        "what_changed": text})


def call_claude(prompt: str, schema: dict, settings: dict, ledger: Ledger,
                purpose: str, client=None) -> tuple[dict, float, str]:
    """One request. Returns (parsed JSON, cost, model that answered)."""
    import anthropic

    w = settings["writer"]
    model, max_out = w["model"], int(w["max_output_tokens"])
    client = client or anthropic.Anthropic(timeout=240.0)
    messages = [{"role": "user", "content": prompt}]
    out_cfg = {"effort": w["effort"], "format": {"type": "json_schema", "schema": schema}}
    extra = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
             if w.get("refusal_fallback") else {})
    try:
        tokens = client.messages.count_tokens(
            model=model, system=SYSTEM, messages=messages).input_tokens
        # The cap is a hard promise, so assume the longest answer allowed.
        worst = cost(model, tokens, max_out, settings)
        left = float(w["monthly_cap_usd"]) - ledger.month_total()
        if worst > left:
            raise WriterUnavailable(
                f"This update could cost up to ${worst:.2f}, and ${max(left, 0):.2f} is "
                "left of your monthly cap.")
        r = client.beta.messages.create(
            model=model, max_tokens=max_out, system=SYSTEM, messages=messages,
            output_config=out_cfg, **extra)
    except anthropic.AuthenticationError as e:
        raise WriterUnavailable("The API key was not accepted.") from e
    except anthropic.PermissionDeniedError as e:
        raise WriterUnavailable("This API key is not allowed to use that model.") from e
    except anthropic.NotFoundError as e:
        raise WriterUnavailable(f"The model “{model}” was not found. Check the model name "
                                "in the settings.") from e
    except anthropic.RateLimitError as e:
        raise WriterUnavailable("The AI service is busy. Try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise WriterUnavailable(f"The AI service answered with an error "
                                f"({e.status_code}).") from e
    except anthropic.APIConnectionError as e:
        raise WriterUnavailable("Could not reach the AI service. Check the internet "
                                "connection.") from e

    usd = cost(r.model, r.usage.input_tokens, r.usage.output_tokens, settings)
    ledger.add(purpose, r.model, r.usage.input_tokens, r.usage.output_tokens, usd)
    if r.stop_reason == "refusal":
        raise WriterUnavailable("The AI declined this request.")
    if r.stop_reason == "max_tokens":
        raise WriterUnavailable("The AI's answer was cut off. Raise max_output_tokens in "
                                "the settings.")
    text = "".join(b.text for b in r.content if b.type == "text")
    try:
        return json.loads(text), usd, r.model
    except json.JSONDecodeError as e:
        raise WriterUnavailable("The AI's answer could not be read.") from e


def write(slots: list[str], locked: list[Round], new: Round | None,
          sources: list[Source], kept: dict[str, str], settings: dict,
          topics: list[str], state_dir: Path = STATE_DIR, client=None) -> Draft:
    """Draft `slots`. Falls back to templates, and says so, if the AI can't run."""
    base = template_paragraphs(slots, locked, sources, settings)
    finding = template_finding(new, sources, topics, settings) if new else None
    changed = (f"Added the round “{new.title}”." if new else "Updated after a round was "
               "taken out.")
    ok, why = ai_status(settings)
    if not ok and client is None or not locked:
        return Draft(base, finding, changed, "template", note=why)
    prompt = build_prompt(slots, locked, new, sources, kept, settings)
    try:
        data, usd, model = call_claude(prompt, _schema(slots, sources), settings,
                                       Ledger(state_dir), "paper", client)
    except WriterUnavailable as e:
        return Draft(base, finding, changed, "template", note=str(e))

    keys = {s.key for s in sources}
    all_facts = facts(locked, settings)
    paragraphs, warnings = dict(base), {}
    for p in data["paragraphs"]:
        if p["slot"] not in slots or not p["text"].strip():
            continue
        text = clean_citations(" ".join(p["text"].split()), keys)
        cited = [s for s in sources if s.key in cited_keys(text)]
        bad = unsupported_numbers(text, [all_facts, source_facts(cited)])
        paragraphs[p["slot"]] = text
        if bad:
            warnings[p["slot"]] = bad
    if new and data["finding"]["headline"].strip():
        f = data["finding"]
        finding = {"headline": f["headline"].strip(), "because": f["because"].strip(),
                   "source_key": f["source_key"] if f["source_key"] in keys else ""}
    return Draft(paragraphs, finding, data["what_changed"].strip() or changed, "ai", usd,
                 model, warnings=warnings)


SUMMARY_ASK = (
    "For each paper in PAPERS, write two things in words a high-school student knows. "
    "summary: two short sentences on what the authors did and found, starting with "
    "“The authors”. relevance: one sentence on how it relates to this research question: "
    f"“{QUESTION}” Use only the title and abstract given. If the abstract is "
    "empty, leave both empty.")


def summarise(sources: list[Source], settings: dict, state_dir: Path = STATE_DIR,
              client=None) -> str:
    """Give papers a plain summary, in place. Returns why not, if it couldn't.

    Without the AI a paper keeps the opening sentences of its own abstract.
    """
    todo = [s for s in sources if s.abstract]
    ok, why = ai_status(settings)
    if not todo or (not ok and client is None):
        return "" if not todo else why
    papers = {"PAPERS": [{"key": s.key, "title": s.title, "abstract": s.abstract[:6000]}
                         for s in todo]}
    check_payload(papers)
    item = {"type": "object", "additionalProperties": False,
            "required": ["key", "summary", "relevance"],
            "properties": {"key": {"type": "string", "enum": [s.key for s in todo]},
                           "summary": {"type": "string"}, "relevance": {"type": "string"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["papers"],
              "properties": {"papers": {"type": "array", "items": item}}}
    try:
        data, _, _ = call_claude(
            f"{json.dumps(papers, indent=1, ensure_ascii=False)}\n\n{SUMMARY_ASK}", schema,
            settings, Ledger(state_dir), "sources", client)
    except WriterUnavailable as e:
        return str(e)
    by_key = {s.key: s for s in todo}
    for p in data["papers"]:
        s = by_key.get(p["key"])
        if s and p["summary"].strip() and not unsupported_numbers(
                p["summary"] + " " + p["relevance"], [s.title, s.abstract]):
            s.summary, s.relevance = p["summary"].strip(), p["relevance"].strip()
    return ""
