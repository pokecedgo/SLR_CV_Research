"""The draft follows the locks, keeps the user's words, and invents nothing."""

from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from spt.studio import paper as P, writer as W
from spt.studio.rounds import load_rounds
from spt.studio.sources import Library
from spt.studio.store import REPO_ROOT, load_settings

SETTINGS = load_settings()
ROUNDS = load_rounds(REPO_ROOT / "results", SETTINGS)


def get(subset):
    return next(r for r in ROUNDS if r.id == f"lsa64:{subset}:bigru")


TIPS, BODY = get("fingertips_10"), get("body_hands_no_face")


class FakeClaude:
    """Stands in for the API client: replies with `text` in every asked slot."""

    def __init__(self, text="Sign accuracy was 94.4%.", tokens=3000, stop="end_turn"):
        self.text, self.tokens, self.stop, self.sent = text, tokens, stop, []
        self.messages = NS(count_tokens=lambda **k: NS(input_tokens=self.tokens))
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **k):
        self.sent.append(k)
        slots = k["output_config"]["format"]["schema"]["properties"]["paragraphs"][
            "items"]["properties"]["slot"]["enum"]
        body = {"paragraphs": [{"slot": s, "text": self.text} for s in slots],
                "finding": {"headline": "Few points work.", "because": "It asks the same.",
                            "source_key": "dossantos2025proper"}, "what_changed": "More."}
        return NS(model=k["model"], stop_reason=self.stop, usage=NS(input_tokens=3000,
                  output_tokens=1000), content=[NS(type="thinking", thinking=""),
                                                NS(type="text", text=json.dumps(body))])


@pytest.fixture
def draft(state):
    paper, lib = P.Paper(state), Library(state)
    paper.lock(TIPS, ROUNDS, lib, SETTINGS)
    return paper, lib


# ----------------------------------------------------------------- locking
def test_locking_writes_every_section_with_the_real_numbers(draft):
    paper, _ = draft
    assert all(paper.section(s) for s in P.SECTIONS)
    text = paper.paragraph(W.round_slot(TIPS.id))["text"]
    assert f"{100 * TIPS.sign_acc:.1f}%" in text and f"{100 * TIPS.signer_acc:.1f}%" in text
    assert all(p["status"] == P.AI_DRAFT for p in paper.d["paragraphs"])


def test_second_lock_leaves_background_paragraphs_alone(draft):
    paper, lib = draft
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    changed = {c["slot"] for c in paper.d["changes"]}
    assert {"methods.subsets", "results.overview", W.round_slot(BODY.id)} <= changed
    assert not changed & {"introduction.problem", "related_work.recognition",
                          "related_work.privacy", "methods.data"}


def test_no_paragraph_goes_on_saying_there_is_only_one_round(state):
    """An AI draft that counted the rounds must be refreshed when one is added."""
    paper, lib = P.Paper(state), Library(state)
    paper.lock(TIPS, ROUNDS, lib, SETTINGS, FakeClaude("We have only one subset so far."))
    paper.lock(BODY, ROUNDS, lib, SETTINGS, FakeClaude("We have two subsets."))
    old = [p["slot"] for p in paper.d["paragraphs"] if "only one subset" in p["text"]]
    assert not {"abstract.main", "introduction.question", "results.overview",
                "discussion.main", "limitations.main"} & set(old)


def test_unlocking_drops_the_round_everywhere(draft):
    paper, lib = draft
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    paper.answer_finding(paper.open_finding()["id"], True)
    paper.unlock(BODY.id, ROUNDS, lib, SETTINGS)
    assert paper.locked == [TIPS.id]
    assert BODY.title not in P.to_markdown(paper, lib)


def test_unlocking_the_last_round_removes_automatic_text_only(draft):
    paper, lib = draft
    paper.edit("introduction.problem", "My own words.")
    paper.unlock(TIPS.id, ROUNDS, lib, SETTINGS)
    assert [p["text"] for p in paper.d["paragraphs"]] == ["My own words."]


def test_quick_checks_cannot_be_locked(state):
    from dataclasses import replace

    with pytest.raises(ValueError, match="quick check"):
        P.Paper(state).lock(replace(TIPS, quick=True), ROUNDS, Library(state), SETTINGS)


# ---------------------------------------------------------- the user's words
@pytest.mark.parametrize("how", ["edit", "approve"])
def test_reviewed_paragraphs_are_never_overwritten(draft, how):
    paper, lib = draft
    if how == "edit":
        paper.edit("results.overview", "My own words.")
    else:
        paper.approve("results.overview")
    mine = paper.paragraph("results.overview")["text"]
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    p = paper.paragraph("results.overview")
    assert p["text"] == mine and p["offer"]["text"] != mine
    paper.take_offer("results.overview", True)
    assert paper.paragraph("results.overview")["status"] == P.AI_DRAFT


def test_rollback_restores_text_and_locks_and_erases_nothing(draft):
    paper, lib = draft
    old = [p["text"] for p in paper.d["paragraphs"]]
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    paper.roll_back(1)
    assert paper.locked == [TIPS.id] and [p["text"] for p in paper.d["paragraphs"]] == old
    assert [v["version"] for v in paper.versions()] == [3, 2, 1]
    assert P.Paper(paper.state_dir).d == paper.d


def test_adding_the_finding_keeps_the_lock_highlighted(draft):
    paper, _ = draft
    n = len(paper.d["changes"])
    paper.answer_finding(paper.open_finding()["id"], True)
    assert len(paper.d["changes"]) == n + 1 and paper.open_finding() is None


# ---------------------------------------------------------------- citations
def test_citations_outside_sources_become_needs_source():
    out = W.clean_citations("A [@real]. B [@fake]. C [@real; @fake].", {"real"})
    assert out == "A [@real]. B [needs source]. C [@real] [needs source]."


def test_removing_a_source_shows_up_in_every_export(draft):
    paper, lib = draft
    key = W.cited_keys(" ".join(p["text"] for p in paper.d["paragraphs"]))[0]
    lib.remove(key)
    assert key not in P.to_latex(paper, lib) and W.NEEDS in P.to_markdown(paper, lib)


def test_every_exported_citation_has_a_bibtex_entry(draft):
    import re

    paper, lib = draft
    with zipfile.ZipFile(io.BytesIO(P.export_zip(paper, lib))) as z:
        tex, bib = z.read("main.tex").decode(), z.read("references.bib").decode()
    keys = {k for m in re.findall(r"\\citep\{([^}]+)\}", tex) for k in m.split(",")}
    assert keys and all(f"{{{k}," in bib for k in keys)
    assert bib.count("{") == bib.count("}")


def test_latex_special_characters_are_escaped():
    assert P.tex("5% of A&B_c #1 ± é") == r"5\% of A\&B\_c \#1 $\pm$ {\'{e}}"


def test_diff_marks_words_and_escapes_html():
    out = P.diff_html("a <b> c", "a <i> c")
    assert "<ins>&lt;i&gt; </ins>" in out and "<b>" not in out


# ---------------------------------------------------------- the AI and money
def test_ai_text_is_used_and_its_cost_recorded(state):
    paper, lib, api = P.Paper(state), Library(state), FakeClaude()
    out = paper.lock(TIPS, ROUNDS, lib, SETTINGS, api)
    assert out.origin == "ai" and out.usd == pytest.approx((3000 * 4 + 1000 * 20) / 1e6)
    assert W.Ledger(state).month_total() == pytest.approx(out.usd)
    assert api.sent[0]["model"] == SETTINGS["writer"]["model"]


def test_nothing_is_sent_when_the_cap_could_be_passed(state):
    tight = SETTINGS | {"writer": SETTINGS["writer"] | {"monthly_cap_usd": .05}}
    api = FakeClaude()
    out = P.Paper(state).lock(TIPS, ROUNDS, Library(state), tight, api)
    assert not api.sent and out.origin == "template" and "cap" in out.note


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_a_bad_answer_falls_back_to_the_template_but_still_counts(state, stop):
    out = P.Paper(state).lock(TIPS, ROUNDS, Library(state), SETTINGS, FakeClaude(stop=stop))
    assert out.origin == "template" and out.note and W.Ledger(state).month_total() > 0


def test_numbers_the_ai_made_up_are_flagged(state):
    paper = P.Paper(state)
    paper.lock(TIPS, ROUNDS, Library(state), SETTINGS, FakeClaude("It was 73.2% of 10 people."))
    assert paper.paragraph("results.overview")["check_numbers"] == ["73.2"]


def test_the_prompt_holds_no_paths_files_or_coordinates(state):
    api = FakeClaude()
    P.Paper(state).lock(TIPS, ROUNDS, Library(state), SETTINGS, api)
    sent = json.dumps(api.sent[0]["messages"])
    for bad in ("/Users/", ".mp4", ".npz", "data/", "region_counts"):
        assert bad not in sent


@pytest.mark.parametrize("bad", [
    {"x": [0.1, 0.2, 0.3, 0.4, 0.5]}, {"x": "/Users/me/video"}, {"x": "clip_001.mp4"},
    {"x": b"raw"}, {"x": np.zeros(3)}])
def test_unsafe_payloads_are_refused(bad):
    with pytest.raises(W.UnsafePayload):
        W.check_payload(bad)


def test_the_key_is_never_written_down(state, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    paper = P.Paper(state)
    paper.lock(TIPS, ROUNDS, Library(state), SETTINGS, FakeClaude())
    for f in state.rglob("*"):
        assert f.is_dir() or "sk-test-not-real" not in f.read_text()


def test_paper_summaries_come_from_the_abstract(state):
    lib = Library(state)
    s = lib.sources[0]
    old = s.summary

    class Api(FakeClaude):
        def create(self, **k):
            body = {"papers": [{"key": s.key, "summary": "The authors reached 99.9%.",
                                "relevance": "Related."}]}
            return NS(model=k["model"], stop_reason="end_turn", content=[
                NS(type="text", text=json.dumps(body))], usage=NS(input_tokens=1, output_tokens=1))
    W.summarise([s], SETTINGS, state, Api())
    assert s.summary == old          # 99.9 is not in the abstract, so it is not trusted


def test_the_ai_is_told_that_attackers_had_different_budgets():
    """Told only the main model's, it wrote that all five trained for 30 epochs."""
    f = W.facts([TIPS], SETTINGS)
    by_model = {a["model"]: a for a in f["rounds"][0]["attackers"]}
    assert by_model["bigru"]["training_epochs"] == 30 and by_model["bigru"]["seeds"] == 3
    assert by_model["transformer"]["training_epochs"] == 60
    assert by_model["transformer"]["seeds"] == 1
    assert by_model["lda_average_pose"]["training_epochs"] == "not trained in epochs"
    assert "training_epochs" not in f["study"][0]
