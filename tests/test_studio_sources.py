"""No paper gets in without an ID, a live link and a matching title."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from spt.studio import sources as S
from spt.studio.rounds import load_rounds
from spt.studio.store import CONFIG_DIR, REPO_ROOT, load_settings

SETTINGS = load_settings()
ROUND = next(r for r in load_rounds(REPO_ROOT / "results", SETTINGS)
             if r.id == "lsa64:fingertips_10:bigru")


def paper(title="Sign Language Recognition from Hand Keypoints", **k):
    d = dict(title=title, authors=["Ana Diaz"], year=2025, venue="arXiv preprint",
             url="https://arxiv.org/abs/2501.00001", arxiv="2501.00001", arxiv_category="cs.CV",
             abstract="We recognise sign language signs from hand keypoints. It works.")
    return S.Source(**(d | k))


@pytest.fixture
def found(monkeypatch):
    """Replace the three search engines and the live check."""
    hits = []
    for name in ("search_semantic_scholar", "search_arxiv", "search_acl"):
        monkeypatch.setattr(S, name, lambda *a, _n=name, **k:
                            list(hits) if _n == "search_arxiv" else [])
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    monkeypatch.setattr(S, "record_semantic_scholar", lambda ps, k="": [None] * len(ps))
    monkeypatch.setattr(S, "verify", lambda s: replace(s, checked="2026-01-01T00:00:00"))
    return hits


def run(state):
    lib = S.Library(state)
    return lib, S.find_papers(ROUND, "green", SETTINGS, lib)


@pytest.mark.parametrize("text,kind,ident", [
    ("https://arxiv.org/abs/2510.24887v2", "arxiv", "2510.24887"),
    ("10.48550/arXiv.2510.24887", "arxiv", "2510.24887"),
    ("https://aclanthology.org/2025.at4ssl-1.1/", "acl", "2025.at4ssl-1.1"),
    ("https://doi.org/10.1145/3411764.3445350", "doi", "10.1145/3411764.3445350")])
def test_references_are_recognised(text, kind, ident):
    assert S.parse_reference(text) == (kind, ident)


def test_other_websites_are_refused():
    with pytest.raises(S.LookupFailed):
        S.parse_reference("https://example.com/my-great-paper")


def test_seeds_are_complete_and_were_checked():
    seeds = [S.Source(**x) for x in json.loads((CONFIG_DIR / "seed_sources.json").read_text())]
    assert len(seeds) == 5
    for s in seeds:
        assert s.checked and s.url.startswith("https://") and s.authors and s.year
        assert (s.doi or s.arxiv or s.acl) and s.summary and s.relevance


def test_a_good_paper_is_added_with_its_reason(state, found):
    found.append(paper())
    lib, out = run(state)
    assert [s.title for s in out["added"]] == [paper().title]
    assert lib.sources[-1].added_by == S.AUTO and "title" in lib.sources[-1].relevance


@pytest.mark.parametrize("bad,reason", [
    (dict(arxiv="", url="https://x.org"), "no DOI"),
    (dict(title="A Survey of Sign Language", abstract="All about sign language."), "topic"),
    (dict(arxiv_category="econ.GN"), "peer-reviewed")])
def test_a_paper_failing_any_rule_waits_for_review(state, found, bad, reason):
    found.append(paper(**bad))
    lib, out = run(state)
    assert not out["added"] and len(lib.sources) == 5
    assert reason in " ".join(lib.suggested[0].why_not_added)


def test_a_title_that_does_not_match_its_link_is_not_added(state, found, monkeypatch):
    def mismatch(s):
        raise S.LookupFailed("The link opens a different paper.")
    monkeypatch.setattr(S, "verify", mismatch)
    found.append(paper())
    lib, out = run(state)
    assert not out["added"] and "different paper" in lib.suggested[0].why_not_added[0]


def test_verify_compares_titles(monkeypatch):
    monkeypatch.setattr(S, "fetch_arxiv", lambda i: paper(title="Something Else Entirely"))
    with pytest.raises(S.LookupFailed):
        S.verify(paper())


def test_unchecked_papers_cannot_enter_the_library(state):
    with pytest.raises(S.LookupFailed):
        S.Library(state).add(paper(), S.ME)


def test_at_most_three_are_added_per_round(state, found):
    found += [paper(title=f"Sign Language Recognition from Keypoints Part {i}", arxiv=f"2501.0000{i}")
              for i in range(6)]
    assert len(run(state)[1]["added"]) == SETTINGS["search"]["max_auto_add_per_round"]


def test_dismissed_papers_do_not_come_back(state, found):
    found.append(paper())
    lib = S.Library(state)
    lib.dismiss(paper())
    assert run(state)[1]["added"] == []


def test_a_site_being_down_is_reported_not_hidden(state, found, monkeypatch):
    def down(*a, **k):
        raise S.LookupFailed("busy")
    monkeypatch.setattr(S, "search_semantic_scholar", down)
    found.append(paper())
    out = run(state)[1]
    assert out["added"] and "Semantic Scholar" in out["problems"][0]


def test_search_words_hold_no_study_data():
    _, queries = S.search_plan(ROUND, "green")
    assert not any(ch.isdigit() for q in queries for ch in q)


def test_citation_keys_are_unique():
    k = S.make_key(["Ana Diaz"], 2025, "Sign Things", set())
    assert S.make_key(["Ana Diaz"], 2025, "Sign Things", {k}) != k
