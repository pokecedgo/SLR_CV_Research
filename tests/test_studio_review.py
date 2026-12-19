"""The sticker is rare and earned; every other suggestion still gets a review."""

from __future__ import annotations

import pytest

from spt.studio import sources as S
from spt.studio.review import STRONG, USEFUL, WEAK, best_first, review

PRIVATE = "Anonymising Signers in Sign Language Video"


def paper(title=PRIVATE, **k):
    d = dict(title=title, authors=["Ana Diaz"], year=2025, venue="A Conference",
             url="https://arxiv.org/abs/2501.00001", arxiv="2501.00001", peer_reviewed=True,
             abstract="We hide the identity of the signer in sign language video.",
             checked="2026-01-01T00:00:00")
    return S.Source(**(d | k))


def test_a_close_checked_published_paper_is_strong():
    r = review(paper())
    assert r.level == STRONG and r.good and r.where and not r.watch


@pytest.mark.parametrize("missing,words", [
    (dict(peer_reviewed=False), "preprint"), (dict(abstract=""), "abstract"),
    (dict(checked=""), "link")])
def test_anything_missing_takes_the_sticker_away_and_says_so(missing, words):
    r = review(paper(**missing))
    assert r.level == USEFUL and words in " ".join(r.watch)


def test_testing_the_study_s_claim_counts_only_with_a_fitting_title():
    claim = "Skeleton poses are privacy-preserving. We study sign language with MediaPipe."
    good = paper("Evaluating Pose Estimation for Sign Language Recognition", abstract=claim)
    aside = paper("Sign Language Resources for Small Languages", abstract=claim)
    assert review(good).strong and "Discussion" in review(good).where
    assert review(aside).level == WEAK and review(aside).watch


def test_a_plain_baseline_gets_a_review_but_no_sticker():
    r = review(paper("Pose-Based Networks for Isolated Sign Language Recognition",
                     abstract="We use MediaPipe landmarks for sign language."))
    assert r.level == USEFUL and r.good


def test_off_topic_papers_still_get_a_review():
    r = review(paper("A Study of Birds", abstract="Birds sing."))
    assert r.level == WEAK and r.good and not r.where


def test_strong_ones_come_first():
    weak, strong = paper("Sign Language History"), paper()
    assert [s for s, _ in best_first([weak, strong])] == [strong, weak]


def record(**k):
    return {"title": PRIVATE, "venue": "arXiv.org", "abstract": "From the record.",
            "externalIds": {"DOI": "10.48550/arXiv.2501.00001"}, "publicationTypes": []} | k


def test_record_fills_a_missing_abstract_but_never_replaces_one():
    assert S.with_record(paper(abstract=""), record()).abstract == "From the record."
    assert S.with_record(paper(), record()).abstract == paper().abstract


def test_record_of_another_paper_is_ignored():
    s = paper(peer_reviewed=False, abstract="")
    assert S.with_record(s, record(title="Something Else")) == s
    assert S.with_record(s, None) == s


def test_an_arxiv_copy_does_not_become_peer_reviewed():
    assert not S.with_record(paper(peer_reviewed=False), record()).peer_reviewed


def test_published_version_must_pass_the_doi_check(monkeypatch):
    s = paper(peer_reviewed=False, relevance="why", found_for="r")
    rec = record(externalIds={"DOI": "10.1109/x.1"})
    monkeypatch.setattr(S, "fetch_doi", lambda d: paper(
        doi=d, arxiv="", venue="Proceedings", abstract="", relevance=""))
    out = S.with_record(s, rec)
    assert out.peer_reviewed and out.venue == "Proceedings" and out.doi == "10.1109/x.1"
    assert (out.abstract, out.relevance, out.found_for) == (s.abstract, "why", "r")
    monkeypatch.setattr(S, "fetch_doi", lambda d: paper("Something Else", doi=d))
    assert S.with_record(s, rec) == s


def test_a_named_conference_counts_as_published():
    out = S.with_record(paper(peer_reviewed=False),
                        record(venue="Face and Gesture", publicationTypes=["Conference"]))
    assert out.peer_reviewed and out.venue == "Face and Gesture"


def test_checking_keeps_a_paper_whose_link_fails(state, monkeypatch):
    lib = S.Library(state)
    lib.suggest(paper(checked=""), ["waiting"])

    def down(s):
        raise S.LookupFailed("No such page.")
    monkeypatch.setattr(S, "verify", down)
    assert "No such page" in S.check_suggestions(lib)[0]
    kept = S.Library(state).suggested[0]
    assert not kept.checked and kept.why_not_added == ["No such page."]


def test_a_busy_site_leaves_papers_for_the_next_check(state, monkeypatch):
    lib = S.Library(state)
    lib.suggest(paper(checked=""), ["waiting"])
    monkeypatch.setattr(S, "verify", lambda s: paper())

    def busy(*a):
        raise S.LookupFailed("busy")
    monkeypatch.setattr(S, "record_semantic_scholar", busy)
    assert "busy" in S.check_suggestions(lib)[0]
    assert not S.Library(state).suggested[0].checked
