"""Pictures come from saved results only, and the paper shows locked rounds only."""

from __future__ import annotations

import inspect
import io
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from spt import progress_emails as pe
from spt.studio import paper as P, paper_page as L, pictures as pics, writer as W
from spt.studio.rounds import load_rounds
from spt.studio.sources import Library, Source
from spt.studio.store import REPO_ROOT, load_settings

SETTINGS = load_settings()
RESULTS = REPO_ROOT / "results"
ROUNDS = load_rounds(RESULTS, SETTINGS)
sys.path.insert(0, str(REPO_ROOT / "app"))


def get(subset):
    return next(r for r in ROUNDS if r.id == f"lsa64:{subset}:bigru")


TIPS, BODY = get("fingertips_10"), get("body_hands_no_face")


@pytest.fixture(scope="module")
def data():
    return pics.Data.load(RESULTS, SETTINGS)


@pytest.mark.parametrize("name", pics.PICTURES)
def test_every_picture_draws(data, name):
    w, h = Image.open(io.BytesIO(pics.draw(name, data))).size
    assert w > 1200 and 300 < h < 2000


def test_pictures_never_open_videos_or_keypoint_files():
    code = inspect.getsource(pics)
    for word in ("cv2", "load_clip", ".npz", "keypoints_dir", "data/raw"):
        assert word not in code


def test_missing_results_are_explained_not_faked(data, tmp_path):
    with pytest.raises(pics.NoData):
        pics.Data.load(tmp_path, SETTINGS)
    with pytest.raises(pics.NoData):
        pics.preprocessing(pics.Data(tmp_path, data.rounds))


def test_preprocessing_picture_leaves_out_the_check_that_failed_to_train(data, tmp_path):
    (tmp_path / "ablations").mkdir()
    shutil.copy(RESULTS / "ablations" / "ablation_summary.csv", tmp_path / "ablations")
    fig = pics.preprocessing(pics.Data(tmp_path, data.rounds))
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert "Keeping position and body size" in labels and "No shoulder normalization" not in labels


def test_week_one_pictures_hold_back_signer_numbers():
    """That email says the signer identification numbers are not ready to share."""
    assert SETTINGS["email_pictures"][1] == ["splits", "keypoint_sets"]
    assert all(n in pics.PICTURES for v in SETTINGS["email_pictures"].values() for n in v)


# ------------------------------------------------------------------ the email
def test_pictures_go_after_the_paragraph_they_belong_to():
    body = "Hi Professor,\n\nI held out\nsigners.\n\nMore soon?\n\nBest,\nCed"
    parts = pe.place_pictures(body, {"a": "held out signers", "b": "not mentioned"})
    assert [p[1] for p in parts] == ["Hi Professor,", "I held out\nsigners.", "a", "More soon?",
                                     "b", "Best,\nCed"]


def test_chosen_pictures_survive_saving(tmp_path):
    import datetime as dt

    mail = pe.ProgressEmail(week=2, date=dt.date(2026, 12, 21), subject="s", body="b")
    pe.save(mail, tmp_path)
    assert pe.load_all(tmp_path)[0].pictures is None
    mail.pictures = []
    pe.save(mail, tmp_path)
    assert pe.load_all(tmp_path)[0].pictures == []


def test_email_preview_escapes_text_and_embeds_pictures():
    import datetime as dt

    from studio.mail import preview

    mail = pe.ProgressEmail(week=1, date=dt.date(2026, 12, 14), subject="<b>x", body="")
    out = preview(mail, "Hi <script>\n\nBest,\nCed", {"splits": (b"123", ""),
                                                      "spread": (b"", "Not run yet.")})
    assert "<script>" not in out and "<b>x" not in out
    assert out.count("data:image/png;base64,") == 1 and "Not run yet." in out


# ------------------------------------------------------------------ the paper
@pytest.fixture
def draft(state):
    paper, lib = P.Paper(state), Library(state)
    paper.lock(TIPS, ROUNDS, lib, SETTINGS)
    return paper, lib


def test_table_matches_the_rounds_and_shows_chance():
    t = L.results_table([BODY, TIPS])
    assert [r[0] for r in t["rows"]] == ["Fingertips", "Upper body + hands"]
    assert t["rows"][0][2] == "94.4 ± 1.0" and t["rows"][1][4] == "76.8"
    assert t["foot"][2:] == ["1.6", "10.0", "10.0"]


def test_page_numbers_sections_and_keeps_the_text(draft):
    paper, lib = draft
    doc = L.document(paper, lib, [TIPS])
    heads = [f"{b['text']} {b['title']}" for b in doc["blocks"] if b["kind"] == "h1"]
    assert heads[:2] == ["1 INTRODUCTION", "2 RELATED WORK"] and heads[-1] == " REFERENCES"
    shown = [b for b in doc["blocks"] if b["kind"] == "p"] + doc["abstract"]
    assert len(shown) == len(paper.d["paragraphs"]) and all(p["ai"] for p in shown)
    # One round has no curve to draw yet.
    assert [b["label"] for b in doc["blocks"] if b["kind"] == "fig"] == ["Figure 1"]
    assert len(L.figures([TIPS, BODY])) == 2


def test_citations_and_missing_sources_stay_visible(state):
    lib = Library(state)
    key = lib.sources[0].key
    got = L.tokens(f"A claim [@{key}; @gone] and {W.NEEDS}.", lib)
    assert [c["key"] for t in got for c in t.get("cite", [])] == [key]
    assert sum("needs" in t for t in got) == 2


def test_references_read_like_the_example_paper():
    s = Source(key="k", title="A Title", authors=["Daniele L. V. dos Santos", "Ann-Marie Lee"],
               year=2025, venue="Some Venue", url="https://x")
    assert L.reference(s)["who"] == "dos Santos, D. L. V. and Lee, A.-M. (2025). A Title. "


def test_names_stay_out_of_the_prompt_and_survive_a_rollback(draft):
    paper, lib = draft
    paper.set_front(authors="Zebulon Quux")
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    paper.roll_back(1)
    assert paper.front["authors"] == "Zebulon Quux"
    prompt = W.build_prompt(list(W.SLOTS), [TIPS], TIPS, lib.sources, {}, SETTINGS)
    assert "Quux" not in prompt and "Quux" in P.to_latex(paper, lib)


def test_latex_names_every_figure_it_ships(draft):
    paper, lib = draft
    paper.lock(BODY, ROUNDS, lib, SETTINGS)
    with zipfile.ZipFile(io.BytesIO(P.export_zip(paper, lib, [TIPS, BODY]))) as z:
        main, names = z.read("main.tex").decode(), set(z.namelist())
    figs = {n for n in names if n.startswith("figures/")}
    assert len(figs) == 2 and all(f"{{{n}}}" in main for n in figs)
    for env in ("table", "tabularx", "figure", "center", "tabular", "document"):
        assert main.count(f"\\begin{{{env}}}") == main.count(f"\\end{{{env}}}") > 0
