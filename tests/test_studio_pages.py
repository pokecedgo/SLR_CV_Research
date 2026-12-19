"""Every studio page renders, every tooltip has a glossary entry, locking works."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from spt import layout  # noqa: E402
from spt.studio.glossary import load_glossary  # noqa: E402
from spt.studio.store import CONFIG_DIR, load_env, read_json  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


def page(call: str) -> AppTest:
    script = (f"import sys\nsys.path[:0] = [{str(ROOT / 'app')!r}, {str(ROOT / 'src')!r}]\n"
              f"from pathlib import Path\nimport studio.pages as s\nR = Path({str(ROOT / 'results')!r})\n"
              f"s.{call}\n")
    return AppTest.from_string(script, default_timeout=90).run()


@pytest.mark.parametrize("call", ["rounds_page(R)", "tradeoff_page(R)", "sources_page(R)",
                                  "paper_page(R)", "glossary_page()"])
def test_page_renders(state, no_network, call):
    at = page(call)
    assert not at.exception, at.exception
    assert next(m.value for m in at.markdown if "####" in m.value).startswith("#### ")


def test_lock_button_fills_the_paper(state, no_network):
    at = page("rounds_page(R)")
    at.selectbox(key="round_pick").set_value("lsa64:hands_only:bigru").run()
    next(b for b in at.button if b.label == "Lock in this round").click().run()
    assert not at.exception, at.exception
    draft = read_json(state / "paper" / "draft.json", {})
    assert draft["locked"] == ["lsa64:hands_only:bigru"] and draft["paragraphs"]
    assert "Unlock this round" in [b.label for b in at.button]
    at = page("paper_page(R)")
    assert not at.exception, at.exception


def test_glossary_entries_are_complete_and_short():
    for t in load_glossary().values():
        assert t.plain.endswith(".") and t.paper.endswith("."), t.key
        assert len(t.plain.split()) <= 40, t.key


def test_every_tooltip_used_in_the_app_is_in_the_glossary():
    import studio.components as c

    code = Path(c.__file__).read_text() + (ROOT / "app/studio/pages.py").read_text()
    keys = set(re.findall(r"\btip(?:_text)?\(\"(\w+)\"\)", code))
    assert keys and keys <= set(load_glossary())


def test_body_diagram_covers_every_keypoint_set():
    import studio.components as c

    n = len(c._body()["points"])
    assert n == layout.N_TOTAL + 1
    for name, s in load_subsets().items():
        kept = c.kept_points(name)
        assert len(kept) == s.n_points and max(kept) < n, name


def test_body_diagram_is_a_generic_figure():
    assert "not a real person" in read_json(CONFIG_DIR / "body_layout.json", {})["about"]


def test_env_file_only_supplies_the_two_known_keys(tmp_path, monkeypatch):
    import os

    for k in ("ANTHROPIC_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv(k, "")
    f = tmp_path / ".env"
    f.write_text("ANTHROPIC_API_KEY='abc'\nPATH=/evil\n")
    load_env(f)
    assert os.environ["ANTHROPIC_API_KEY"] == "abc" and os.environ["PATH"] != "/evil"


@pytest.mark.parametrize("path", ["research/", "results/rounds/", ".env"])
def test_private_files_are_ignored_by_git(path):
    assert path in (ROOT / ".gitignore").read_text().splitlines()
