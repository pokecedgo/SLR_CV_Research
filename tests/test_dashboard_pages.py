"""Every dashboard page renders against the shipped results, and says true things."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


def _page(call: str) -> AppTest:
    """Run one page function on its own, outside the navigation bar."""
    script = (f"import sys\nsys.path[:0] = [{str(ROOT / 'app')!r}, {str(ROOT / 'src')!r}]\n"
              f"from pathlib import Path\nimport dashboard as d\n"
              f"d.{call}(Path({str(ROOT / 'results')!r}))\n")
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("call", ["tab_tradeoff", "tab_attacker", "tab_results",
                                  "tab_confusion"])
def test_page_renders_without_an_exception(call):
    at = _page(call)
    assert not at.exception, at.exception


def test_more_leakage_is_not_shown_as_an_improvement():
    strongest = next(m for m in _page("tab_attacker").metric if "Strongest" in m.label)
    assert strongest.delta.startswith("+")
    assert strongest.proto.color == strongest.proto.MetricColor.RED


def test_signer_matrices_are_not_labelled_as_signs():
    import dashboard

    assert dashboard.confusion_noun(
        "hands_only__signer_id_held_out_signs_fold1__bigru__s0") == "signer"
    assert dashboard.confusion_noun(
        "hands_only__leave_signers_out_fold1__bigru__s0") == "sign"


def test_tradeoff_page_offers_only_models_with_both_tasks():
    options = _page("tab_tradeoff").selectbox[0].options
    assert "bigru" in options
    assert not {"transformer", "bigru_large"} & set(options)


@pytest.mark.parametrize("call", ["tab_tradeoff", "tab_attacker", "tab_results",
                                  "tab_confusion"])
def test_page_opens_with_a_heading(call):
    assert _page(call).markdown[0].value.startswith("#### ")
