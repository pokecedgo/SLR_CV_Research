"""The dashboard's explanatory copy must stay honest and non-technical."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import explain  # noqa: E402


def test_every_tab_has_an_explainer():
    for key in ("watch", "results", "tradeoff", "confusion"):
        assert explain.TAB_HELP.get(key, "").strip(), key


def test_numbers_guide_says_which_direction_is_good():
    """A reader must never have to guess whether higher is better."""
    for name, _what, how in explain.NUMBERS_GUIDE:
        assert "better" in how.lower(), f"{name} does not say which way is good"


def test_attacker_copy_states_the_lower_bound_framing():
    text = explain.ATTACKER_EXPLAINER.lower()
    assert "at least" in text
    assert "worst case" in text


def test_deploy_warning_names_the_actual_risk():
    text = explain.DEPLOY_BUTTON_EXPLAINER.lower()
    assert "public" in text
    assert "don't use it" in text or "do not use it" in text
