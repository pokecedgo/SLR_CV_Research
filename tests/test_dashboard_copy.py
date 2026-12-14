"""The dashboard's explanatory copy must stay honest and non-technical."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import explain  # noqa: E402


def test_every_tab_has_an_explainer():
    for key in ("watch", "results", "tradeoff", "confusion"):
        assert explain.TAB_HELP.get(key, "").strip(), key


# Keypoint count is deliberately absent: it is the independent variable and has
# no good direction, which the copy must say rather than imply.
DIRECTIONAL_METRICS = {"Sign accuracy", "Signer-ID accuracy", "Equal error rate (EER)"}


def test_numbers_guide_says_which_direction_is_good():
    """A reader must never have to guess whether higher is better."""
    seen = set()
    for name, _what, how in explain.NUMBERS_GUIDE:
        seen.add(name)
        if name in DIRECTIONAL_METRICS:
            assert "better" in how.lower(), f"{name} does not say which way is good"
    assert DIRECTIONAL_METRICS <= seen, f"missing metrics: {DIRECTIONAL_METRICS - seen}"


def test_keypoint_count_is_not_framed_as_good_or_bad():
    entry = next(e for e in explain.NUMBERS_GUIDE if e[0] == "Keypoints")
    assert "no better direction" in entry[2].lower()


def test_attacker_copy_states_the_lower_bound_framing():
    text = explain.ATTACKER_EXPLAINER.lower()
    assert "at least" in text
    assert "worst case" in text


def test_deploy_warning_names_the_actual_risk():
    text = explain.DEPLOY_BUTTON_EXPLAINER.lower()
    assert "public" in text
    assert "don't use it" in text or "do not use it" in text
