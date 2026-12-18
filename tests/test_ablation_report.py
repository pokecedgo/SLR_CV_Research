"""ABLATIONS.md must draw the conclusion its numbers support."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_ablations import interpret  # noqa: E402

NONORM = "No shoulder normalization, standardized inputs"


def _row(label, d_signer, *, d_sign=0.0, fitted=True):
    return {"ablation": label, "d_signer": d_signer, "d_sign": d_sign,
            "signer_fitted": fitted, "control_fitted": True, "signer_fit": .76}


def test_an_unfitted_model_supports_no_conclusion():
    assert "not interpretable" in interpret(_row(NONORM, -.119, fitted=False))


def test_a_small_normalization_effect_is_not_an_artefact():
    assert "not an artefact" in interpret(_row(NONORM, -.010))


def test_a_rise_from_standardizing_means_the_network_understated_leakage():
    assert "understate what leaks" in interpret(_row("Standardized inputs", .203))


def test_no_rise_from_standardizing_is_reported_as_none():
    assert "not holding" in interpret(_row("Standardized inputs", .003))
