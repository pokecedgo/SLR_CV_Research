"""The headline number must be computed, never asserted."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import explain  # noqa: E402


def _agg(rows):
    return pd.DataFrame(rows)


def test_headline_is_none_without_data():
    assert explain.compute_headline(pd.DataFrame()) is None


def test_headline_picks_the_smallest_good_enough_subset():
    rows = []
    for subset, pts, acc in [("tiny", 10, 0.94), ("mid", 50, 0.95), ("big", 500, 0.80)]:
        rows.append({"subset": subset, "n_points": pts, "model": "m",
                     "task": "sign_recognition", "split_kind": "leave_signers_out",
                     "accuracy_mean": acc, "accuracy_std": 0.01, "eer_mean": float("nan"),
                     "chance": 1 / 64, "top3_mean": 1.0})
        rows.append({"subset": subset, "n_points": pts, "model": "m",
                     "task": "signer_id", "split_kind": "signer_id_held_out_signs",
                     "accuracy_mean": 0.2, "accuracy_std": 0.01, "eer_mean": 0.45,
                     "chance": 0.1, "top3_mean": 1.0})
    h = explain.compute_headline(_agg(rows), model="m")
    # "mid" is best at 0.95, but "tiny" is within the 2-point margin and smaller.
    assert h.subset == "tiny"
    assert h.n_points == 10
    assert h.best_subset == "mid"


def test_headline_reduction_and_times_chance():
    rows = [
        {"subset": "a", "n_points": 54, "model": "m", "task": "sign_recognition",
         "split_kind": "leave_signers_out", "accuracy_mean": 0.9,
         "accuracy_std": 0.0, "eer_mean": float("nan"), "chance": 1 / 64, "top3_mean": 1.0},
        {"subset": "a", "n_points": 54, "model": "m", "task": "signer_id",
         "split_kind": "signer_id_held_out_signs", "accuracy_mean": 0.5,
         "accuracy_std": 0.0, "eer_mean": 0.3, "chance": 0.1, "top3_mean": 1.0},
    ]
    h = explain.compute_headline(_agg(rows), model="m")
    assert h.reduction_pct == pytest.approx(100 * (1 - 54 / 543), abs=0.1)
    assert h.times_chance == pytest.approx(5.0)
