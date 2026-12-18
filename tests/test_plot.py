"""Figures must describe the data they show."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_plot as P  # noqa: E402


def test_subtitle_counts_seeds_from_the_data():
    assert P._averaged_over(pd.DataFrame({"accuracy_count": [3, 3]})) == "Mean over 3 seeds"
    assert "no error bars" in P._averaged_over(pd.DataFrame({"accuracy_count": [1]}))
    assert "1-3" in P._averaged_over(pd.DataFrame({"accuracy_count": [1, 3]}))


def _agg(tasks):
    return pd.DataFrame([{
        "model": "m", "task": t, "split_kind": "leave_signers_out", "subset": "s",
        "n_points": 2, "accuracy_mean": .5, "accuracy_std": np.nan,
        "accuracy_count": 1, "chance": .1, "n_classes": 10} for t in tasks])


def test_no_tradeoff_figure_for_a_model_with_one_task(tmp_path):
    P.main_curve(_agg(["signer_id"]), "m", tmp_path / "curve")
    assert not list(tmp_path.iterdir())
    P.main_curve(_agg(["signer_id", "sign_recognition"]), "m", tmp_path / "curve")
    assert (tmp_path / "curve.png").exists()


def test_error_bars_mean_the_same_as_in_the_results_table():
    d = pd.DataFrame({"n_points": [2, 2], "accuracy_mean": [.4, .6],
                      "accuracy_std": [.001, .001]})
    assert np.isclose(P._by_points(d)["std"].iloc[0], np.std([.4, .6], ddof=1))
