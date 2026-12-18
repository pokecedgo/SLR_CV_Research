"""RESULTS.md must not say more than the numbers do."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_results_md as R  # noqa: E402
from spt.runner import aggregate, mean_and_spread  # noqa: E402


def _rows(subset, n_points, task, kind, split, accs, *, model="bigru", n_face=0):
    chance, n_classes = (0.1, 10) if task == "signer_id" else (1 / 64, 64)
    return [{"tag": "t", "subset": subset, "n_points": n_points,
             "n_face_points": n_face, "split_kind": kind, "split_name": split,
             "task": task, "target": "x", "model": model, "seed": i,
             "chance": chance, "n_classes": n_classes, "accuracy": a,
             "macro_f1": a, "top3": a, "eer": 0.5 - a / 2, "val_accuracy": a,
             "train_seconds": 1.0, "n_parameters": 10} for i, a in enumerate(accs)]


# ------------------------------------------------------------------ spread
def test_spread_is_across_splits_when_there_are_several():
    agg = aggregate(pd.DataFrame(
        _rows("s", 2, "signer_id", "k", "f1", [.40, .40, .40])
        + _rows("s", 2, "signer_id", "k", "f2", [.60, .60, .60])))
    mean, sd, unit = mean_and_spread(agg)
    assert (mean, unit) == (pytest.approx(0.5), "splits")
    assert sd == pytest.approx(np.std([.4, .6], ddof=1))


def test_spread_falls_back_to_seeds_for_a_single_split():
    agg = aggregate(pd.DataFrame(_rows("s", 2, "signer_id", "k", "f1", [.4, .5, .6])))
    mean, sd, unit = mean_and_spread(agg)
    assert (mean, sd, unit) == (pytest.approx(.5), pytest.approx(.1), "seeds")


def test_one_run_has_no_spread():
    agg = aggregate(pd.DataFrame(_rows("s", 2, "signer_id", "k", "f1", [.4])))
    assert np.isnan(mean_and_spread(agg)[1])
