"""Attackers are only comparable on the same splits and training clips.

The attack grid trains on 3-fold splits (~1800 clips), the other grids on
5-fold splits (2250). Comparing their means made the larger BiGRU look 0.09
worse than the main one; on identical splits the gap is 0.04, and the
transformer, which also looked worse, is level.
"""

from __future__ import annotations

import pandas as pd
import pytest

from spt.analysis import attacker_summary, matched_attackers


def _r(model, split, acc, *, subset="s", seed=0, n_train=1800, loss=0.3):
    return {"task": "signer_id", "model": model, "subset": subset,
            "split_name": split, "seed": seed, "n_train": n_train, "n_test": 1100,
            "n_classes": 10, "n_parameters": 1000, "epochs": 60,
            "accuracy": acc, "final_train_loss": loss}


def test_summary_shows_each_attackers_training_set_and_splits():
    df = pd.DataFrame([_r("small", "f1", .5, n_train=2250), _r("small", "f2", .7, n_train=2250),
                       _r("big", "f1", .4)])
    s = attacker_summary(df).set_index("model")
    assert s.loc["small", "n_train"] == 2250
    assert s.loc["small", "splits"] == 2
    assert s.loc["big", "n_train"] == 1800
    assert s.loc["small", "test_acc"] == pytest.approx(0.6)


def test_matching_keeps_only_runs_every_attacker_shares():
    df = pd.DataFrame([
        _r("small", "f1", .50), _r("small", "f2", .10), _r("small", "f1", .90, seed=1),
        _r("big", "f1", .46),
    ])
    m = matched_attackers(df).set_index("model")
    assert m.loc["small", "test_acc"] == pytest.approx(0.50)
    assert m.loc["big", "test_acc"] == pytest.approx(0.46)
    assert (m.runs == 1).all()


def test_a_shared_fold_name_with_different_training_clips_is_not_a_match():
    """Fold 1 of 3 and fold 1 of 5 have the same name and different signs."""
    df = pd.DataFrame([_r("small", "f1", .5, n_train=2250), _r("big", "f1", .4)])
    assert matched_attackers(df).empty


def test_sign_recognition_runs_are_ignored():
    row = _r("small", "f1", .5) | {"task": "sign_recognition"}
    assert attacker_summary(pd.DataFrame([row])).empty
