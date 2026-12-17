"""A privacy number from a model that never fitted is not a privacy number.

The original no-normalization ablation reported signer-ID *falling* by 0.119.
Its training loss on hand subsets was 2.0-2.2 against a chance-level 2.30:
the model had barely learned its own training set, so low test accuracy said
nothing about how much identity the inputs carried.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from spt.analysis import fit_quality


def _runs(loss, n_classes=10, task="signer_id", n=4):
    return pd.DataFrame({"task": [task] * n, "n_classes": [n_classes] * n,
                         "final_train_loss": [loss] * n})


def test_loss_is_reported_as_a_fraction_of_chance_level_loss():
    q = fit_quality(_runs(math.log(10) / 2))
    assert q["signer_id"]["loss_vs_chance"] == pytest.approx(0.5)


def test_a_model_near_chance_loss_is_flagged_as_not_fitted():
    assert not fit_quality(_runs(2.04))["signer_id"]["fitted"]


def test_a_model_well_below_chance_loss_counts_as_fitted():
    assert fit_quality(_runs(0.62))["signer_id"]["fitted"]


def test_tasks_are_judged_against_their_own_chance_level():
    df = pd.concat([_runs(0.62), _runs(2.0, n_classes=64, task="sign_recognition")])
    q = fit_quality(df)
    assert q["sign_recognition"]["loss_vs_chance"] == pytest.approx(2.0 / math.log(64))
    assert q["sign_recognition"]["fitted"]


def test_missing_loss_column_gives_no_verdict():
    df = _runs(1.0).drop(columns="final_train_loss")
    assert fit_quality(df) == {}
