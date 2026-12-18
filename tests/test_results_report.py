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


# ------------------------------------------------------------- observations
def _grid(signer, *, model="bigru", sign=0.93):
    """`signer` maps subset name -> signer-ID accuracy."""
    from spt.subsets import load_subsets

    defs, rows = load_subsets(), []
    for name, acc in signer.items():
        s = defs[name]
        kw = {"model": model, "n_face": s.region_counts.get("face", 0)}
        rows += _rows(name, s.n_points, "sign_recognition", "leave_signers_out",
                      "leave_signers_out_fold1", [sign], **kw)
        rows += _rows(name, s.n_points, "signer_id", "signer_id_held_out_signs",
                      "f1", [acc], **kw)
    return pd.DataFrame(rows)


def _observe(df, model="bigru"):
    agg = aggregate(df)
    R.RESULTS_FOR_OBS[:] = [df]
    return "\n".join(R.observations(R.build_table(agg, model)[1], agg, model))


def test_face_only_leakage_is_not_described_as_in_between():
    """dos_santos_118 has no body points; ResNet-18 still reads 91% from it."""
    text = _observe(_grid({"hands_only": .21, "body_hands_no_face": .77,
                           "dos_santos_118": .91}))
    assert "in between" not in text
    assert "not in the hands" not in text
    assert "0.910" in text


def test_hand_group_contains_only_hand_subsets():
    from spt.subsets import load_subsets

    defs = load_subsets()
    assert R.region_group(defs["hands_only"]) == "hands"
    assert R.region_group(defs["hands_plus_shoulders"]) == "hands"
    assert R.region_group(defs["dos_santos_118"]) == "face"
    assert R.region_group(defs["body_hands_no_face"]) == "body"
    assert R.region_group(defs["bh_plus_lips"]) == "body"


def test_attacker_gain_is_measured_from_the_models_own_number():
    """Not from the weakest attacker, which may be a third model entirely."""
    df = pd.concat([
        _grid({"hands_only": .20, "body_hands_no_face": .50}),
        _grid({"hands_only": .21, "body_hands_no_face": .80}, model="strong"),
        _grid({"hands_only": .05, "body_hands_no_face": .10}, model="weak"),
    ])
    text = _observe(df)
    assert "+0.010" in text and "+0.300" in text
    assert "+0.160" not in text and "+0.700" not in text


def test_recognition_cost_of_dropping_body_is_stated_not_assumed():
    assert "free privacy win" not in _observe(
        _grid({"hands_only": .21, "body_hands_no_face": .77}))


# ------------------------------------------------------ identity without motion
def _pose_runs(linear_body):
    acc = {"hands_only": (42, .19, .22), "body_hands_no_face": (62, linear_body, .51)}
    return pd.DataFrame([
        r for s, (n, lin, net) in acc.items()
        for model, a in ((R.LINEAR, lin), ("bigru", net))
        for r in _rows(s, n, "signer_id", "k", "f1", [a], model=model)])


def test_average_pose_beating_the_network_is_reported_as_a_network_limit():
    text = R.average_pose_section(_pose_runs(linear_body=.73))
    assert "1 of the 1 subsets" in text
    assert "must not be read as privacy" in text
    assert "camera angle" in text


def test_no_conclusion_is_drawn_when_average_pose_does_not_win():
    text = R.average_pose_section(_pose_runs(linear_body=.40))
    assert "0 of the 1 subsets" in text
    assert "must not be read as privacy" not in text


def test_section_is_left_out_without_the_linear_attacker():
    d = _pose_runs(.73)
    assert R.average_pose_section(d[d.model == "bigru"]) == ""
