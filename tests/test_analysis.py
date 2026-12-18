"""Statistics: intervals, paired tests, power floors, worst-case attacker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spt.analysis import (
    attacker_sensitivity,
    bootstrap_ci,
    compare_subsets,
    paired_permutation_test,
    wilson_ci,
    worst_case_attacker,
)


# ------------------------------------------------------------------ intervals
def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    correct = (rng.random(500) < 0.7).astype(float)
    mean, lo, hi = bootstrap_ci(correct, n_boot=2000)
    assert lo < mean < hi
    assert 0.6 < mean < 0.8


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(1)
    widths = []
    for n in (50, 500, 5000):
        c = (rng.random(n) < 0.7).astype(float)
        _, lo, hi = bootstrap_ci(c, n_boot=2000, seed=2)
        widths.append(hi - lo)
    assert widths[0] > widths[1] > widths[2]


def test_bootstrap_ci_empty_is_nan():
    assert np.isnan(bootstrap_ci(np.array([]))[0])


def test_wilson_ci_stays_in_range_at_extremes():
    """The normal approximation goes out of [0,1] here; Wilson must not."""
    for k, n in [(0, 10), (10, 10), (1, 100), (99, 100)]:
        p, lo, hi = wilson_ci(k, n)
        assert 0.0 <= lo <= p <= hi <= 1.0, (k, n, lo, p, hi)


def test_wilson_ci_zero_trials():
    assert np.isnan(wilson_ci(0, 0)[0])


# --------------------------------------------------------------- paired tests
def test_paired_test_detects_a_real_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(0.5, 0.02, 20)
    diff, lo, hi, p = paired_permutation_test(base + 0.10, base)
    assert diff == pytest.approx(0.10, abs=0.01)
    assert p < 0.01
    assert lo > 0


def test_paired_test_finds_nothing_when_there_is_nothing():
    rng = np.random.default_rng(4)
    a = rng.normal(0.5, 0.05, 30)
    b = rng.normal(0.5, 0.05, 30)
    _, lo, hi, p = paired_permutation_test(a, b)
    assert p > 0.05
    assert lo <= 0 <= hi


def test_paired_test_p_never_zero():
    """The +1 correction keeps p strictly positive."""
    _, _, _, p = paired_permutation_test(np.ones(12), np.zeros(12), n_perm=500)
    assert p > 0


def test_paired_test_mismatched_shapes():
    assert np.isnan(paired_permutation_test(np.ones(3), np.ones(4))[0])


# ----------------------------------------------------------- the power floor
def _results(n_seeds: int, n_splits: int, diff: float = 0.3) -> pd.DataFrame:
    rows = []
    for split in range(n_splits):
        for seed in range(n_seeds):
            for subset, acc in (("A", 0.3 + diff), ("B", 0.3)):
                rows.append({
                    "subset": subset, "split_name": f"f{split}", "seed": seed,
                    "model": "m", "task": "signer_id", "accuracy": acc + seed * 1e-4,
                    "eer": 0.2, "top3": 0.9, "n_points": 10, "chance": 0.1,
                })
    return pd.DataFrame(rows)


def test_three_pairs_cannot_reach_significance():
    """A huge effect over 3 pairs must be reported as underpowered, not absent.

    This is the trap the study hit: one signer-ID split x 3 seeds gives 3
    paired runs, and a two-sided sign-flip test over 3 pairs has a p floor of
    ~0.25. Calling that "not significant" would imply no effect.
    """
    r = compare_subsets(_results(n_seeds=3, n_splits=1), "A", "B", task="signer_id")
    assert r.n_pairs == 3
    assert r.underpowered
    assert r.min_possible_p > 0.05
    assert r.ci_excludes_zero, "the interval should still show the effect"
    assert "UNDERPOWERED" in r.verdict
    assert not r.significant


def test_more_folds_restore_power():
    r = compare_subsets(_results(n_seeds=3, n_splits=5), "A", "B", task="signer_id")
    assert r.n_pairs == 15
    assert not r.underpowered
    assert r.min_possible_p < 0.05
    assert r.significant
    assert r.diff == pytest.approx(0.3, abs=0.01)


def test_compare_returns_none_without_enough_pairs():
    assert compare_subsets(_results(1, 1), "A", "B", task="signer_id") is None


# ------------------------------------------------------- worst-case attacker
def _multi_attacker() -> pd.DataFrame:
    rows = []
    for model, acc, eer in [("weak", 0.21, 0.47), ("strong", 0.91, 0.07),
                            ("mid", 0.60, 0.30)]:
        for seed in (0, 1):
            rows.append({
                "subset": "hands_only", "n_points": 42, "model": model,
                "task": "signer_id", "accuracy": acc, "eer": eer, "top3": 0.99,
            })
    return pd.DataFrame(rows)


def test_worst_case_takes_the_strongest_attacker():
    wc = worst_case_attacker(_multi_attacker())
    assert len(wc) == 1
    row = wc.iloc[0]
    assert row.worst_case_signer_acc == pytest.approx(0.91)
    assert row.worst_case_attacker == "strong"
    assert row.weakest_signer_acc == pytest.approx(0.21)
    assert row.weakest_attacker == "weak"
    assert row.attackers_tried == 3
    assert row.spread == pytest.approx(0.70)


def test_worst_case_reports_the_lowest_eer():
    """Best EER *for the attacker* is the minimum, not the mean."""
    wc = worst_case_attacker(_multi_attacker())
    assert wc.iloc[0].best_eer_for_attacker == pytest.approx(0.07)
    assert wc.iloc[0].eer_attacker == "strong"


def test_worst_case_never_averages_attackers_away():
    """Averaging would report 0.573 and badly understate the risk."""
    wc = worst_case_attacker(_multi_attacker())
    assert wc.iloc[0].worst_case_signer_acc > 0.9


def test_attacker_sensitivity_summary():
    s = attacker_sensitivity(_multi_attacker())
    assert s["subsets_with_multiple_attackers"] == 1
    assert s["max_spread"] == pytest.approx(0.70)
    assert s["mean_worst_case"] == pytest.approx(0.91)


def test_attacker_sensitivity_empty_with_one_model():
    single = _multi_attacker()
    single = single[single.model == "weak"]
    assert attacker_sensitivity(single) == {}


def test_worst_case_empty_without_identification_runs():
    df = pd.DataFrame([{"subset": "a", "n_points": 1, "model": "m",
                        "task": "sign_recognition", "accuracy": 0.5,
                        "eer": np.nan, "top3": 0.9}])
    assert worst_case_attacker(df).empty


def test_bootstrap_ci_is_deterministic_for_a_seed():
    c = np.array([1.0, 0.0] * 50)
    assert bootstrap_ci(c, n_boot=500, seed=11) == bootstrap_ci(c, n_boot=500, seed=11)


def test_worst_case_spread_is_zero_for_a_single_attacker():
    df = pd.DataFrame([{"subset": "a", "n_points": 5, "model": "only",
                        "task": "signer_id", "accuracy": 0.4, "eer": 0.3,
                        "top3": 0.8}])
    wc = worst_case_attacker(df)
    assert wc.iloc[0].spread == 0.0
    assert wc.iloc[0].attackers_tried == 1


def _paired_frame(n_folds, n_seeds, effect, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_folds):
        for s in range(n_seeds):
            base = 0.5 + rng.normal(0, 0.01)
            for sub, acc in (("a", base + effect), ("b", base)):
                rows.append({"task": "signer_id", "model": "m", "subset": sub,
                             "split_name": f"fold{f}", "seed": s, "accuracy": acc})
    return pd.DataFrame(rows)


def test_split_unit_counts_folds_not_seeds():
    """Seeds of one fold share every test clip, so they are not independent
    observations: 5 folds x 3 seeds is 5 pairs, not 15."""
    df = _paired_frame(n_folds=5, n_seeds=3, effect=0.1)
    per_run = compare_subsets(df, "a", "b", task="signer_id")
    per_split = compare_subsets(df, "a", "b", task="signer_id", unit="split")
    assert (per_run.n_pairs, per_split.n_pairs) == (15, 5)
    assert per_split.diff == pytest.approx(per_run.diff)


def test_split_unit_reports_when_there_are_too_few_folds():
    df = _paired_frame(n_folds=5, n_seeds=3, effect=0.1)
    assert compare_subsets(df, "a", "b", task="signer_id", unit="split").underpowered


def test_unknown_unit_is_rejected():
    df = _paired_frame(2, 2, 0.1)
    with pytest.raises(ValueError, match="unit"):
        compare_subsets(df, "a", "b", task="signer_id", unit="clip")
