"""Splits must not leak -- and the leakage detector must actually detect."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spt.splits import (
    LeakageError,
    Split,
    assert_no_leakage,
    build_splits,
    held_out_repetitions,
    leave_signers_out,
    signer_id_held_out_signs,
)

N_SIGNS, N_SIGNERS, N_REPS = 64, 10, 5


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    """LSA64-shaped metadata: 64 x 10 x 5 = 3200 rows."""
    rows = [
        {
            "clip_id": f"lsa64_s{s:03d}_p{p:03d}_r{r:03d}",
            "sign_id": s,
            "signer_id": p,
            "repetition": r,
        }
        for s in range(1, N_SIGNS + 1)
        for p in range(1, N_SIGNERS + 1)
        for r in range(1, N_REPS + 1)
    ]
    return pd.DataFrame(rows)


def test_fixture_shape(meta):
    assert len(meta) == N_SIGNS * N_SIGNERS * N_REPS == 3200


# --------------------------------------------------------- leave signers out
def test_leave_signers_out_partitions_cover_everything(meta):
    splits = build_splits(meta, "leave_signers_out", n_folds=5, seed=0)
    assert len(splits) == 5
    for s in splits:
        total = len(s.train) + len(s.val) + len(s.test)
        assert total == len(meta), "every clip must land in exactly one partition"


def test_leave_signers_out_test_signers_are_unseen(meta):
    for s in build_splits(meta, "leave_signers_out", n_folds=5, seed=0):
        train_signers = set(meta.iloc[s.train]["signer_id"])
        test_signers = set(meta.iloc[s.test]["signer_id"])
        val_signers = set(meta.iloc[s.val]["signer_id"])
        assert not (train_signers & test_signers)
        assert not (train_signers & val_signers)
        assert not (val_signers & test_signers)


def test_leave_signers_out_folds_tile_the_signers(meta):
    splits = build_splits(meta, "leave_signers_out", n_folds=5, seed=0)
    held_out = [frozenset(meta.iloc[s.test]["signer_id"]) for s in splits]
    union: set[int] = set()
    for h in held_out:
        assert not (union & h), "a signer is held out by two folds"
        union |= h
    assert union == set(range(1, N_SIGNERS + 1)), "some signer is never tested on"


def test_leave_signers_out_target_is_sign(meta):
    for s in build_splits(meta, "leave_signers_out", n_folds=5):
        assert s.target == "sign_id"


def test_leave_signers_out_all_signs_trainable(meta):
    """Every sign must appear in training, else test signs are unpredictable."""
    for s in build_splits(meta, "leave_signers_out", n_folds=5):
        assert set(meta.iloc[s.train]["sign_id"]) == set(range(1, N_SIGNS + 1))


def test_leave_signers_out_is_deterministic(meta):
    a = build_splits(meta, "leave_signers_out", n_folds=5, seed=7)
    b = build_splits(meta, "leave_signers_out", n_folds=5, seed=7)
    for x, y in zip(a, b):
        assert np.array_equal(x.test, y.test)


def test_leave_signers_out_seed_changes_assignment(meta):
    a = build_splits(meta, "leave_signers_out", n_folds=5, seed=1)
    b = build_splits(meta, "leave_signers_out", n_folds=5, seed=2)
    assert any(not np.array_equal(x.test, y.test) for x, y in zip(a, b))


# ------------------------------------------------------ held out repetitions
def test_held_out_repetitions_disjoint_reps(meta):
    (s,) = build_splits(
        meta, "held_out_repetitions", train_reps=(1, 2, 3), val_reps=(4,), test_reps=(5,)
    )
    assert set(meta.iloc[s.train]["repetition"]) == {1, 2, 3}
    assert set(meta.iloc[s.val]["repetition"]) == {4}
    assert set(meta.iloc[s.test]["repetition"]) == {5}
    assert len(s.train) == N_SIGNS * N_SIGNERS * 3


def test_held_out_repetitions_overlap_rejected(meta):
    with pytest.raises(ValueError, match="overlap"):
        held_out_repetitions(meta, train_reps=(1, 2, 3), val_reps=(3,), test_reps=(5,))


def test_held_out_repetitions_missing_rep_rejected(meta):
    with pytest.raises(ValueError, match="not present"):
        held_out_repetitions(meta, train_reps=(1, 2), val_reps=(4,), test_reps=(99,))


# ---------------------------------------------------- signer ID, unseen signs
def test_signer_id_split_holds_out_signs_not_signers(meta):
    (s,) = build_splits(meta, "signer_id_held_out_signs", n_test_signs=13, n_val_signs=6, seed=0)
    assert s.target == "signer_id"

    train_signs = set(meta.iloc[s.train]["sign_id"])
    test_signs = set(meta.iloc[s.test]["sign_id"])
    val_signs = set(meta.iloc[s.val]["sign_id"])
    assert not (train_signs & test_signs), "test signs leaked into training"
    assert not (train_signs & val_signs)
    assert not (val_signs & test_signs)
    assert len(test_signs) == 13

    # All signers must appear on both sides -- that is the point of this split.
    assert set(meta.iloc[s.train]["signer_id"]) == set(range(1, N_SIGNERS + 1))
    assert set(meta.iloc[s.test]["signer_id"]) == set(range(1, N_SIGNERS + 1))


def test_signer_id_split_too_many_test_signs_rejected(meta):
    with pytest.raises(ValueError, match="no training signs"):
        signer_id_held_out_signs(meta, n_test_signs=60, n_val_signs=10)


# ------------------------------------------------- the detector must detect
def test_detector_catches_overlapping_rows(meta):
    bad = Split(
        name="handmade", target="sign_id",
        train=np.arange(0, 100), val=np.arange(100, 150), test=np.arange(90, 140),
    )
    with pytest.raises(LeakageError, match="appear in both"):
        assert_no_leakage(meta, bad)


def test_detector_catches_duplicate_clip_ids():
    """Same clip at two different rows must be caught via clip_id."""
    df = pd.DataFrame([
        {"clip_id": "dup", "sign_id": 1, "signer_id": 1, "repetition": 1},
        {"clip_id": "dup", "sign_id": 1, "signer_id": 1, "repetition": 1},
        {"clip_id": "other", "sign_id": 1, "signer_id": 2, "repetition": 1},
    ])
    bad = Split(name="handmade", target="sign_id",
                train=np.array([0, 2]), val=np.array([]), test=np.array([1]))
    with pytest.raises(LeakageError, match="clip_id"):
        assert_no_leakage(df, bad)


def test_detector_catches_signer_overlap_in_leave_signers_out(meta):
    bad = Split(
        name="leave_signers_out_fold1", target="sign_id",
        train=np.where(meta["signer_id"].isin([1, 2, 3]))[0],
        val=np.array([], dtype=int),
        test=np.where(meta["signer_id"].isin([3, 4]))[0],
    )
    with pytest.raises(LeakageError):
        assert_no_leakage(meta, bad)


def test_detector_catches_unseen_test_class(meta):
    """A test class absent from training is unpredictable -- must be flagged."""
    train = np.where(meta["sign_id"] <= 60)[0]
    test = np.where(meta["sign_id"] > 60)[0]
    bad = Split(name="handmade", target="sign_id",
                train=train, val=np.array([], dtype=int), test=test)
    with pytest.raises(LeakageError, match="absent from"):
        assert_no_leakage(meta, bad)


def test_detector_catches_empty_test(meta):
    bad = Split(name="handmade", target="sign_id",
                train=np.arange(100), val=np.array([], dtype=int), test=np.array([], dtype=int))
    with pytest.raises(LeakageError, match="empty train or test"):
        assert_no_leakage(meta, bad)


def test_detector_catches_signer_missing_from_training_in_id_split(meta):
    """Signer-ID split where a test signer never trained -> unlearnable."""
    bad = Split(
        name="signer_id_held_out_signs", target="signer_id",
        train=np.where((meta["sign_id"] <= 50) & (meta["signer_id"] <= 9))[0],
        val=np.array([], dtype=int),
        test=np.where(meta["sign_id"] > 50)[0],
    )
    with pytest.raises(LeakageError):
        assert_no_leakage(meta, bad)


def test_unknown_split_kind(meta):
    with pytest.raises(ValueError, match="unknown split kind"):
        build_splits(meta, "no_such_split")


def test_split_sizes_and_subframe(meta):
    (s,) = build_splits(meta, "held_out_repetitions")
    assert sum(s.sizes.values()) == len(meta)
    assert len(s.subframe(meta, "test")) == s.sizes["test"]
