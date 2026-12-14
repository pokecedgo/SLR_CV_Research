"""Train/val/test splits, and the leakage assertions that guard them.

Three split families, all swappable via config:

  leave_signers_out     sign recognition, k-fold by signer. No signer appears in
                        more than one of train/val/test, so test signers are
                        genuinely unseen people.

  held_out_repetitions  sign recognition, split by repetition index
                        (e.g. reps 1-3 train, 4 val, 5 test). Signers overlap by
                        design -- this is the easier, signer-dependent protocol.

  signer_id_held_out_signs
                        signer identification. All signers appear in training;
                        a disjoint set of SIGNS is held out for test, so the
                        model must identify the person from signs it never saw
                        them (or anyone) produce. This prevents the model from
                        "identifying" a signer by memorising sign-specific
                        idiosyncrasies of a clip it has effectively seen.

Every split carries `target` ("sign_id" or "signer_id") so the training loop
cannot accidentally pair a signer-ID split with a sign-ID head.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "Split", "LeakageError", "Target", "build_splits", "assert_no_leakage",
    "leave_signers_out", "held_out_repetitions", "signer_id_held_out_signs",
    "BUILDERS",
]

Target = Literal["sign_id", "signer_id"]


class LeakageError(AssertionError):
    """Raised when a split would leak information between partitions."""


@dataclass(frozen=True)
class Split:
    """Row-index partitions over a metadata DataFrame."""

    name: str
    target: Target
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    #: What is held out, for the results table (e.g. "signers 9,10").
    holdout_desc: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def subframe(self, df: pd.DataFrame, part: str) -> pd.DataFrame:
        return df.iloc[getattr(self, part)]


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def leave_signers_out(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    n_val_signers: int = 1,
    seed: int = 0,
) -> list[Split]:
    """k-fold over signers. Test signers are unseen; val signers also unseen."""
    signers = np.array(sorted(df["signer_id"].unique()))
    if n_folds < 2 or n_folds > len(signers):
        raise ValueError(f"n_folds must be in [2, {len(signers)}], got {n_folds}")

    rng = np.random.default_rng(seed)
    shuffled = signers.copy()
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, n_folds)

    splits: list[Split] = []
    for k, test_signers in enumerate(folds):
        remaining = np.array([s for s in shuffled if s not in set(test_signers)])
        if n_val_signers >= len(remaining):
            raise ValueError("n_val_signers leaves no signers for training")
        # Deterministic, fold-dependent choice of validation signers.
        val_signers = remaining[: n_val_signers] if n_val_signers > 0 else np.array([], dtype=signers.dtype)
        train_signers = np.array([s for s in remaining if s not in set(val_signers)])

        splits.append(
            Split(
                name=f"leave_signers_out_fold{k + 1}",
                target="sign_id",
                train=np.where(df["signer_id"].isin(train_signers))[0],
                val=np.where(df["signer_id"].isin(val_signers))[0],
                test=np.where(df["signer_id"].isin(test_signers))[0],
                holdout_desc="signers " + ",".join(str(s) for s in sorted(test_signers)),
                meta={
                    "fold": k + 1,
                    "n_folds": n_folds,
                    "train_signers": sorted(int(s) for s in train_signers),
                    "val_signers": sorted(int(s) for s in val_signers),
                    "test_signers": sorted(int(s) for s in test_signers),
                    "seed": seed,
                },
            )
        )
    return splits


def held_out_repetitions(
    df: pd.DataFrame,
    *,
    train_reps: Sequence[int] = (1, 2, 3),
    val_reps: Sequence[int] = (4,),
    test_reps: Sequence[int] = (5,),
) -> list[Split]:
    """Split by repetition index. Signer-dependent by construction."""
    train_reps, val_reps, test_reps = set(train_reps), set(val_reps), set(test_reps)
    overlap = (train_reps & val_reps) | (train_reps & test_reps) | (val_reps & test_reps)
    if overlap:
        raise ValueError(f"repetition sets overlap: {sorted(overlap)}")

    present = set(df["repetition"].unique())
    missing = (train_reps | val_reps | test_reps) - present
    if missing:
        raise ValueError(f"repetitions {sorted(missing)} not present in metadata")

    return [
        Split(
            name="held_out_repetitions",
            target="sign_id",
            train=np.where(df["repetition"].isin(train_reps))[0],
            val=np.where(df["repetition"].isin(val_reps))[0],
            test=np.where(df["repetition"].isin(test_reps))[0],
            holdout_desc="reps " + ",".join(str(r) for r in sorted(test_reps)),
            meta={
                "train_reps": sorted(train_reps),
                "val_reps": sorted(val_reps),
                "test_reps": sorted(test_reps),
            },
        )
    ]


def signer_id_held_out_signs(
    df: pd.DataFrame,
    *,
    n_test_signs: int = 13,
    n_val_signs: int = 6,
    n_folds: int = 1,
    seed: int = 0,
) -> list[Split]:
    """Signer identification with a disjoint held-out set of signs.

    `n_folds > 1` partitions the signs into k disjoint test folds, so every
    sign is held out exactly once. This matters for more than coverage: with a
    single split, three seeds give three paired observations, and a two-sided
    sign-flip permutation test over three pairs has a p-value floor of ~0.25 --
    it cannot return a significant result for any effect size. k folds x s seeds
    gives k*s paired runs and makes the comparison testable at all.
    """
    signs = np.array(sorted(df["sign_id"].unique()))
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if n_folds > len(signs):
        raise ValueError(f"n_folds {n_folds} exceeds the {len(signs)} available signs")

    rng = np.random.default_rng(seed)
    shuffled = signs.copy()
    rng.shuffle(shuffled)

    if n_folds == 1:
        if n_test_signs + n_val_signs >= len(signs):
            raise ValueError("test+val signs would leave no training signs")
        folds = [shuffled[:n_test_signs]]
    else:
        folds = np.array_split(shuffled, n_folds)

    splits: list[Split] = []
    for k, test_signs in enumerate(folds):
        remaining = np.array([s for s in shuffled if s not in set(test_signs)])
        n_val = min(n_val_signs, max(0, len(remaining) - 1))
        val_signs = remaining[:n_val]
        train_signs = remaining[n_val:]
        if len(train_signs) == 0:
            raise ValueError("no training signs left after test/val allocation")

        name = ("signer_id_held_out_signs" if n_folds == 1
                else f"signer_id_held_out_signs_fold{k + 1}")
        splits.append(
            Split(
                name=name,
                target="signer_id",
                train=np.where(df["sign_id"].isin(train_signs))[0],
                val=np.where(df["sign_id"].isin(val_signs))[0],
                test=np.where(df["sign_id"].isin(test_signs))[0],
                holdout_desc=f"{len(test_signs)} unseen signs",
                meta={
                    "fold": k + 1,
                    "n_folds": n_folds,
                    "train_signs": sorted(int(s) for s in train_signs),
                    "val_signs": sorted(int(s) for s in val_signs),
                    "test_signs": sorted(int(s) for s in test_signs),
                    "seed": seed,
                },
            )
        )
    return splits


BUILDERS = {
    "leave_signers_out": leave_signers_out,
    "held_out_repetitions": held_out_repetitions,
    "signer_id_held_out_signs": signer_id_held_out_signs,
}


def build_splits(df: pd.DataFrame, kind: str, **kwargs) -> list[Split]:
    if kind not in BUILDERS:
        raise ValueError(f"unknown split kind {kind!r}; available: {sorted(BUILDERS)}")
    splits = BUILDERS[kind](df, **kwargs)
    for s in splits:
        assert_no_leakage(df, s)
    return splits


# --------------------------------------------------------------------------
# Leakage assertions
# --------------------------------------------------------------------------
def assert_no_leakage(df: pd.DataFrame, split: Split) -> None:
    """Fail loudly if a split leaks between partitions.

    Checks applied to every split:
      1. row indices are disjoint across train/val/test
      2. clip_ids are disjoint (catches duplicate clips at different paths)
      3. train and test are both non-empty
      4. every test target class is represented in training

    Plus checks specific to the split family.
    """
    parts = {"train": split.train, "val": split.val, "test": split.test}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = np.intersect1d(parts[a], parts[b])
        if shared.size:
            raise LeakageError(
                f"{split.name}: {shared.size} row(s) appear in both {a} and {b}"
            )

    if "clip_id" in df.columns:
        ids = {p: set(df.iloc[idx]["clip_id"]) for p, idx in parts.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = ids[a] & ids[b]
            if shared:
                raise LeakageError(
                    f"{split.name}: {len(shared)} clip_id(s) in both {a} and {b}, "
                    f"e.g. {sorted(shared)[:3]}"
                )

    if len(split.train) == 0 or len(split.test) == 0:
        raise LeakageError(f"{split.name}: empty train or test partition {split.sizes}")

    train_classes = set(df.iloc[split.train][split.target].unique())
    test_classes = set(df.iloc[split.test][split.target].unique())
    unseen = test_classes - train_classes
    if unseen:
        raise LeakageError(
            f"{split.name}: test contains {split.target} values absent from "
            f"training: {sorted(unseen)[:10]} -- these could never be predicted"
        )

    if split.name.startswith("leave_signers_out"):
        _assert_disjoint_on(df, split, "signer_id")
    elif split.name == "held_out_repetitions":
        _assert_disjoint_on(df, split, "repetition")
    elif split.name.startswith("signer_id_held_out_signs"):
        # Signs must be disjoint; signers must NOT be (all signers in training).
        _assert_disjoint_on(df, split, "sign_id")
        train_signers = set(df.iloc[split.train]["signer_id"].unique())
        test_signers = set(df.iloc[split.test]["signer_id"].unique())
        if not test_signers <= train_signers:
            raise LeakageError(
                f"{split.name}: test signers {sorted(test_signers - train_signers)} "
                "are not in training; signer ID would be unlearnable"
            )


def _assert_disjoint_on(df: pd.DataFrame, split: Split, column: str) -> None:
    """Assert partitions share no value of `column`."""
    vals = {
        p: set(df.iloc[idx][column].unique())
        for p, idx in (("train", split.train), ("val", split.val), ("test", split.test))
        if len(idx)
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if a in vals and b in vals:
            shared = vals[a] & vals[b]
            if shared:
                raise LeakageError(
                    f"{split.name}: {column} values {sorted(shared)} appear in "
                    f"both {a} and {b}"
                )
