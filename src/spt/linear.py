"""A linear attacker on each clip's average pose.

The neural attackers see 32 frames of motion. This one sees a single vector per
clip, the time-averaged position of every keypoint, and fits linear
discriminant analysis to it. It cannot use motion at all, so whatever identity
it recovers is in how the signer is built and how they hold themselves.

It is also a check on the neural attackers. Where a linear model on average
pose beats a network on the same keypoints, the network's score is a limit of
that network, not of the data.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import metrics as M
from .data import ClipCache, build_cache, make_label_encoder, subset_observed, subset_tensor
from .features import Standardizer
from .runner import RESULT_COLUMNS
from .splits import build_splits
from .subsets import load_subsets

__all__ = ["MODEL_ID", "average_pose", "fit_lda", "run_linear_attacker"]

MODEL_ID = "lda_average_pose"


def average_pose(x: np.ndarray, observed: np.ndarray, train: np.ndarray) -> np.ndarray:
    """(N, T, P, C) -> (N, P*C): z-scored coordinates averaged over time.

    Statistics come from the training clips only. A point never seen in a clip
    becomes 0, the training mean.
    """
    std = Standardizer.fit(x[train], observed[train])
    return std.transform(x, observed).mean(axis=1).reshape(len(x), -1).astype(np.float64)


def fit_lda(f: np.ndarray, y: np.ndarray):
    """LDA with Ledoit-Wolf shrinkage, needed when features outnumber clips."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Averaging over time shrinks jittery points, so rescale the averages too.
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return make_pipeline(StandardScaler(), lda).fit(f, y)


def run_linear_attacker(cfg, *, tag: str = "lsa64-linear", cache: ClipCache | None = None,
                        verbose: bool = True) -> pd.DataFrame:
    """Signer-ID rows in the grid's own schema, for every subset and split of `cfg`.

    LDA has no random initialisation, so there is one run per split (seed 0).
    """
    df = pd.read_csv(cfg.paths.resolve("metadata_csv"))
    cache = cache or build_cache(cfg, df, verbose=verbose)
    subsets = load_subsets()
    splits = [(s.kind, sp) for s in cfg.split_cfgs
              for sp in build_splits(df, s.kind, **s.builder_kwargs())
              if sp.target == "signer_id"]

    rows = []
    for name in cfg.subset_names(list(subsets)):
        subset = subsets[name]
        x = subset_tensor(cache, subset, use_velocity=False)
        observed = subset_observed(cache, subset)
        for kind, split in splits:
            mapping, y = make_label_encoder(df[split.target].to_numpy())
            n_classes = len(mapping)
            t0 = time.time()
            f = average_pose(x, observed, split.train)
            clf = fit_lda(f[split.train], y[split.train])
            train_seconds = time.time() - t0
            p_train = clf.predict_proba(f[split.train])[np.arange(len(split.train)),
                                                        y[split.train]]
            t0 = time.time()
            scores = clf.decision_function(f[split.test])
            y_test = y[split.test]
            rows.append({
                "tag": tag, "subset": subset.name, "n_points": subset.n_points,
                "n_face_points": subset.n_face,
                "region_counts": json.dumps(subset.region_counts),
                "split_kind": kind, "split_name": split.name,
                "holdout": split.holdout_desc, "target": split.target,
                "task": "signer_id", "model": MODEL_ID, "seed": 0,
                "accuracy": M.accuracy(scores, y_test),
                "macro_f1": M.macro_f1(scores, y_test),
                "top3": M.top_k_accuracy(scores, y_test, k=3),
                "eer": M.verification_eer(scores, y_test),
                "val_accuracy": M.accuracy(clf.decision_function(f[split.val]), y[split.val]),
                "chance": M.chance_level(n_classes), "n_classes": n_classes,
                "n_train": len(split.train), "n_val": len(split.val),
                "n_test": len(split.test),
                "n_parameters": n_classes * (f.shape[1] + 1),
                "train_seconds": round(train_seconds, 2),
                "eval_seconds": round(time.time() - t0, 2),
                "epochs": 1,
                "final_train_loss": float(-np.log(np.maximum(p_train, 1e-12)).mean()),
                "device": "cpu", "subset_source": subset.source,
            })
        if verbose:
            acc = np.mean([r["accuracy"] for r in rows if r["subset"] == name])
            print(f"[linear] {name:22s} signer-ID {acc:.3f}", flush=True)
    return pd.DataFrame(rows)[RESULT_COLUMNS]
