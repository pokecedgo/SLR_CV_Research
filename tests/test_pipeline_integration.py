"""End-to-end integration over synthetic keypoints.

Builds a miniature corpus of fake .npz clips, then runs cache -> subset tensor
-> split -> train -> metrics -> results table. Catches wiring breaks between
modules that unit tests miss, without needing the real dataset.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from spt import layout  # noqa: E402
from spt.config import Config, ModelCfg, Paths, SplitCfg, TrainingCfg  # noqa: E402
from spt.data import build_cache, make_label_encoder, subset_tensor  # noqa: E402
from spt.runner import RESULT_COLUMNS, aggregate, run_grid, tradeoff_table  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402

N_SIGNS, N_SIGNERS, N_REPS = 4, 4, 3


@pytest.fixture(scope="module")
def mini_corpus(tmp_path_factory):
    """Synthetic clips where the sign drives a trajectory and the signer drives
    a fixed body offset -- so both tasks are learnable in principle."""
    root = tmp_path_factory.mktemp("mini")
    kp = root / "keypoints"
    kp.mkdir()
    rng = np.random.default_rng(0)

    rows = []
    for s in range(1, N_SIGNS + 1):
        for p in range(1, N_SIGNERS + 1):
            for r in range(1, N_REPS + 1):
                T = int(rng.integers(20, 30))
                coords = np.zeros((T, layout.N_TOTAL, 3), dtype=np.float32)
                t = np.linspace(0, 1, T)

                # Signer identity: a constant body scale/offset.
                coords[:, :, 0] = 0.5 + 0.02 * p
                coords[:, :, 1] = 0.5
                width = 0.18 + 0.01 * p
                coords[:, layout.LEFT_SHOULDER, 0] = 0.5 + width / 2
                coords[:, layout.RIGHT_SHOULDER, 0] = 0.5 - width / 2
                coords[:, layout.LEFT_SHOULDER, 1] = 0.5
                coords[:, layout.RIGHT_SHOULDER, 1] = 0.5

                # Sign identity: hand trajectory shape.
                hands = list(range(layout.LHAND_START, layout.LHAND_END)) + \
                    list(range(layout.RHAND_START, layout.RHAND_END))
                coords[:, hands, 0] += 0.1 * np.sin(2 * np.pi * s * t)[:, None]
                coords[:, hands, 1] += 0.1 * np.cos(2 * np.pi * s * t)[:, None]
                coords += rng.normal(0, 0.002, coords.shape).astype(np.float32)

                mask = np.ones((T, layout.N_TOTAL), dtype=bool)
                clip_id = f"mini_s{s:03d}_p{p:03d}_r{r:03d}"
                meta = {"clip_id": clip_id, "fps": 30.0, "n_frames": T,
                        "trim_start": 0, "trim_end": T}
                with (kp / f"{clip_id}.npz").open("wb") as fh:
                    np.savez_compressed(
                        fh, coords=coords, mask=mask,
                        visibility=np.ones((T, layout.N_TOTAL), dtype=np.float32),
                        meta=np.array(json.dumps(meta)),
                    )
                rows.append({"clip_id": clip_id, "path": f"{clip_id}.mp4",
                             "sign_id": s, "signer_id": p, "repetition": r,
                             "sign_label": f"sign{s}", "dataset": "mini"})

    df = pd.DataFrame(rows)
    meta_csv = root / "metadata.csv"
    df.to_csv(meta_csv, index=False)
    return root, df


def make_cfg(root, subsets, splits, models, seeds=(0,)):
    cfg = Config(
        seeds=list(seeds),
        subsets=subsets,
        paths=Paths(
            data_root=str(root),
            metadata_csv=str(root / "metadata.csv"),
            keypoints_dir=str(root / "keypoints"),
            results_dir=str(root / "results"),
        ),
        training=TrainingCfg(epochs=2, batch_size=8, lr=2e-3, warmup_epochs=0,
                             num_workers=0, device="cpu"),
        tag="integration",
    )
    cfg.features.n_frames = 12
    cfg.extraction.trim_idle = False
    cfg.split_cfgs = splits
    cfg.model_cfgs = models
    return cfg


# ------------------------------------------------------------------- cache
def test_cache_builds_and_round_trips(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(root, ["hands_only"], [], [])
    cache = build_cache(cfg, df, verbose=False)
    assert len(cache) == len(df)
    assert cache.coords.shape == (len(df), 12, layout.N_TOTAL, 3)
    assert np.isfinite(cache.coords).all(), "cache must contain no NaN"

    # Second build must hit the on-disk cache and return identical content.
    again = build_cache(cfg, df, verbose=False)
    assert np.array_equal(cache.coords, again.coords)
    assert again.clip_ids == cache.clip_ids


def test_cache_detects_missing_keypoints(mini_corpus, tmp_path):
    root, df = mini_corpus
    bad = df.copy()
    bad.loc[0, "clip_id"] = "mini_s999_p999_r999"
    cfg = make_cfg(root, ["hands_only"], [], [])
    with pytest.raises(FileNotFoundError, match="no extracted keypoints"):
        build_cache(cfg, bad, verbose=False)


# ----------------------------------------------------------- subset tensors
@pytest.mark.parametrize("name", ["wrists_2", "hands_only", "lab_68", "all_543"])
def test_subset_tensor_shapes(mini_corpus, name):
    root, df = mini_corpus
    cfg = make_cfg(root, [name], [], [])
    cache = build_cache(cfg, df, verbose=False)
    sub = load_subsets()[name]

    x = subset_tensor(cache, sub, use_velocity=True)
    assert x.shape == (len(df), 12, sub.n_points, 6)
    assert np.isfinite(x).all()

    x3 = subset_tensor(cache, sub, use_velocity=False)
    assert x3.shape == (len(df), 12, sub.n_points, 3)


def test_velocity_is_frame_difference(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(root, ["hands_only"], [], [])
    cache = build_cache(cfg, df, verbose=False)
    sub = load_subsets()["hands_only"]
    x = subset_tensor(cache, sub, use_velocity=True)
    pos, vel = x[..., :3], x[..., 3:]
    assert np.allclose(vel[:, 1:], np.diff(pos, axis=1), atol=1e-5)
    assert np.allclose(vel[:, 0], 0.0), "first frame has no previous frame"


def test_label_encoder_is_contiguous():
    mapping, enc = make_label_encoder(np.array([5, 9, 5, 2]))
    assert sorted(mapping.values()) == [0, 1, 2]
    assert enc.tolist() == [1, 2, 1, 0]


# -------------------------------------------------------------- full grid
def test_grid_runs_and_produces_expected_columns(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(
        root,
        ["wrists_2", "hands_only"],
        [SplitCfg(kind="leave_signers_out", n_folds=2, n_val_signers=0),
         SplitCfg(kind="signer_id_held_out_signs", n_test_signs=1, n_val_signs=1)],
        [ModelCfg(name="bigru", hidden=24, layers=1, dropout=0.1)],
        seeds=(0,),
    )
    results = run_grid(cfg, verbose=False)

    # 2 subsets x (2 LSO folds + 1 signer split) x 1 model x 1 seed
    assert len(results) == 2 * 3 * 1 * 1
    assert list(results.columns) == RESULT_COLUMNS
    assert results.accuracy.between(0, 1).all()
    assert results.n_points.tolist().count(2) == 3
    assert set(results.task) == {"sign_recognition", "signer_id"}

    # EER only defined for the identification task.
    ident = results[results.task == "signer_id"]
    sign = results[results.task == "sign_recognition"]
    assert ident.eer.notna().all()
    assert sign.eer.isna().all()
    # np.allclose, not `Series == approx`: the latter collapses to a single
    # bool instead of broadcasting, so it would pass vacuously.
    assert np.allclose(ident.chance, 1 / N_SIGNERS)
    assert np.allclose(sign.chance, 1 / N_SIGNS)


def test_grid_is_reproducible_across_identical_runs(mini_corpus):
    root, df = mini_corpus
    def once():
        cfg = make_cfg(
            root, ["hands_only"],
            [SplitCfg(kind="held_out_repetitions", train_reps=(1,), val_reps=(2,),
                      test_reps=(3,))],
            [ModelCfg(name="bigru", hidden=24, layers=1, dropout=0.0)],
            seeds=(7,),
        )
        return run_grid(cfg, verbose=False).accuracy.iloc[0]

    assert once() == pytest.approx(once(), abs=1e-6), (
        "same seed must give the same accuracy"
    )


def test_aggregate_and_tradeoff_table(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(
        root, ["wrists_2", "hands_only"],
        [SplitCfg(kind="leave_signers_out", n_folds=2, n_val_signers=0),
         SplitCfg(kind="signer_id_held_out_signs", n_test_signs=1, n_val_signs=1)],
        [ModelCfg(name="bigru", hidden=24, layers=1, dropout=0.1)],
        seeds=(0, 1),
    )
    results = run_grid(cfg, verbose=False)

    agg = aggregate(results)
    assert (agg.accuracy_count >= 1).all()
    assert agg.accuracy_mean.between(0, 1).all()

    t = tradeoff_table(results)
    assert {"subset", "model", "n_points", "signer_acc"} <= set(t.columns)
    assert len(t) == 2
    assert t.n_points.tolist() == [2, 42]


def test_confusion_matrices_written(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(
        root, ["hands_only"],
        [SplitCfg(kind="held_out_repetitions", train_reps=(1, 2), val_reps=(),
                  test_reps=(3,))],
        [ModelCfg(name="bigru", hidden=24, layers=1, dropout=0.1)],
        seeds=(0,),
    )
    run_grid(cfg, verbose=False)
    conf = list((root / "results" / "confusion").glob("*.npy"))
    assert conf, "no confusion matrices written"
    cm = np.load(conf[0])
    assert cm.shape == (N_SIGNS, N_SIGNS)
    assert cm.sum() > 0


def test_clip_cache_reports_its_shape(mini_corpus):
    root, df = mini_corpus
    cfg = make_cfg(root, ["hands_only"], [], [])
    cache = build_cache(cfg, df, verbose=False)
    assert len(cache) == cache.coords.shape[0]
    assert cache.n_frames == cache.coords.shape[1]


def test_label_encoder_handles_non_contiguous_ids():
    mapping, enc = make_label_encoder(np.array([7, 7, 42, 3]))
    assert sorted(mapping) == [3, 7, 42]
    assert enc.tolist() == [1, 1, 2, 0]


def test_subset_observed_marks_points_seen_at_least_once(mini_corpus):
    from spt.data import subset_observed

    root, df = mini_corpus
    cfg = make_cfg(root, ["hands_only"], [], [])
    cache = build_cache(cfg, df, verbose=False)
    subsets = dict(load_subsets())
    obs = subset_observed(cache, subsets["hands_only"])
    assert obs.shape == (len(df), subsets["hands_only"].n_points)
    assert obs.all()  # the synthetic corpus observes every point


def test_grid_runs_with_standardized_inputs(mini_corpus, monkeypatch):
    import spt.runner as runner
    from spt.features import Standardizer

    fitted = []

    class Spy(Standardizer):
        @classmethod
        def fit(cls, x, observed):
            fitted.append(len(x))
            return Standardizer.fit.__func__(cls, x, observed)

    monkeypatch.setattr(runner, "Standardizer", Spy)
    root, df = mini_corpus
    cfg = make_cfg(
        root, ["hands_only"],
        [SplitCfg(kind="signer_id_held_out_signs", n_test_signs=1, n_val_signs=1)],
        [ModelCfg(name="bigru", hidden=24, layers=1, dropout=0.1)],
    )
    cfg.features.normalize = False
    cfg.features.standardize = True
    results = run_grid(cfg, verbose=False)
    assert len(results) == 1
    assert results.accuracy.between(0, 1).all()
    assert np.isfinite(results.final_train_loss).all()
    # Fitted once, on the training clips alone.
    assert fitted == [int(results.n_train.iloc[0])]
