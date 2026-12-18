"""One training run recorded by two grids must count once.

The main grid's single signer-ID split holds out the first 13 shuffled signs,
which is exactly fold 1 of the 5-fold signer-folds grid. With the same model
and seeds the two grids therefore trained the same 45 runs, and merging them
gave that fold double weight in every mean and inflated the pair count of
every signer-ID significance test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spt.runner import drop_repeated_runs, load_all_results
from spt.splits import signer_id_held_out_signs


def _run(tag, split, *, seed=0, loss=0.5123456789, acc=0.4, **kw):
    return {"tag": tag, "subset": "wrists_2", "split_name": split, "seed": seed,
            "model": "bigru", "task": "signer_id", "n_classes": 10,
            "n_parameters": 777_794, "n_train": 2250, "n_test": 650,
            "accuracy": acc, "final_train_loss": loss, **kw}


def test_the_single_split_is_fold_one_of_five():
    df = pd.DataFrame([(s, p, r) for s in range(1, 65) for p in range(1, 11)
                       for r in range(1, 6)],
                      columns=["sign_id", "signer_id", "repetition"])
    one = signer_id_held_out_signs(df)[0]
    fold1 = signer_id_held_out_signs(df, n_folds=5)[0]
    for part in ("train", "val", "test"):
        assert np.array_equal(getattr(one, part), getattr(fold1, part))


def test_a_run_recorded_by_two_grids_is_kept_once_under_its_fold_name():
    df = pd.DataFrame([_run("main", "signer_id_held_out_signs"),
                       _run("folds", "signer_id_held_out_signs_fold1")])
    out = drop_repeated_runs(df)
    assert out.split_name.tolist() == ["signer_id_held_out_signs_fold1"]


def test_different_runs_survive():
    df = pd.DataFrame([
        _run("main", "signer_id_held_out_signs"),
        _run("main", "signer_id_held_out_signs", seed=1),
        _run("folds", "signer_id_held_out_signs_fold2", loss=0.61, acc=0.4),
    ])
    assert len(drop_repeated_runs(df)) == 3


def test_repeats_inside_one_grid_are_left_for_the_caller_to_see():
    """Only a cross-grid repeat is explained by overlapping splits."""
    df = pd.DataFrame([_run("main", "a"), _run("main", "b")])
    assert len(drop_repeated_runs(df)) == 2


def test_loading_a_results_dir_applies_it(tmp_path):
    pd.DataFrame([_run("main", "signer_id_held_out_signs")]).to_csv(
        tmp_path / "results.csv", index=False)
    pd.DataFrame([_run("folds", "signer_id_held_out_signs_fold1")]).to_csv(
        tmp_path / "results_signerfolds.csv", index=False)
    assert len(load_all_results(tmp_path)) == 1
