"""A model's identity in the results is its label, not its architecture name.

Regression for the 2026-12-14 attack study. `configs/attack.yaml` trained a
second, larger BiGRU (hidden 384, 3 layers) under the same name as the main
grid's BiGRU (hidden 160, 2 layers). Because results were keyed by
architecture name alone:

  * `tradeoff_table` averaged the two models into one "bigru" row, silently
    shifting every main-grid signer-ID number;
  * `worst_case_attacker` saw three adversaries where four were trained;
  * the per-run confusion/verification files of one model overwrote the
    other's, because the file stem is built from the same name.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from spt.config import ConfigError, ModelCfg, load_config
from spt.runner import load_all_results


# ------------------------------------------------------------------ config
def test_model_id_defaults_to_architecture_name():
    assert ModelCfg(name="bigru").id == "bigru"


def test_model_label_overrides_id_but_not_architecture():
    m = ModelCfg(name="bigru", label="bigru_large", hidden=384)
    assert m.id == "bigru_large"
    assert m.name == "bigru"


def test_duplicate_model_ids_in_one_config_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "seeds: [0]\n"
        "models:\n"
        "  - {name: bigru, hidden: 160}\n"
        "  - {name: bigru, hidden: 384}\n"
    )
    with pytest.raises(ConfigError, match="bigru"):
        load_config(p)


def test_attack_config_labels_its_larger_bigru():
    """The attack BiGRU must not share an id with the main grid's BiGRU."""
    main_ids = {m.id for m in load_config("configs/default.yaml").model_cfgs}
    attack = load_config("configs/attack.yaml")
    big = [m for m in attack.model_cfgs if m.name == "bigru"]
    assert big and all(m.id not in main_ids for m in big)


# ------------------------------------------------------------------ loading
def _rows(tag, model, n_params, acc):
    return [{"tag": tag, "subset": "wrists_2", "split_name": "s", "seed": seed,
             "model": model, "task": "signer_id", "n_classes": 10,
             "n_parameters": n_params, "accuracy": acc} for seed in (0, 1)]


def test_load_refuses_two_architectures_under_one_name(tmp_path):
    pd.DataFrame(_rows("main", "bigru", 777_794, 0.34)).to_csv(
        tmp_path / "results.csv", index=False)
    pd.DataFrame(_rows("attack", "bigru", 7_105_954, 0.30)).to_csv(
        tmp_path / "results_attack.csv", index=False)
    with pytest.raises(ValueError, match="label"):
        load_all_results(tmp_path)


def test_load_merges_same_architecture_across_grids(tmp_path):
    """The intended merge -- e.g. signer-folds extending the main grid with
    more folds of the *same* model -- must keep working."""
    pd.DataFrame(_rows("main", "bigru", 777_794, 0.34)).to_csv(
        tmp_path / "results.csv", index=False)
    pd.DataFrame(_rows("folds", "bigru", 777_794, 0.35)).to_csv(
        tmp_path / "results_signerfolds.csv", index=False)
    assert len(load_all_results(tmp_path)) == 4


# ------------------------------------------------------------------ run info
def test_run_info_is_per_grid(tmp_path):
    """Every grid used to write the same `run_info.json`, so the report header
    described whichever grid ran last."""
    from spt.runner import load_run_infos

    for stem, tag in [("results", "main"), ("results_attack", "attack")]:
        (tmp_path / f"run_info_{stem}.json").write_text(
            json.dumps({"tag": tag, "n_runs": 1}))
    infos = load_run_infos(tmp_path)
    assert sorted(i["tag"] for i in infos) == ["attack", "main"]
