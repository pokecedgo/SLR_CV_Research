"""Every script that writes results records what produced them the same way."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from spt import __version__
from spt.runner import write_run_info


def test_run_info_names_the_config_version_and_runs(tmp_path):
    results = pd.DataFrame({"seed": [0, 2, 0], "device": ["cpu"] * 3})
    path = write_run_info(tmp_path, SimpleNamespace(tag="grid"), "results_x.csv",
                          results, config_file="configs/x.yaml", elapsed_seconds=90)
    info = json.loads(path.read_text())
    assert path.name == "run_info_results_x.json"
    assert info["config_file"] == "configs/x.yaml"
    assert (info["tag"], info["n_runs"], info["seeds"]) == ("grid", 3, [0, 2])
    assert info["elapsed_minutes"] == 1.5
    assert info["spt_version"] == __version__
    assert info["git_commit"]


def test_a_tag_can_override_the_config(tmp_path):
    results = pd.DataFrame({"seed": [0], "device": ["cpu"]})
    path = write_run_info(tmp_path, SimpleNamespace(tag="grid"), "r.csv", results,
                          config_file="c", elapsed_seconds=0, tag="other")
    assert json.loads(path.read_text())["tag"] == "other"
