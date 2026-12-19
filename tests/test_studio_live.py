"""A live round uses the same experiment, and reports progress and failure plainly."""

from __future__ import annotations

import pytest
import yaml

from spt.config import load_config
from spt.studio import live
from spt.studio.store import REPO_ROOT, load_settings, read_json, write_json

BASE = "configs/default.yaml"


def blank():
    return {"steps": {s: {"state": live.PENDING, "note": ""} for s in live.STEPS},
            "state": "running", "error": ""}


def test_full_round_changes_only_the_subset_and_where_it_saves():
    base = yaml.safe_load((REPO_ROOT / BASE).read_text())
    cfg = live.round_config(BASE, "hands_only", "full", "/tmp/x")
    for d in (base, cfg):
        for k in ("subsets", "tag"):
            d.pop(k, None)
        for k in ("results_dir", "results_name"):
            d["paths"].pop(k, None)
    assert cfg == base


def test_quick_round_keeps_model_training_and_split_rules():
    base = yaml.safe_load((REPO_ROOT / BASE).read_text())
    cfg = live.round_config(BASE, "hands_only", "quick", "/tmp/x")
    for k in ("models", "training", "features"):
        assert cfg.get(k) == base.get(k)
    assert len(cfg["seeds"]) == 1
    kinds = {s["kind"]: s for s in base["splits"]}
    for s in cfg["splits"]:
        assert s == kinds[s["kind"]] | {"first_fold_only": True}


def test_a_new_run_saves_outside_the_main_results(tmp_path):
    run = live.new_run("hands_only", "quick", "lsa64", load_settings(), tmp_path)
    assert run.parent == tmp_path / "rounds"
    assert load_config(run / "config.yaml").paths.resolve("results_dir") == run


def test_only_one_round_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "_alive", lambda pid: True)
    live.new_run("hands_only", "quick", "lsa64", load_settings(), tmp_path)
    with pytest.raises(live.RoundError, match="already running"):
        live.new_run("wrists_2", "quick", "lsa64", load_settings(), tmp_path)


def test_progress_follows_the_grid_output():
    s = blank()
    p = live.Progress(s, 1, 1)
    p.line("[1/2] fingertips_10/leave_signers_out_fold1/bigru/s0")
    assert s["steps"]["sign_model"]["state"] == live.ACTIVE
    assert s["steps"]["signer_model"]["state"] == live.PENDING
    p.line("    acc=0.932 (chance 0.016)")
    assert s["steps"]["sign_model"] == {"state": live.DONE, "note": "Right 93% of the time"}
    p.line("[2/2] fingertips_10/signer_id_held_out_signs_fold1/bigru/s0")
    p.line("    acc=0.195 (chance 0.100)")
    assert s["steps"]["signer_model"]["state"] == live.DONE


def test_failure_marks_the_step_that_was_running():
    s = blank()
    s["steps"]["sign_model"]["state"] = live.ACTIVE
    live.fail(s, "It broke.")
    assert s["steps"]["sign_model"] == {"state": live.FAILED, "note": "It broke."}
    assert s["state"] == "failed"


def test_errors_are_explained_without_jargon():
    assert "memory" in live.plain_error("RuntimeError: MPS backend out of memory")
    assert "log.txt" in live.plain_error("ValueError: shapes (3,) (4,)")


def test_a_round_whose_process_died_is_not_left_spinning(tmp_path):
    run = live.new_run("hands_only", "quick", "lsa64", load_settings(), tmp_path)
    write_json(run / "pid.json", {"pid": 2 ** 22 + 1})
    assert live.read_status(run)["state"] == "failed"


def test_missing_videos_stop_the_round_with_advice(tmp_path):
    run = live.new_run("hands_only", "quick", "lsa64", load_settings(), tmp_path)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["paths"]["metadata_csv"] = str(tmp_path / "none.csv")
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    s = live.execute(run)
    assert s["steps"]["videos"]["state"] == live.FAILED
    assert "make metadata" in s["error"]


def test_training_process_never_sees_the_api_key(tmp_path, monkeypatch):
    seen = {}

    class Fake:
        pid = 1

        def __init__(self, cmd, env=None, **k):
            seen.update(env)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setattr(live.subprocess, "Popen", Fake)
    run = live.new_run("hands_only", "quick", "lsa64", load_settings(), tmp_path)
    live.start(run)
    assert seen and not [k for k in seen if k.endswith("_API_KEY")]
    assert read_json(run / "pid.json", {})["pid"] == 1
