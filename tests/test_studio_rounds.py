"""Rounds repeat the study's own numbers, and describe them honestly."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from spt.studio import rounds as R
from spt.studio.store import load_settings

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = load_settings()
ALL = R.load_rounds(ROOT / "results", SETTINGS)
MAIN = [r for r in ALL if r.model == "bigru" and not r.quick and "/" not in r.id]


def get(subset):
    return next(r for r in MAIN if r.subset == subset)


def test_numbers_match_the_report_tables():
    from spt.runner import load_all_results, tradeoff_table

    t = tradeoff_table(load_all_results(ROOT / "results"))
    t = t[t.model == "bigru"].set_index("subset")
    assert len(MAIN) == 15
    for r in MAIN:
        assert r.sign_acc == pytest.approx(t.loc[r.subset, "sign_acc__leave_signers_out"])
        assert r.signer_acc == pytest.approx(t.loc[r.subset, "signer_acc"])


def test_strongest_attacker_is_never_weaker_than_the_rounds_own():
    assert all(r.strongest_acc >= r.signer_acc - 1e-9 for r in MAIN)


def test_light_colours_follow_the_config_file():
    r = get("fingertips_10")
    assert R.verdict(r, SETTINGS).colour == "green"
    assert R.verdict(get("all_543"), SETTINGS).colour == "red"
    assert R.verdict(get("wrists_2"), SETTINGS).colour == "yellow"
    strict = SETTINGS | {"traffic_light": SETTINGS["traffic_light"] | {"signer_near_chance": .01}}
    assert R.verdict(r, strict).colour == "yellow"


def test_a_weak_model_cannot_turn_the_light_green():
    r = replace(get("fingertips_10"), strongest_acc=.8)
    assert R.verdict(r, SETTINGS).colour == "red"


def test_rule_text_states_the_cut_offs_used():
    rule = R.verdict(get("hands_only"), SETTINGS).rule
    assert "90%" in rule and "46%" in rule and "settings.yaml" in rule


def test_sentence_uses_the_real_numbers_and_chance():
    r = get("hands_only")
    s = R.sentence(r)
    for part in (str(r.n_points), R.pct(r.sign_acc), R.pct(r.signer_acc), "random guessing = 10%"):
        assert part in s
    assert "but only" in s
    assert "but only" not in R.sentence(get("all_543"))


def test_compare_gives_points_and_the_first_round_has_nothing_to_compare():
    first = min(MAIN, key=lambda r: r.order)
    assert R.compare(first, R.previous_round(first, MAIN)) is None
    r = MAIN[3]
    c = R.compare(r, R.previous_round(r, MAIN))
    assert c["sign"] == pytest.approx(100 * (r.sign_acc - MAIN[2].sign_acc))


def test_normalised_score_is_zero_at_chance_and_one_when_perfect():
    assert R.normalise(.1, .1) == 0 and R.normalise(1, .1) == 1


@pytest.mark.parametrize("r", MAIN, ids=lambda r: r.subset)
def test_every_round_says_why_it_matters(r):
    assert R.why_it_matters(r, MAIN, SETTINGS).endswith(".")


def test_an_app_round_stays_out_of_the_main_results(tmp_path):
    """A quick check is a round of its own, marked quick, and changes nothing else."""
    import json

    d = pd.read_csv(ROOT / "results" / "results.csv")
    d.to_csv(tmp_path / "results.csv", index=False)
    before = R.load_rounds(tmp_path, SETTINGS)
    run = tmp_path / "rounds" / "x-fingertips_10-quick"
    run.mkdir(parents=True)
    few = d[(d.subset == "fingertips_10") & (d.seed == 0)
            & d.split_name.isin(["leave_signers_out_fold1", "signer_id_held_out_signs"])]
    few.to_csv(run / "results.csv", index=False)
    (run / "status.json").write_text(json.dumps({
        "run_id": run.name, "dataset": "lsa64", "subset": "fingertips_10", "preset": "quick",
        "state": "done", "finished": "2026-01-01T00:00:00"}))
    after = R.load_rounds(tmp_path, SETTINGS)
    assert after[:len(before)] == before
    assert after[-1].quick and after[-1].id.startswith(run.name)
