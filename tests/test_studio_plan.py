"""The round guide: check marks follow finished rounds, never the scores."""

from __future__ import annotations

from dataclasses import replace

from spt.studio.plan import advice, kinds, next_step
from spt.studio.rounds import load_rounds
from spt.studio.store import REPO_ROOT, load_settings
from spt.subsets import load_subsets

SETTINGS = load_settings()
ROUNDS = [r for r in load_rounds(REPO_ROOT / "results", SETTINGS)
          if r.model == "bigru" and not r.quick]
CORE = SETTINGS["plan"]["suggested"]


def of(subset, rounds=ROUNDS, locked=()):
    return next(k for k in kinds(rounds, list(locked), SETTINGS) if k.subset == subset)


def test_every_keypoint_set_is_listed_and_described():
    every = kinds([], [], SETTINGS)
    assert {k.subset for k in every} == set(load_subsets())
    assert all(k.about.endswith(".") for k in every)
    assert [k.subset for k in every if k.core] == CORE


def test_quick_checks_never_earn_a_check_mark():
    r = replace(next(r for r in ROUNDS if r.subset == "wrists_2"), quick=True)
    k = of("wrists_2", [r, r, r])
    assert (k.full, k.quick, k.enough) == (0, 3, False)


def test_steps_go_run_then_lock_then_done():
    step = next_step(kinds([], [], SETTINGS), SETTINGS)
    assert (step.action, step.kind.subset) == ("run", CORE[0])
    step = next_step(kinds(ROUNDS, [], SETTINGS), SETTINGS)
    assert (step.action, step.kind.subset) == ("lock", CORE[0])
    ids = {r.subset: r.id for r in ROUNDS}
    step = next_step(kinds(ROUNDS, [ids[CORE[0]]], SETTINGS), SETTINGS)
    assert step.kind.subset == CORE[1] and step.kind.round_id == ids[CORE[1]]
    assert next_step(kinds(ROUNDS, [ids[c] for c in CORE], SETTINGS), SETTINGS).action == "done"


def test_the_advice_does_not_depend_on_the_score():
    good = next(r for r in ROUNDS if r.subset == "fingertips_10")
    bad = replace(good, sign_acc=.02, signer_acc=.99, strongest_acc=.99)
    a, b = of("fingertips_10", [good]), of("fingertips_10", [bad])
    assert (a.state, advice(a)) == (b.state, advice(b))


def test_a_repeat_really_does_use_the_same_random_starts():
    """The guide tells the user so; if this changes, so must the advice."""
    from spt.studio.live import round_config

    base = SETTINGS["rounds"]["base_configs"]["lsa64"]
    one, two = (round_config(base, "wrists_2", "full", "x")["seeds"] for _ in range(2))
    assert one == two and len(one) == 3
