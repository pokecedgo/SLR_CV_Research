"""The linear attacker must find body-shape identity and nothing else."""

from __future__ import annotations

import numpy as np
import pytest

from spt.linear import average_pose, fit_lda

N_SIGNERS, PER_SIGNER, T, P = 5, 60, 8, 6


def _clips(build: float, rng):
    """Clips whose signer shows only as a small constant offset per point."""
    y = np.repeat(np.arange(N_SIGNERS), PER_SIGNER)
    shape = rng.normal(0, build, (N_SIGNERS, P, 3))
    sign = rng.normal(0, 0.2, (len(y), T, P, 3))
    layout = np.linspace(-50, 50, P)[None, None, :, None]   # large, shared
    return (layout + sign + shape[y][:, None]).astype(np.float32), y


def _accuracy(build):
    rng = np.random.default_rng(0)
    x, y = _clips(build, rng)
    order = rng.permutation(len(y))
    train, test = order[:200], order[200:]
    f = average_pose(x, np.ones((len(x), P), bool), train)
    return (fit_lda(f[train], y[train]).predict(f[test]) == y[test]).mean()


def test_finds_a_small_body_shape_difference():
    assert _accuracy(build=0.3) > 0.95


def test_is_at_chance_when_signers_do_not_differ():
    assert _accuracy(build=0.0) < 0.35          # chance is 0.2


def test_test_clips_do_not_shape_the_features():
    rng = np.random.default_rng(1)
    x, _ = _clips(0.3, rng)
    seen, train = np.ones((len(x), P), bool), np.arange(200)
    before = average_pose(x, seen, train)[train]
    x[200:] += 1000
    assert average_pose(x, seen, train)[train] == pytest.approx(before)


def test_a_point_never_seen_in_a_clip_becomes_the_training_mean():
    rng = np.random.default_rng(2)
    x, _ = _clips(0.3, rng)
    seen = np.ones((len(x), P), bool)
    seen[0, 2] = False
    f = average_pose(x, seen, np.arange(200)).reshape(len(x), P, 3)
    assert (f[0, 2] == 0).all() and (f[0, 1] != 0).any()
