"""Train-fitted input standardization.

Exists so the normalization ablation can switch shoulder normalization off
without also changing the input scale (raw image coordinates vary ~5x less)
and without placing never-detected landmarks at the image corner. Both of
those made the original no-normalization model fail to fit, which is a
different finding from "normalization hides identity".
"""

from __future__ import annotations

import numpy as np
import pytest

from spt.features import Standardizer


def _data(seed=0, n=40, t=6, p=3, c=2):
    rng = np.random.default_rng(seed)
    x = (rng.normal(0.5, 0.05, (n, t, p, c))).astype(np.float32)
    observed = np.ones((n, p), dtype=bool)
    return x, observed


def test_train_data_becomes_zero_mean_unit_std_per_point_and_channel():
    x, obs = _data()
    z = Standardizer.fit(x, obs).transform(x, obs)
    assert np.allclose(z.mean(axis=(0, 1)), 0, atol=1e-5)
    assert np.allclose(z.std(axis=(0, 1)), 1, atol=1e-3)


def test_it_is_one_affine_map_so_between_clip_differences_survive():
    """Position and size must still separate signers after standardizing --
    that is the whole point of the ablation. A per-clip transform would erase
    them; a single global affine map cannot."""
    x, obs = _data()
    x[:20] += 0.1                      # "signer A stands further right"
    z = Standardizer.fit(x, obs).transform(x, obs)
    gap = z[:20].mean() - z[20:].mean()
    assert gap > 1.0


def test_never_observed_points_are_excluded_from_the_fit():
    x, obs = _data()
    x[:10, :, 0, :] = 0.0              # imputer's fill for "never seen"
    obs[:10, 0] = False
    s = Standardizer.fit(x, obs)
    assert s.mean[0, 0] == pytest.approx(0.5, abs=0.02)


def test_never_observed_points_map_to_the_training_mean():
    x, obs = _data()
    x[:10, :, 0, :] = 0.0
    obs[:10, 0] = False
    z = Standardizer.fit(x, obs).transform(x, obs)
    assert np.all(z[:10, :, 0, :] == 0.0)


def test_statistics_come_only_from_the_data_it_was_fitted_on():
    x_tr, obs_tr = _data(seed=0)
    x_te, obs_te = _data(seed=1)
    x_te += 3.0
    s = Standardizer.fit(x_tr, obs_tr)
    assert s.transform(x_te, obs_te).mean() > 10   # test shift is not absorbed


def test_constant_feature_does_not_divide_by_zero():
    x, obs = _data()
    x[..., 1] = 0.25
    z = Standardizer.fit(x, obs).transform(x, obs)
    assert np.isfinite(z).all()
    assert np.all(z[..., 1] == 0.0)


def test_shapes_are_checked():
    x, obs = _data()
    with pytest.raises(ValueError):
        Standardizer.fit(x, obs[:, :2])


def test_config_accepts_standardize_and_defaults_it_off(tmp_path):
    """Off by default, so every existing grid reproduces unchanged."""
    from spt.config import FeaturesCfg, load_config

    assert FeaturesCfg().standardize is False
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0]\nfeatures:\n  normalize: false\n  standardize: true\n")
    assert load_config(p).features.standardize is True
