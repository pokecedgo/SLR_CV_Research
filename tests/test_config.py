"""Config loading: nested sections, strict key checking, split kwargs."""

from __future__ import annotations

import pytest

from spt.config import (
    Config,
    ConfigError,
    FeaturesCfg,
    Paths,
    SplitCfg,
    load_config,
)

REAL_CONFIGS = ["configs/default.yaml", "configs/smoke.yaml"]


@pytest.mark.parametrize("path", REAL_CONFIGS)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.seeds
    assert cfg.split_cfgs, "config defines no splits"
    assert cfg.model_cfgs, "config defines no models"


def test_nested_sections_are_dataclasses_not_dicts(tmp_path):
    """Regression: `from __future__ import annotations` makes Field.type a
    string, so a naive is_dataclass(f.type) check leaves nested sections as
    plain dicts and every `cfg.features.n_frames` access breaks."""
    p = tmp_path / "c.yaml"
    p.write_text(
        "seeds: [0]\n"
        "features:\n  n_frames: 48\n  impute: false\n"
        "paths:\n  data_root: /tmp/x\n"
    )
    cfg = load_config(p)
    assert isinstance(cfg.features, FeaturesCfg)
    assert isinstance(cfg.paths, Paths)
    assert cfg.features.n_frames == 48
    assert cfg.features.impute is False
    # Untouched fields keep their defaults.
    assert cfg.features.normalize is True


def test_defaults_apply_when_section_absent(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0]\n")
    cfg = load_config(p)
    assert cfg.features.n_frames == 32
    assert cfg.pose.estimator == "mediapipe_holistic"
    assert cfg.dataset.name == "lsa64"


def test_unknown_top_level_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0]\nsubsetz: all\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(p)


def test_unknown_nested_key_rejected(tmp_path):
    """A typo inside a section is the quiet way a result gets invalidated."""
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0]\nfeatures:\n  n_frame: 48\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(p)


def test_duplicate_seeds_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0, 1, 0]\n")
    with pytest.raises(ConfigError, match="duplicate seeds"):
        load_config(p)


def test_empty_seeds_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: []\n")
    with pytest.raises(ConfigError, match="at least one seed"):
        load_config(p)


def test_missing_file():
    with pytest.raises(ConfigError, match="config not found"):
        load_config("configs/does_not_exist.yaml")


# ------------------------------------------------------------------- subsets
def test_subset_names_all():
    cfg = Config()
    assert cfg.subset_names(["a", "b"]) == ["a", "b"]


def test_subset_names_explicit_list():
    cfg = Config(subsets=["b"])
    assert cfg.subset_names(["a", "b"]) == ["b"]


def test_subset_names_unknown_rejected():
    cfg = Config(subsets=["nope"])
    with pytest.raises(ConfigError, match="unknown subset"):
        cfg.subset_names(["a", "b"])


# --------------------------------------------------------------- split kwargs
def test_split_kwargs_per_kind():
    assert SplitCfg(kind="leave_signers_out", n_folds=4).builder_kwargs() == {
        "n_folds": 4, "n_val_signers": 1
    }
    k = SplitCfg(kind="held_out_repetitions").builder_kwargs()
    assert k["train_reps"] == (1, 2, 3) and k["test_reps"] == (5,)
    assert SplitCfg(kind="signer_id_held_out_signs").builder_kwargs() == {
        "n_test_signs": 13, "n_val_signs": 6, "n_folds": 1
    }
    assert SplitCfg(kind="signer_id_held_out_signs",
                    n_sign_folds=5).builder_kwargs()["n_folds"] == 5


def test_split_kwargs_unknown_kind():
    with pytest.raises(ConfigError, match="unknown split kind"):
        SplitCfg(kind="nope").builder_kwargs()


# ----------------------------------------------------------------- subsample
def test_subsample_inactive_by_default():
    assert Config().subsample.active is False


def test_subsample_active_when_set(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seeds: [0]\nsubsample:\n  signs: [1,2]\n")
    cfg = load_config(p)
    assert cfg.subsample.active
    assert cfg.subsample.signs == [1, 2]
    assert cfg.subsample.signers == []


def test_smoke_config_declares_explicit_field_order():
    """A subsampled corpus cannot support cardinality-based inference."""
    cfg = load_config("configs/smoke.yaml")
    assert cfg.subsample.active
    assert cfg.dataset.field_order != "auto", (
        "smoke config must pin field_order; inference needs the full 64/10/5 corpus"
    )


def test_paths_resolve_relative_to_repo():
    cfg = Config()
    assert cfg.paths.resolve("data_root").is_absolute()


def test_paths_resolve_keeps_absolute(tmp_path):
    cfg = Config(paths=Paths(data_root=str(tmp_path)))
    assert cfg.paths.resolve("data_root") == tmp_path
