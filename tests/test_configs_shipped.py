"""Every shipped config must load, and must not silently disagree with itself."""

from __future__ import annotations

from pathlib import Path

import pytest

from spt.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(
    p.name for p in (REPO_ROOT / "configs").glob("*.yaml")
    if p.name not in {"subsets.yaml", "face_regions.yaml", "lsa64_sign_labels.csv"}
)


def test_configs_exist():
    assert CONFIGS, "no experiment configs found"


@pytest.mark.parametrize("name", CONFIGS)
def test_config_loads(name):
    cfg = load_config(f"configs/{name}")
    assert cfg.split_cfgs, f"{name} defines no splits"
    assert cfg.model_cfgs, f"{name} defines no models"
    assert cfg.seeds


@pytest.mark.parametrize("name", CONFIGS)
def test_results_filenames_are_unique_per_directory(name):
    """Two configs writing the same file into one directory would overwrite."""
    cfg = load_config(f"configs/{name}")
    others = [load_config(f"configs/{n}") for n in CONFIGS if n != name]
    clashes = [
        n for n, o in zip([n for n in CONFIGS if n != name], others)
        if o.paths.results_dir == cfg.paths.results_dir
        and o.paths.results_name == cfg.paths.results_name
    ]
    assert not clashes, f"{name} shares a results file with {clashes}"


def _run_signature(cfg, model_cfg):
    """Everything that makes two runs of one model id different runs."""
    from dataclasses import asdict

    return (asdict(model_cfg), asdict(cfg.features), asdict(cfg.training))


def test_configs_sharing_a_results_dir_never_reuse_a_model_id_differently():
    """Per-run confusion and verification files are named
    <subset>__<split>__<model id>__s<seed>, so two configs writing into one
    results directory under the same model id overwrite each other's files
    unless they really are the same runs. That happened twice: the attack
    BiGRU over the signer-folds grid, and each ablation over the last."""
    seen: dict = {}
    clashes = []
    for name in CONFIGS:
        cfg = load_config(f"configs/{name}")
        out = str(cfg.paths.resolve("results_dir"))
        for m in cfg.model_cfgs:
            key = (out, m.id)
            sig = _run_signature(cfg, m)
            if key in seen and seen[key][1] != sig:
                clashes.append(f"{seen[key][0]} and {name} both write model "
                               f"{m.id!r} into {Path(out).name}/")
            seen.setdefault(key, (name, sig))
    assert not clashes, "give one of each pair a distinct `label`:\n" + "\n".join(clashes)
