"""YAML-driven configuration.

Every knob the study varies -- dataset paths, keypoint subsets, split type,
model, seeds -- lives in a config file, so a run is reproducible from
`configs/<name>.yaml` plus a commit hash. Unknown keys are rejected rather
than silently ignored, which is the usual way a typo'd config quietly
invalidates a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    pass


def _build(cls, data: Any, where: str):
    """Recursively instantiate nested dataclasses, rejecting unknown keys.

    Field types are read via get_type_hints rather than `Field.type`: this
    module uses `from __future__ import annotations`, so `Field.type` is the
    annotation *string* ("Paths"), and testing it with is_dataclass would
    silently never match -- leaving every nested section as a plain dict.
    """
    if not is_dataclass(cls):
        return data
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")

    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {sorted(unknown)}; valid keys are {sorted(known)}"
        )

    hints = get_type_hints(cls)
    kwargs = {}
    for name in known:
        if name not in data:
            continue
        hint = hints.get(name)
        if is_dataclass(hint):
            kwargs[name] = _build(hint, data[name], f"{where}.{name}")
        else:
            kwargs[name] = data[name]
    return cls(**kwargs)


# --------------------------------------------------------------------- sections
@dataclass
class Paths:
    data_root: str = "data/raw/lsa64"
    metadata_csv: str = "data/metadata.csv"
    keypoints_dir: str = "data/keypoints"
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"
    #: Filename within results_dir. Separate configs (e.g. the fast model's full
    #: grid and the ResNet baseline's reduced grid) write different files into
    #: the same directory; plotting and RESULTS.md concatenate every
    #: `results*.csv` found there, so the two grids merge into one figure.
    results_name: str = "results.csv"

    def resolve(self, name: str) -> Path:
        p = Path(getattr(self, name))
        return p if p.is_absolute() else REPO_ROOT / p


@dataclass
class DatasetCfg:
    name: str = "lsa64"
    #: "auto" infers the filename field order from inventory cardinalities.
    field_order: str = "auto"
    sign_labels_csv: str = "configs/lsa64_sign_labels.csv"


@dataclass
class PoseCfg:
    estimator: str = "mediapipe_holistic"
    min_detection_confidence: float = 0.4
    min_tracking_confidence: float = 0.4
    model_complexity: int = 1


@dataclass
class ExtractionCfg:
    workers: int = 6
    #: Store coords as float16 to halve disk (coords are normalized, ~1e-3 precision).
    dtype: str = "float16"
    trim_idle: bool = True
    overwrite: bool = False


@dataclass
class FeaturesCfg:
    n_frames: int = 32
    normalize: bool = True
    impute: bool = True
    #: Append per-frame deltas to the coordinate channels.
    use_velocity: bool = True
    #: Z-score each (point, channel) with statistics from the training split
    #: only (spt.features.Standardizer). Off by default so existing grids
    #: reproduce. Used by the standardized normalization ablation, where
    #: turning normalization off must not also change the input scale.
    standardize: bool = False


@dataclass
class SplitCfg:
    kind: str = "leave_signers_out"
    n_folds: int = 5
    n_val_signers: int = 1
    train_reps: tuple = (1, 2, 3)
    val_reps: tuple = (4,)
    test_reps: tuple = (5,)
    n_test_signs: int = 13
    n_val_signs: int = 6
    #: k-fold over signs for the signer-ID split (1 = single partition).
    n_sign_folds: int = 1
    #: Use only the first fold (fast iteration / smoke tests).
    first_fold_only: bool = False

    def builder_kwargs(self) -> dict:
        if self.kind == "leave_signers_out":
            return {"n_folds": self.n_folds, "n_val_signers": self.n_val_signers}
        if self.kind == "held_out_repetitions":
            return {
                "train_reps": tuple(self.train_reps),
                "val_reps": tuple(self.val_reps),
                "test_reps": tuple(self.test_reps),
            }
        if self.kind == "signer_id_held_out_signs":
            return {"n_test_signs": self.n_test_signs,
                    "n_val_signs": self.n_val_signs,
                    "n_folds": self.n_sign_folds}
        raise ConfigError(f"unknown split kind {self.kind!r}")


@dataclass
class TrainingCfg:
    """One budget for every subset, so results stay comparable.

    Comparability is *within* a model, not across models: the attacker config
    deliberately trains longer, because an adversary is not bound by the
    study's own fairness constraint.
    """

    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    early_stop_patience: int = 0      # 0 = off; a fixed budget is more comparable
    num_workers: int = 0
    device: str = "auto"              # auto -> mps, else cuda, else cpu
    amp: bool = False


@dataclass
class ModelCfg:
    #: Architecture, as registered in `spt.models`. Selects the class only.
    name: str = "bigru"
    #: Identity in the results table and in every per-run file name. Defaults
    #: to `name`. Set it whenever a config trains an architecture with
    #: hyperparameters other than another grid's model of the same name --
    #: otherwise the two are averaged together in every table and their
    #: per-run files overwrite each other (see tests/test_model_identity.py).
    label: str = ""
    hidden: int = 160
    layers: int = 2
    dropout: float = 0.3
    #: transformer only
    n_heads: int = 4
    #: skeleton_dml_resnet18 only
    pretrained: bool = True

    @property
    def id(self) -> str:
        return self.label or self.name


@dataclass
class SubsampleCfg:
    """Restrict the corpus, for smoke tests. Empty lists mean 'everything'.

    When active, dataset inventory verification is relaxed (the 64/10/5
    cardinality checks cannot hold on a slice) and the filename field order
    must be given explicitly, since it can no longer be inferred.
    """

    signs: list = field(default_factory=list)
    signers: list = field(default_factory=list)
    repetitions: list = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.signs or self.signers or self.repetitions)


@dataclass
class Config:
    seeds: list = field(default_factory=lambda: [0, 1, 2])
    subsets: Any = "all"              # "all" or an explicit list of names
    paths: Paths = field(default_factory=Paths)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    pose: PoseCfg = field(default_factory=PoseCfg)
    extraction: ExtractionCfg = field(default_factory=ExtractionCfg)
    features: FeaturesCfg = field(default_factory=FeaturesCfg)
    subsample: SubsampleCfg = field(default_factory=SubsampleCfg)
    splits: list = field(default_factory=list)
    models: list = field(default_factory=list)
    training: TrainingCfg = field(default_factory=TrainingCfg)
    #: Free-form note recorded in results.csv.
    tag: str = ""

    # Parsed sub-objects (filled in post-load).
    split_cfgs: list = field(default_factory=list, repr=False)
    model_cfgs: list = field(default_factory=list, repr=False)

    def subset_names(self, available: list[str]) -> list[str]:
        if self.subsets == "all" or self.subsets is None:
            return list(available)
        if isinstance(self.subsets, str):
            raise ConfigError(f"subsets must be 'all' or a list, got {self.subsets!r}")
        missing = [s for s in self.subsets if s not in available]
        if missing:
            raise ConfigError(
                f"config lists unknown subset(s) {missing}; available: {sorted(available)}"
            )
        return list(self.subsets)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise ConfigError(f"config not found: {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    splits_raw = raw.pop("splits", []) or []
    models_raw = raw.pop("models", []) or []

    cfg = _build(Config, raw, path.name)
    cfg.split_cfgs = [_build(SplitCfg, s, f"{path.name}.splits[{i}]")
                      for i, s in enumerate(splits_raw)]
    cfg.model_cfgs = [_build(ModelCfg, m, f"{path.name}.models[{i}]")
                      for i, m in enumerate(models_raw)]
    cfg.splits = splits_raw
    cfg.models = models_raw

    ids = [m.id for m in cfg.model_cfgs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ConfigError(
            f"{path.name}: model id(s) {dupes} appear more than once; give each "
            f"variant a distinct `label`"
        )
    if not cfg.seeds:
        raise ConfigError("at least one seed is required")
    if len(set(cfg.seeds)) != len(cfg.seeds):
        raise ConfigError(f"duplicate seeds: {cfg.seeds}")
    return cfg
