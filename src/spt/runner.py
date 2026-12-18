"""The experiment grid: subset x split x model x seed -> results.csv."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .data import build_cache, make_label_encoder, subset_observed, subset_tensor
from .features import Standardizer
from .models import build_model
from .splits import build_splits
from .subsets import load_subsets
from .train import pick_device, set_seed, train_and_evaluate

#: Column order of results.csv. Fixed deliberately: the CSV is the archival
#: record of a run, and reordering it would break every downstream reader and
#: any analysis someone has already written against an earlier export.
RESULT_COLUMNS = [
    "tag", "subset", "n_points", "n_face_points", "region_counts",
    "split_kind", "split_name", "holdout", "target", "task",
    "model", "seed",
    "accuracy", "macro_f1", "top3", "eer", "val_accuracy", "chance",
    "n_classes", "n_train", "n_val", "n_test",
    "n_parameters", "train_seconds", "eval_seconds", "epochs",
    "final_train_loss", "device", "subset_source",
]


def _task_of(target: str) -> str:
    return "signer_id" if target == "signer_id" else "sign_recognition"


def run_grid(cfg, *, verbose: bool = True, progress_path: Path | None = None) -> pd.DataFrame:
    """Run every (subset, split, model, seed) combination."""
    meta_csv = cfg.paths.resolve("metadata_csv")
    df = pd.read_csv(meta_csv)
    results_dir = cfg.paths.resolve("results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    all_subsets = load_subsets()
    names = cfg.subset_names(list(all_subsets))
    subsets = [all_subsets[n] for n in names]
    device = pick_device(cfg.training.device)

    if verbose:
        print(f"[grid] {len(df)} clips | device={device}")
        print(f"[grid] subsets ({len(subsets)}):")
        for s in sorted(subsets, key=lambda s: s.n_points):
            print(f"         {s.describe()}")

    cache = build_cache(cfg, df, verbose=verbose)

    # Build every split once, up front: this also runs the leakage assertions
    # before any expensive training happens.
    split_plan: list[tuple[str, object]] = []
    for scfg in cfg.split_cfgs:
        splits = build_splits(df, scfg.kind, **scfg.builder_kwargs())
        if scfg.first_fold_only:
            splits = splits[:1]
        for sp in splits:
            split_plan.append((scfg.kind, sp))
    if verbose:
        print(f"[grid] {len(split_plan)} split(s), all leakage checks passed:")
        for kind, sp in split_plan:
            print(f"         {sp.name:34s} target={sp.target:9s} "
                  f"holdout={sp.holdout_desc:18s} sizes={sp.sizes}")

    total = len(subsets) * len(split_plan) * len(cfg.model_cfgs) * len(cfg.seeds)
    if verbose:
        print(f"[grid] {total} runs "
              f"({len(subsets)} subsets x {len(split_plan)} splits x "
              f"{len(cfg.model_cfgs)} models x {len(cfg.seeds)} seeds)\n")

    rows: list[dict] = []
    conf_dir = results_dir / "confusion"
    conf_dir.mkdir(parents=True, exist_ok=True)
    verif_dir = results_dir / "verification"
    verif_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    done = 0

    for subset in subsets:
        x_all = subset_tensor(cache, subset, use_velocity=cfg.features.use_velocity)
        n_channels = x_all.shape[3]
        observed = subset_observed(cache, subset) if cfg.features.standardize else None

        for split_kind, split in split_plan:
            target_values = df[split.target].to_numpy()
            mapping, encoded = make_label_encoder(target_values)
            n_classes = len(mapping)
            is_id = split.target == "signer_id"

            x_tr, y_tr = x_all[split.train], encoded[split.train]
            x_va, y_va = x_all[split.val], encoded[split.val]
            x_te, y_te = x_all[split.test], encoded[split.test]
            if observed is not None:
                # Fitted per split on training clips only: validation and
                # test statistics must never shape the inputs.
                std = Standardizer.fit(x_tr, observed[split.train])
                x_tr = std.transform(x_tr, observed[split.train])
                x_va = std.transform(x_va, observed[split.val])
                x_te = std.transform(x_te, observed[split.test])

            for model_cfg in cfg.model_cfgs:
                for seed in cfg.seeds:
                    done += 1
                    label = (f"{subset.name}/{split.name}/{model_cfg.id}/s{seed}")
                    if verbose:
                        elapsed = time.time() - t_start
                        eta = (elapsed / done * (total - done)) / 60 if done else 0
                        print(f"[{done}/{total}] {label}  (eta {eta:.0f} min)", flush=True)

                    # Seed BEFORE constructing the model: weight initialisation
                    # draws from the global RNG, so building first would make
                    # init depend on whatever the previous run left behind and
                    # the same seed would not reproduce the same result.
                    set_seed(seed)
                    model = build_model(
                        model_cfg,
                        n_points=subset.n_points,
                        n_channels=n_channels,
                        n_classes=n_classes,
                        n_frames=cache.n_frames,
                    )
                    res = train_and_evaluate(
                        model,
                        x_train=x_tr, y_train=y_tr,
                        x_val=x_va, y_val=y_va,
                        x_test=x_te, y_test=y_te,
                        n_classes=n_classes,
                        cfg=cfg.training,
                        seed=seed,
                        is_identification=is_id,
                    )

                    stem = (f"{subset.name}__{split.name}__"
                            f"{model_cfg.id}__s{seed}")
                    if res.confusion is not None:
                        np.save(conf_dir / f"{stem}.npy", res.confusion)

                    # Pair scores for DET curves, identification runs only.
                    if res.verification_scores is not None and len(res.verification_scores):
                        np.savez_compressed(
                            verif_dir / f"{stem}.npz",
                            scores=res.verification_scores.astype(np.float32),
                            labels=res.verification_labels.astype(np.int8),
                        )

                    rows.append({
                        "tag": cfg.tag,
                        "subset": subset.name,
                        "n_points": subset.n_points,
                        "n_face_points": subset.n_face,
                        "region_counts": json.dumps(subset.region_counts),
                        "split_kind": split_kind,
                        "split_name": split.name,
                        "holdout": split.holdout_desc,
                        "target": split.target,
                        "task": _task_of(split.target),
                        "model": model_cfg.id,
                        "seed": seed,
                        "accuracy": res.accuracy,
                        "macro_f1": res.macro_f1,
                        "top3": res.top3,
                        "eer": res.eer,
                        "val_accuracy": res.val_accuracy,
                        "chance": res.chance,
                        "n_classes": n_classes,
                        "n_train": len(y_tr),
                        "n_val": len(y_va),
                        "n_test": len(y_te),
                        "n_parameters": res.n_parameters,
                        "train_seconds": round(res.train_seconds, 2),
                        "eval_seconds": round(res.eval_seconds, 2),
                        "epochs": res.epochs_run,
                        "final_train_loss": res.final_train_loss,
                        "device": device,
                        "subset_source": subset.source,
                    })

                    if verbose:
                        extra = f" eer={res.eer:.3f}" if is_id else ""
                        print(f"          acc={res.accuracy:.3f} f1={res.macro_f1:.3f} "
                              f"top3={res.top3:.3f}{extra} "
                              f"({res.train_seconds:.0f}s)", flush=True)

                    # Write incrementally so a long run is never lost.
                    if progress_path is not None:
                        pd.DataFrame(rows)[RESULT_COLUMNS].to_csv(progress_path, index=False)

    out = pd.DataFrame(rows)[RESULT_COLUMNS]
    if verbose:
        print(f"\n[grid] {len(out)} runs in {(time.time() - t_start) / 60:.1f} min")
    return out


def load_all_results(results_dir: Path) -> pd.DataFrame:
    """Concatenate every completed grid in a results directory.

    Separate configs write `results.csv`, `results_resnet.csv`, ... into the
    same folder so a full grid for the fast model and a reduced grid for the
    expensive baseline merge into one figure. `*_partial.csv` files are
    in-progress snapshots and are skipped unless nothing else is present.
    """
    results_dir = Path(results_dir)
    final = sorted(p for p in results_dir.glob("results*.csv")
                   if not p.stem.endswith("_partial"))
    if not final:
        final = sorted(results_dir.glob("results*_partial.csv"))
    if not final:
        raise FileNotFoundError(
            f"no results*.csv in {results_dir} -- run scripts/run_grid.py first"
        )
    frames = []
    for p in final:
        df = pd.read_csv(p)
        if len(df):
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"results files in {results_dir} are all empty")
    out = pd.concat(frames, ignore_index=True)
    _check_one_architecture_per_model(out)
    # A model+subset+split+seed should appear once; keep the last written.
    key = ["subset", "split_name", "model", "seed", "tag"]
    out = out.drop_duplicates(subset=key, keep="last")
    return drop_repeated_runs(out).reset_index(drop=True)


def drop_repeated_runs(results: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of a training run that two grids both recorded.

    Split names do not identify a split across grids: the main grid's single
    `signer_id_held_out_signs` split is fold 1 of the 5-fold grid, so both
    trained the same runs. Training is deterministic, so a repeat is
    recognised by its final training loss matching to full precision for the
    same model, subset, task, seed and partition sizes. The most specific
    split name (the numbered fold) is kept.
    """
    key = ["model", "subset", "task", "seed", "n_parameters", "n_train",
           "n_test", "final_train_loss", "accuracy"]
    if not set(key) <= set(results) or "tag" not in results:
        return results
    by_name = results.assign(_len=results.split_name.str.len()).sort_values(
        "_len", ascending=False, kind="stable")
    first_tag = by_name.groupby(key, dropna=False).tag.transform("first")
    repeat = by_name.duplicated(subset=key) & (by_name.tag != first_tag)
    return results.drop(index=repeat[repeat].index)


def _check_one_architecture_per_model(results: pd.DataFrame) -> None:
    """Refuse to merge two different architectures that share a model id.

    Grids are merged by model id, which is right when one grid extends another
    with more folds of the same model and silently wrong when it trains a
    differently sized one under the same name. The parameter count is
    recorded for every run and, for a fixed subset and head size, differs
    whenever the architecture does -- so it is the check.
    """
    if "n_parameters" not in results:
        return
    key = ["model", "subset", "n_classes"]
    counts = results.dropna(subset=["n_parameters"]).groupby(key).n_parameters.nunique()
    clashes = counts[counts > 1]
    if clashes.empty:
        return
    model, subset, _ = clashes.index[0]
    tags = sorted(results[(results.model == model) & (results.subset == subset)]
                  .tag.astype(str).unique())
    raise ValueError(
        f"model {model!r} has {int(clashes.iloc[0])} different parameter counts "
        f"on subset {subset!r} across grids {tags}: these are different "
        f"architectures and would be averaged together. Give the variant a "
        f"distinct `label` in its config ({len(clashes)} clash(es) in total)."
    )


def run_info_path(results_dir: Path, results_name: str) -> Path:
    """Where a grid records its provenance: one file per results file.

    A single shared `run_info.json` was overwritten by whichever grid ran
    last, so the report header described the wrong grid.
    """
    return Path(results_dir) / f"run_info_{Path(results_name).stem}.json"


def write_run_info(results_dir: Path, cfg, results_name: str, results: pd.DataFrame,
                   *, config_file: str, elapsed_seconds: float,
                   tag: str | None = None) -> Path:
    """Record what produced a results file: config, versions, commit, timing."""
    import platform
    import subprocess

    import mediapipe
    import torch

    from . import __version__
    from .buildinfo import build_info

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    info = {
        "config_file": config_file,
        "tag": tag or cfg.tag,
        "spt_version": __version__,
        "git_commit": commit,
        "uncommitted_code": build_info().local_changes,
        "elapsed_minutes": round(elapsed_seconds / 60, 2),
        "n_runs": len(results),
        "seeds": sorted(int(s) for s in results.seed.unique()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mediapipe": mediapipe.__version__,
        "device": results.device.iloc[0] if len(results) else "n/a",
    }
    path = run_info_path(results_dir, results_name)
    path.write_text(json.dumps(info, indent=2))
    return path


def load_run_infos(results_dir: Path) -> list[dict]:
    """Provenance of every grid in a results directory, oldest file first."""
    import json

    paths = sorted(Path(results_dir).glob("run_info_*.json"))
    return [json.loads(p.read_text()) | {"_file": p.name} for p in paths]


def aggregate(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across seeds for each (subset, split, model)."""
    group_cols = ["tag", "subset", "n_points", "n_face_points", "split_kind",
                  "split_name", "task", "target", "model", "chance", "n_classes"]
    metric_cols = ["accuracy", "macro_f1", "top3", "eer", "val_accuracy",
                   "train_seconds", "n_parameters"]

    agg = results.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index().sort_values(["task", "n_points", "model"])


def mean_and_spread(rows: pd.DataFrame, metric: str = "accuracy") -> tuple[float, float, str]:
    """(mean, std, unit) of aggregated rows for one subset, model and task.

    With several splits the std is taken across split means, so it carries
    the variation from *which* signers or signs were held out -- much larger
    than seed noise, and the one that says how far a number generalises. With
    one split only seed noise exists, and `unit` says so.
    """
    if rows.empty:
        return float("nan"), float("nan"), "splits"
    means = rows[f"{metric}_mean"]
    if len(rows) > 1:
        return float(means.mean()), float(means.std()), "splits"
    return float(means.iloc[0]), float(rows[f"{metric}_std"].iloc[0]), "seeds"


def tradeoff_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (subset, model): sign accuracy vs signer-ID accuracy.

    This is the table behind the main figure.
    """
    agg = aggregate(results)
    sign = agg[agg.task == "sign_recognition"]
    ident = agg[agg.task == "signer_id"]

    rows = []
    for model in sorted(agg.model.unique()):
        for subset in sorted(agg.subset.unique(), key=lambda s: _points_of(agg, s)):
            s_rows = sign[(sign.subset == subset) & (sign.model == model)]
            i_rows = ident[(ident.subset == subset) & (ident.model == model)]
            if s_rows.empty and i_rows.empty:
                continue
            row = {
                "subset": subset,
                "model": model,
                "n_points": _points_of(agg, subset),
                "n_face_points": int(agg[agg.subset == subset].n_face_points.iloc[0]),
            }
            for kind in sorted(s_rows.split_kind.unique()):
                sel = s_rows[s_rows.split_kind == kind]
                mean, std, _ = mean_and_spread(sel)
                row[f"sign_acc__{kind}"] = mean
                row[f"sign_acc_std__{kind}"] = std
                row[f"sign_f1__{kind}"] = sel.macro_f1_mean.mean()
            if not i_rows.empty:
                row["signer_acc"], row["signer_acc_std"], _ = mean_and_spread(i_rows)
                row["signer_top3"] = i_rows.top3_mean.mean()
                row["signer_eer"] = i_rows.eer_mean.mean()
                row["signer_chance"] = i_rows.chance.iloc[0]
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "n_points"])


def _points_of(agg: pd.DataFrame, subset: str) -> int:
    return int(agg[agg.subset == subset].n_points.iloc[0])
