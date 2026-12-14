#!/usr/bin/env python3
"""Why does the 543-point subset score *lower* than a 21-point one?

    python scripts/overfitting_check.py --config configs/default.yaml

A reviewer will not accept "more keypoints hurt recognition" as a finding --
the full set strictly contains the information in every smaller set, so a drop
has to be explained by the learner, not the data. The hypothesis is capacity:
all_543 feeds 3258 numbers per frame (543 points x 6 channels) into roughly
1600 training clips, so the input projection alone has ~520k parameters.

This trains the same model on a large and a small subset while recording train
and test accuracy every epoch. Overfitting shows up as a widening gap: train
accuracy keeps climbing while test accuracy stalls or falls. If instead both
curves plateau together, the explanation is NOT overfitting and the write-up
must say something else.

Writes <results_dir>/analysis/overfitting.csv and a figure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spt import __version__ as __spt_version__  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from spt.config import load_config  # noqa: E402
from spt.data import build_cache, make_label_encoder, subset_tensor  # noqa: E402
from spt.models import build_model  # noqa: E402
from spt.splits import build_splits  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402
from spt.train import set_seed, train_and_evaluate  # noqa: E402

BLUE, ORANGE, INK, INK_2, RULE, SURFACE = (
    "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--subsets", nargs="+", default=["all_543", "one_hand_21"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = pd.read_csv(cfg.paths.resolve("metadata_csv"))
    cache = build_cache(cfg, df, verbose=False)
    defs = load_subsets()

    scfg = next(s for s in cfg.split_cfgs if s.kind == "leave_signers_out")
    split = build_splits(df, scfg.kind, **scfg.builder_kwargs())[0]
    mcfg = cfg.model_cfgs[0]

    _, encoded = make_label_encoder(df[split.target].to_numpy())
    n_classes = len(set(encoded.tolist()))

    rows = []
    for name in args.subsets:
        sub = defs[name]
        x = subset_tensor(cache, sub, use_velocity=cfg.features.use_velocity)
        print(f"[overfit] {name}: {sub.n_points} points, "
              f"{x.shape[2] * x.shape[3]} inputs/frame", flush=True)

        set_seed(args.seed)
        model = build_model(mcfg, n_points=sub.n_points, n_channels=x.shape[3],
                            n_classes=n_classes, n_frames=cache.n_frames)
        res = train_and_evaluate(
            model,
            x_train=x[split.train], y_train=encoded[split.train],
            x_val=x[split.val], y_val=encoded[split.val],
            x_test=x[split.test], y_test=encoded[split.test],
            n_classes=n_classes, cfg=cfg.training, seed=args.seed,
            is_identification=False, track_history=True,
        )
        for h in res.history:
            rows.append({"subset": name, "n_points": sub.n_points,
                         "inputs_per_frame": x.shape[2] * x.shape[3],
                         "n_parameters": res.n_parameters, **h,
                         "gap": h["train_acc"] - h["test_acc"]})
        final = res.history[-1]
        print(f"           final train {final['train_acc']:.3f} / "
              f"test {final['test_acc']:.3f} / "
              f"gap {final['train_acc'] - final['test_acc']:+.3f}  "
              f"({res.n_parameters:,} params)", flush=True)

    hist = pd.DataFrame(rows)
    out_dir = cfg.paths.resolve("results_dir") / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    hist.to_csv(out_dir / "overfitting.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for color, name in zip((BLUE, ORANGE), args.subsets):
        h = hist[hist.subset == name]
        if h.empty:
            continue
        pts = int(h.n_points.iloc[0])
        ax.plot(h.epoch, h.train_acc, color=color, linewidth=2,
                label=f"{name} ({pts} pts) — train")
        ax.plot(h.epoch, h.test_acc, color=color, linewidth=2, linestyle=(0, (4, 3)),
                label=f"{name} ({pts} pts) — test")

    ax.set_ylim(0, 1.03)
    ax.grid(True, color=RULE, linewidth=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.set_xlabel("Epoch", color=INK_2)
    ax.set_ylabel("Accuracy", color=INK_2)
    ax.set_title("Does the full keypoint set overfit?", color=INK, fontsize=13,
                 fontweight="bold", loc="left", pad=46)
    ax.text(0, 1.065, "Solid = training data, dashed = unseen signers. A widening "
            "gap means capacity, not missing information.",
            transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2,
                    frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    for fmt in ("png", "pdf", "svg"):
        fig.savefig(out_dir.parent / "figures" / f"overfitting.{fmt}",
                    facecolor=SURFACE, bbox_inches="tight",
                    dpi=200 if fmt == "png" else None)
    plt.close(fig)

    print("\n[summary] final train-test gap by subset:")
    for name in args.subsets:
        h = hist[hist.subset == name]
        if not h.empty:
            print(f"  {name:14s} {h.gap.iloc[-1]:+.3f}  "
                  f"(train {h.train_acc.iloc[-1]:.3f}, test {h.test_acc.iloc[-1]:.3f})")
    print(f"\n[ok] {out_dir / 'overfitting.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
