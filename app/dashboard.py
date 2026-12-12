#!/usr/bin/env python3
"""Local Streamlit dashboard. Reads local files only; no network, no login.

    make dashboard
    # or: streamlit run app/dashboard.py

Four tabs:
  Skeleton   pick a clip and a subset, scrub or play the skeleton using only
             that subset's points -- the intuition pump for the whole study
  Results    the full results table, filterable, with CSV download
  Trade-off  the main figure, rebuilt live from results.csv
  Confusion  per-subset confusion matrices
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from spt import features, layout  # noqa: E402
from spt.config import load_config  # noqa: E402
from spt.extract import load_clip, npz_path  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, SURFACE = "#e4e3df", "#fcfcfb"

st.set_page_config(page_title="Keypoints: sign vs signer", layout="wide",
                   initial_sidebar_state="expanded")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_config(path: str):
    return load_config(path)


@st.cache_data(show_spinner=False)
def get_subsets() -> dict:
    return {n: s for n, s in load_subsets().items()}


@st.cache_data(show_spinner=False)
def get_metadata(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def results_fingerprint(results_dir: Path) -> str:
    """Name+mtime+size of every results file, so a finished grid busts the cache."""
    parts = [
        f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
        for p in sorted(Path(results_dir).glob("results*.csv"))
    ]
    return "|".join(parts)


@st.cache_data(show_spinner=False)
def get_results(results_dir: str, fingerprint: str) -> pd.DataFrame | None:
    """Every completed grid in the directory, merged.

    The BiGRU grid and the ResNet baseline grid write separate results*.csv
    files; both should appear here. `fingerprint` is unused inside the function
    but is part of the cache key, so a grid finishing while the dashboard is
    open invalidates the cache instead of showing stale numbers.
    """
    del fingerprint
    from spt.runner import load_all_results

    try:
        return load_all_results(Path(results_dir))
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_clip(kp_dir: str, clip_id: str, trim: bool, normalize: bool):
    coords, mask, meta = load_clip(npz_path(Path(kp_dir), clip_id), trim=trim)
    if normalize:
        coords, _ = features.normalize(coords, mask)
    return coords, mask, meta


@st.cache_data(show_spinner=False)
def get_connections() -> dict:
    """Skeleton edges, read from MediaPipe rather than hand-listed."""
    try:
        import mediapipe as mp

        pose = [(a + layout.POSE_START, b + layout.POSE_START)
                for a, b in mp.solutions.pose.POSE_CONNECTIONS]
        lh = [(a + layout.LHAND_START, b + layout.LHAND_START)
              for a, b in mp.solutions.hands.HAND_CONNECTIONS]
        rh = [(a + layout.RHAND_START, b + layout.RHAND_START)
              for a, b in mp.solutions.hands.HAND_CONNECTIONS]
        return {"pose": pose, "left_hand": lh, "right_hand": rh}
    except Exception:
        return {"pose": [], "left_hand": [], "right_hand": []}


# --------------------------------------------------------------------------
# Skeleton rendering
# --------------------------------------------------------------------------
REGION_COLOR = {
    "face": AQUA,
    "pose": BLUE,
    "left_hand": ORANGE,
    "right_hand": ORANGE,
    "derived": INK_MUTED,
}


def draw_frame(ax, coords, mask, keep: set[int], show_bones: bool, bounds):
    ax.clear()
    ax.set_facecolor(SURFACE)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, x1, y0, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # image coords: y grows downward

    if show_bones:
        for region, edges in get_connections().items():
            for a, b in edges:
                if a in keep and b in keep and mask[a] and mask[b]:
                    ax.plot([coords[a, 0], coords[b, 0]],
                            [coords[a, 1], coords[b, 1]],
                            color=REGION_COLOR[region], linewidth=1.6,
                            alpha=0.75, zorder=2, solid_capstyle="round")

    idx = np.array(sorted(keep), dtype=int)
    vis = idx[mask[idx]]
    if len(vis):
        colors = [REGION_COLOR[layout.region_of(i)] for i in vis]
        sizes = [34 if layout.region_of(i) != "face" else 7 for i in vis]
        ax.scatter(coords[vis, 0], coords[vis, 1], s=sizes, c=colors,
                   zorder=3, edgecolors=SURFACE, linewidths=0.6)

    hidden = idx[~mask[idx]]
    if len(hidden):
        ax.scatter([], [])  # keep legend stable


def clip_bounds(coords, mask, keep):
    idx = np.array(sorted(keep), dtype=int)
    pts = coords[:, idx, :2]
    m = mask[:, idx]
    if not m.any():
        return (-2, 2, -2, 2)
    xs, ys = pts[..., 0][m], pts[..., 1][m]
    px = 0.12 * max(xs.ptp(), ys.ptp(), 1e-3)
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    half = max(xs.ptp(), ys.ptp()) / 2 + px
    return (cx - half, cx + half, cy - half, cy + half)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def main() -> None:
    st.sidebar.markdown("### Configuration")
    cfg_files = sorted(p.name for p in (REPO_ROOT / "configs").glob("*.yaml")
                       if p.name not in {"subsets.yaml", "face_regions.yaml"})
    cfg_name = st.sidebar.selectbox("Config", cfg_files,
                                    index=cfg_files.index("default.yaml")
                                    if "default.yaml" in cfg_files else 0)
    cfg = get_config(f"configs/{cfg_name}")

    kp_dir = cfg.paths.resolve("keypoints_dir")
    meta_csv = cfg.paths.resolve("metadata_csv")
    results_dir = cfg.paths.resolve("results_dir")

    subsets = get_subsets()

    st.markdown(
        "<h2 style='margin-bottom:0'>How many keypoints recognise a sign "
        "but not the signer?</h2>"
        f"<p style='color:{INK_2};margin-top:4px'>LSA64 · MediaPipe Holistic · "
        "all data local</p>",
        unsafe_allow_html=True,
    )

    tab_skel, tab_res, tab_trade, tab_conf = st.tabs(
        ["Skeleton", "Results", "Trade-off", "Confusion"]
    )

    # ---------------------------------------------------------------- skeleton
    with tab_skel:
        if not meta_csv.exists():
            st.warning(f"No metadata at `{meta_csv}`. Run `make metadata` first.")
        else:
            df = get_metadata(str(meta_csv))
            c1, c2, c3 = st.columns([2, 2, 2])

            with c1:
                signs = sorted(df.sign_id.unique())
                labels = (df.drop_duplicates("sign_id")
                            .set_index("sign_id").sign_label.to_dict())
                sign = st.selectbox(
                    "Sign", signs,
                    format_func=lambda s: f"{s:02d} — {labels.get(s, '?')}")
            with c2:
                sub_df = df[df.sign_id == sign]
                signer = st.selectbox("Signer", sorted(sub_df.signer_id.unique()))
            with c3:
                rep_df = sub_df[sub_df.signer_id == signer]
                rep = st.selectbox("Repetition", sorted(rep_df.repetition.unique()))

            row = rep_df[rep_df.repetition == rep].iloc[0]
            clip_id = row.clip_id

            c4, c5, c6 = st.columns([3, 2, 2])
            with c4:
                order = sorted(subsets, key=lambda n: subsets[n].n_points)
                subset_name = st.selectbox(
                    "Keypoint subset", order,
                    index=order.index("all_543") if "all_543" in order else 0,
                    format_func=lambda n: f"{n} ({subsets[n].n_points} pts)")
            with c5:
                show_bones = st.checkbox("Draw bones", value=True)
                normalize = st.checkbox("Normalized view", value=True,
                                        help="Shoulder-centred and shoulder-scaled, "
                                             "as the model sees it")
            with c6:
                trim = st.checkbox("Trim idle frames", value=cfg.extraction.trim_idle)

            subset = subsets[subset_name]
            st.caption(f"**{subset.describe()}** — {subset.comment}")

            path = npz_path(kp_dir, clip_id)
            if not path.exists():
                st.warning(
                    f"No extracted keypoints for `{clip_id}`.\n\n"
                    "Run `make extract` (or wait for it to finish)."
                )
            else:
                coords, mask, meta = get_clip(str(kp_dir), clip_id, trim, normalize)
                keep = set(int(i) for i in subset.indices)
                bounds = clip_bounds(coords, mask, keep)
                T = coords.shape[0]

                frame = st.slider("Frame", 0, max(0, T - 1), 0)
                left, right = st.columns([3, 2])

                with left:
                    fig, ax = plt.subplots(figsize=(5.4, 5.4), facecolor=SURFACE)
                    draw_frame(ax, coords[frame], mask[frame], keep, show_bones, bounds)
                    st.pyplot(fig, width='stretch')
                    plt.close(fig)

                    if st.button("▶ Render animation (GIF)"):
                        with st.spinner("rendering…"):
                            st.image(render_gif(coords, mask, keep, show_bones,
                                                bounds, meta.get("fps", 60)))

                with right:
                    st.markdown("**Clip**")
                    st.write({
                        "clip_id": clip_id,
                        "sign": f"{row.sign_id} — {row.sign_label}",
                        "signer": int(row.signer_id),
                        "repetition": int(row.repetition),
                        "frames shown": T,
                        "source frames": meta.get("n_frames"),
                        "fps": meta.get("fps"),
                    })
                    vis = mask[frame][np.array(sorted(keep), dtype=int)]
                    st.metric("Points visible this frame",
                              f"{int(vis.sum())} / {subset.n_points}")
                    counts = subset.region_counts
                    st.markdown("**Composition**")
                    st.dataframe(
                        pd.DataFrame(
                            [{"region": k, "points": v} for k, v in counts.items() if v]
                            + ([{"region": "derived", "points": len(subset.derived)}]
                               if subset.derived else [])
                        ),
                        hide_index=True, width='stretch',
                    )

    # ----------------------------------------------------------------- results
    with tab_res:
        res = get_results(str(results_dir), results_fingerprint(results_dir))
        if res is None:
            st.warning(f"No results in `{results_dir}`. Run `make grid` first.")
        else:
            st.caption(
                f"{len(res)} runs · "
                + " · ".join(f"{m}: {n}" for m, n in res.model.value_counts().items())
            )
            c1, c2, c3 = st.columns(3)
            models = c1.multiselect("Model", sorted(res.model.unique()),
                                    default=sorted(res.model.unique()))
            tasks = c2.multiselect("Task", sorted(res.task.unique()),
                                   default=sorted(res.task.unique()))
            splits = c3.multiselect("Split", sorted(res.split_kind.unique()),
                                    default=sorted(res.split_kind.unique()))
            f = res[res.model.isin(models) & res.task.isin(tasks)
                    & res.split_kind.isin(splits)]

            from spt.runner import aggregate

            st.markdown("**Aggregated over seeds** (mean ± std)")
            agg = aggregate(f)
            show = agg[["subset", "n_points", "n_face_points", "task", "split_kind",
                        "model", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                        "top3_mean", "eer_mean", "chance", "accuracy_count"]]
            st.dataframe(show.round(4), hide_index=True, width='stretch',
                         height=420)
            st.download_button("Download results.csv", f.to_csv(index=False),
                               "results.csv", "text/csv")

    # --------------------------------------------------------------- trade-off
    with tab_trade:
        res = get_results(str(results_dir), results_fingerprint(results_dir))
        if res is None:
            st.warning("Run `make grid` first.")
        else:
            from spt.runner import aggregate

            agg = aggregate(res)
            model = st.selectbox("Model", sorted(agg.model.unique()), key="trade_model")
            st.pyplot(tradeoff_figure(agg, model), width='stretch')
            st.caption(
                "Both series are accuracies on the same 0–1 scale, so they share "
                "one y-axis. A second axis would let the two curves slide "
                "arbitrarily against each other and manufacture (or hide) the "
                "crossover, which is the whole finding."
            )

    # --------------------------------------------------------------- confusion
    with tab_conf:
        conf_dir = cfg.paths.resolve("results_dir") / "confusion"
        files = sorted(conf_dir.glob("*.npy")) if conf_dir.exists() else []
        if not files:
            st.warning(f"No confusion matrices in `{conf_dir}`. Run `make grid`.")
        else:
            choice = st.selectbox("Run", [f.stem for f in files])
            cm = np.load(conf_dir / f"{choice}.npy")
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

            fig, ax = plt.subplots(figsize=(7.6, 6.6), facecolor=SURFACE)
            im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xlabel("Predicted", color=INK_2)
            ax.set_ylabel("True", color=INK_2)
            ax.set_title(choice.replace("__", "  ·  "), color=INK, fontsize=11,
                         loc="left")
            ax.tick_params(colors=INK_2, labelsize=7, length=0)
            fig.colorbar(im, ax=ax, fraction=0.045, label="row-normalized")
            st.pyplot(fig, width='stretch')
            plt.close(fig)

            acc = float(np.trace(cm) / max(1, cm.sum()))
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{acc:.3f}")
            c2.metric("Classes", cm.shape[0])


def tradeoff_figure(agg: pd.DataFrame, model: str):
    d = agg[agg.model == model]
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    for kind, color, marker, label in [
        ("leave_signers_out", BLUE, "o", "Sign accuracy (unseen signers)"),
        ("held_out_repetitions", AQUA, "s", "Sign accuracy (unseen reps)"),
    ]:
        sel = d[(d.task == "sign_recognition") & (d.split_kind == kind)]
        if sel.empty:
            continue
        g = sel.groupby("n_points").accuracy_mean.mean().reset_index().sort_values("n_points")
        ax.plot(g.n_points, g.accuracy_mean, color=color, marker=marker,
                linewidth=2, markersize=7, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)

    ident = d[d.task == "signer_id"]
    if not ident.empty:
        g = ident.groupby("n_points").accuracy_mean.mean().reset_index().sort_values("n_points")
        ax.plot(g.n_points, g.accuracy_mean, color=ORANGE, marker="D",
                linewidth=2, markersize=7, label="Signer-ID accuracy (unseen signs)",
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.axhline(float(ident.chance.iloc[0]), color=INK_MUTED, linewidth=1,
                   linestyle=(0, (4, 3)))

    pts = sorted(d.n_points.unique())
    names = {int(p): d[d.n_points == p].subset.iloc[0] for p in pts}
    ax.set_xscale("log")
    ax.set_xticks(pts)
    ax.set_xticklabels([f"{p}  {names[p]}" for p in pts], fontsize=7.5,
                       rotation=40, ha="right", rotation_mode="anchor", color=INK_2)
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.set_xlabel("Number of keypoints (log)", color=INK_2)
    ax.set_ylabel("Accuracy", color=INK_2)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=3,
                    frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    return fig


def render_gif(coords, mask, keep, show_bones, bounds, fps) -> bytes:
    """Render the clip to an animated GIF for in-browser playback."""
    from PIL import Image

    frames = []
    step = max(1, coords.shape[0] // 60)  # cap at ~60 frames
    for t in range(0, coords.shape[0], step):
        fig, ax = plt.subplots(figsize=(4.2, 4.2), facecolor=SURFACE, dpi=90)
        draw_frame(ax, coords[t], mask[t], keep, show_bones, bounds)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    out = io.BytesIO()
    duration = max(20, int(1000 * step / max(fps, 1)))
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:],
                   duration=duration, loop=0)
    return out.getvalue()


if __name__ == "__main__":
    main()
