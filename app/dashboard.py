#!/usr/bin/env python3
"""Local Streamlit dashboard. Runs on this computer; no login, no hosting.

Only two things ever use the network, and only after a click: looking up papers
and drafting paper text. Both live in src/spt/studio/, and neither can send a
video, an image or a keypoint file.


    make dashboard
    # or: streamlit run app/dashboard.py

Written to be readable by someone who has never heard of this project: the
header states the finding in a sentence, and every tab opens with a plain
explanation of what is on screen. Wording lives in app/explain.py.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "app"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import explain  # noqa: E402
import studio.pages as studio  # noqa: E402
from spt import layout  # noqa: E402
from spt.config import load_config  # noqa: E402
from spt.extract import load_clip, npz_path  # noqa: E402
from spt.studio.store import load_env  # noqa: E402
from spt.subsets import load_subsets  # noqa: E402

# Semantic, not decorative: blue is the capability we want to keep (reading the
# sign), orange is the risk we want to remove (identifying the person). Both are
# from the validated colour-blind-safe categorical set.
SIGNAL = "#2a78d6"
RISK = "#eb6834"
SUPPORT = "#1baf7a"
INK = "#10151c"
INK_SOFT = "#5a626e"
RULE = "#dfe3e8"
PAPER = "#f5f6f8"
CANVAS = "#ffffff"

st.set_page_config(
    page_title="Sign vs signer — keypoint trade-off",
    page_icon="◍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
  html, body, [class*="css"] {{
      font-family: "Avenir Next", Avenir, "Segoe UI", sans-serif;
  }}
  .lede {{
      font-family: Charter, "Iowan Old Style", Georgia, serif;
      font-size: 1.02rem; line-height: 1.62; color: {INK_SOFT};
      max-width: 68ch;
  }}
  .lede strong {{ color: {INK}; font-weight: 600; }}
  h1.masthead {{
      font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em;
      color: {INK}; margin: 0 0 .4rem 0; line-height: 1.15;
  }}
  .answer {{
      border-top: 2px solid {INK}; border-bottom: 1px solid {RULE};
      padding: 1.4rem 0 1.5rem 0; margin: 1.6rem 0 .6rem 0;
  }}
  .answer .line {{
      font-family: Charter, "Iowan Old Style", Georgia, serif;
      font-size: 1.22rem; line-height: 1.75; color: {INK_SOFT};
      max-width: 72ch;
  }}
  .big {{
      font-family: "Avenir Next", Avenir, sans-serif;
      font-weight: 600; letter-spacing: -0.03em; font-size: 2.45rem;
      line-height: 1; vertical-align: -0.12em; padding: 0 .06em;
  }}
  .keep {{ color: {SIGNAL}; }}
  .leak {{ color: {RISK}; }}
  .quiet {{ color: {INK_SOFT}; font-size: .86rem; line-height: 1.5; }}
  .build-badge {{
      position: fixed; right: .9rem; bottom: .7rem; z-index: 1000;
      font-size: .74rem; color: {INK_SOFT}; background: {CANVAS};
      border: 1px solid {RULE}; border-radius: 3px; padding: .22rem .55rem;
      font-variant-numeric: tabular-nums; pointer-events: none;
  }}
  .build-badge.stale {{ color: {RISK}; border-color: {RISK}; font-weight: 600; }}
  .pending {{
      display: inline-block; font-size: .76rem; color: {INK_SOFT};
      border: 1px solid {RULE}; border-radius: 2px;
      padding: .14rem .5rem; margin-left: .4rem; vertical-align: .35em;
  }}
  .ladder {{ margin: .4rem 0 0 0; }}
  .ladder td {{
      font-size: .72rem; color: {INK_SOFT}; padding: 0 .55rem 0 0;
      white-space: nowrap;
  }}
  .ladder td.hit {{ color: {SIGNAL}; font-weight: 600; }}

  /* Outlook-ish mail chrome */
  .mail-head {{ border:1px solid {RULE}; border-radius:3px; padding:.75rem .9rem;
                background:{PAPER}; margin-bottom:.7rem; }}
  .mail-row {{ display:flex; gap:.8rem; padding:.18rem 0; font-size:.9rem; }}
  .mail-k {{ width:4.2rem; color:{INK_SOFT}; flex-shrink:0; }}
  .mail-v {{ color:{INK}; }}
  .mail-flag {{ background:#fff6e8; border-left:3px solid {RISK}; color:{INK};
                padding:.6rem .8rem; font-size:.86rem; margin-bottom:.7rem; }}
  .mail-sent {{ background:#eef6ee; border-left:3px solid {SUPPORT}; color:{INK};
                padding:.6rem .8rem; font-size:.86rem; margin-bottom:.7rem; }}

  /* Streamlit's own Deploy button: say what it does before someone clicks it. */
  [data-testid="stAppDeployButton"] {{ position: relative; }}
  [data-testid="stAppDeployButton"]:hover::after {{
      content: "Deploy publishes this app to Streamlit's public cloud. "
               "Don't use it — the sign-language videos must stay on this computer. "
               "This dashboard is for localhost only.";
      position: absolute; top: 2.3rem; right: 0; width: 20rem;
      background: {INK}; color: #fff; font-size: .78rem; line-height: 1.45;
      font-family: "Avenir Next", Avenir, sans-serif;
      padding: .6rem .7rem; border-radius: 4px; z-index: 9999;
      white-space: normal; text-align: left;
      box-shadow: 0 6px 20px rgba(0,0,0,.22);
  }}
</style>
"""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_config(path: str):
    return load_config(path)


@st.cache_data(show_spinner=False)
def get_subsets() -> dict:
    return dict(load_subsets())


@st.cache_data(show_spinner=False)
def get_metadata(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def results_fingerprint(results_dir: Path) -> str:
    """Name+mtime+size of every results file, so a finished run busts the cache."""
    return "|".join(
        f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
        for p in sorted(Path(results_dir).glob("results*.csv"))
    )


@st.cache_data(show_spinner=False)
def get_results(results_dir: str, fingerprint: str) -> pd.DataFrame | None:
    """Every grid in the directory, merged. `fingerprint` is cache-key only."""
    del fingerprint
    from spt.runner import load_all_results

    try:
        return load_all_results(Path(results_dir))
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_clip(kp_dir: str, clip_id: str):
    """Raw, untrimmed keypoints so frame i lines up with video frame i."""
    return load_clip(npz_path(Path(kp_dir), clip_id), trim=False)


@st.cache_data(show_spinner=False, max_entries=64)
def get_video_frame(video_path: str, frame_idx: int):
    import cv2

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def get_connections() -> dict:
    """Skeleton edges, read from MediaPipe rather than hand-listed."""
    try:
        import mediapipe as mp

        return {
            "pose": [(a + layout.POSE_START, b + layout.POSE_START)
                     for a, b in mp.solutions.pose.POSE_CONNECTIONS],
            "left_hand": [(a + layout.LHAND_START, b + layout.LHAND_START)
                          for a, b in mp.solutions.hands.HAND_CONNECTIONS],
            "right_hand": [(a + layout.RHAND_START, b + layout.RHAND_START)
                           for a, b in mp.solutions.hands.HAND_CONNECTIONS],
        }
    except Exception:
        return {"pose": [], "left_hand": [], "right_hand": []}


REGION_COLOR = {"face": SUPPORT, "pose": SIGNAL,
                "left_hand": RISK, "right_hand": RISK}


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_points(ax, coords_px, mask, keep, show_bones, point_scale=1.0):
    if show_bones:
        for region, edges in get_connections().items():
            for a, b in edges:
                if a in keep and b in keep and mask[a] and mask[b]:
                    ax.plot([coords_px[a, 0], coords_px[b, 0]],
                            [coords_px[a, 1], coords_px[b, 1]],
                            color=REGION_COLOR[region], linewidth=1.9 * point_scale,
                            alpha=.85, zorder=3, solid_capstyle="round")
    idx = np.array(sorted(keep), dtype=int)
    vis = idx[mask[idx]]
    if len(vis):
        ax.scatter(
            coords_px[vis, 0], coords_px[vis, 1],
            s=[(30 if layout.region_of(i) != "face" else 6) * point_scale for i in vis],
            c=[REGION_COLOR[layout.region_of(i)] for i in vis],
            zorder=4, edgecolors="white", linewidths=.5 * point_scale,
        )


def figure_over_video(frame_rgb, coords_norm, mask, keep, show_bones):
    """Keypoints drawn on the real video frame."""
    h, w = frame_rgb.shape[:2]
    px = coords_norm.copy()
    px[:, 0] *= w
    px[:, 1] *= h
    fig, ax = plt.subplots(figsize=(5.2, 5.2 * h / w), facecolor=CANVAS)
    ax.imshow(frame_rgb)
    draw_points(ax, px, mask, keep, show_bones)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    return fig


def figure_points_only(coords_norm, mask, keep, show_bones, bounds, aspect):
    """The same points with the video removed -- what the model actually gets."""
    fig, ax = plt.subplots(figsize=(5.2, 5.2 * aspect), facecolor=CANVAS)
    ax.set_facecolor(CANVAS)
    draw_points(ax, coords_norm, mask, keep, show_bones)
    x0, x1, y0, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    return fig


def clip_bounds(coords, mask, keep):
    idx = np.array(sorted(keep), dtype=int)
    pts, m = coords[:, idx, :2], mask[:, idx]
    if not m.any():
        return (0.0, 1.0, 0.0, 1.0)
    xs, ys = pts[..., 0][m], pts[..., 1][m]
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
    half = max(half, 1e-3) * 1.18
    return (cx - half, cx + half, cy - half, cy + half)


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
def render_header(head: explain.Headline | None, subsets: dict, n_runs: int):
    st.markdown(
        '<h1 class="masthead">Can a computer read the sign '
        "without recognising the signer?</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="lede">{explain.WHAT_THIS_IS}</div>',
                unsafe_allow_html=True)

    if head is None:
        st.markdown(
            '<div class="answer"><div class="line">No results yet. '
            "Run <code>make grid</code> — this panel fills in with the headline "
            "number as soon as the first experiments finish.</div></div>",
            unsafe_allow_html=True,
        )
        return

    provisional = (
        '<span class="pending">still running — numbers may shift</span>'
        if not head.complete else ""
    )
    signer_txt = (
        f'<span class="big leak">{head.signer_accuracy:.0%}</span> of the time'
        if not np.isnan(head.signer_accuracy) else "an amount not yet measured"
    )
    chance_txt = (
        f"A random guess would be right {head.signer_chance:.0%} of the time, "
        f"so identity is still coming through about "
        f"<strong>{head.times_chance:.0f}× more often than chance</strong>."
        if not np.isnan(head.signer_accuracy) else ""
    )

    st.markdown(
        f"""
<div class="answer">
  <div class="line">
    Just <span class="big keep">{head.n_points}</span> of the 543 tracked points
    are enough to name the sign
    <span class="big keep">{head.sign_accuracy:.0%}</span> of the time —
    tested on people the model had never seen.{provisional}
    <br><br>
    But those same {head.n_points} points still reveal <em>who</em> was signing
    {signer_txt}. {chance_txt}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    order = sorted(subsets.values(), key=lambda s: s.n_points)
    cells = "".join(
        f'<td class="{"hit" if s.n_points == head.n_points else ""}">{s.n_points}</td>'
        for s in order
    )
    st.markdown(
        f'<table class="ladder"><tr><td>keypoints tested:</td>{cells}</tr></table>'
        f'<div class="quiet" style="margin-top:.5rem">'
        f"Best accuracy of any subset was {head.best_sign_accuracy:.0%} "
        f"(<code>{head.best_subset}</code>). The highlighted {head.n_points}-point set "
        f"(<code>{head.subset}</code>) is the smallest that stays within "
        f"{explain.GOOD_ENOUGH_MARGIN:.0%} of it — that is "
        f"{head.reduction_pct:.0f}% fewer points. Based on {n_runs} training runs."
        f"</div>",
        unsafe_allow_html=True,
    )


def render_number_guide():
    with st.expander("What do these numbers mean?"):
        st.markdown(
            "".join(
                f"**{name}** — {what}  \n<span class='quiet'>{how}</span>\n\n"
                for name, what, how in explain.NUMBERS_GUIDE
            ),
            unsafe_allow_html=True,
        )
        st.markdown(explain.PROTOCOL_NOTE)
    with st.expander("What is LSA64?"):
        st.markdown(explain.WHAT_IS_LSA64)
    with st.expander("What does the “Deploy” button at the top right do?"):
        st.markdown(explain.DEPLOY_BUTTON_EXPLAINER)


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
def tab_watch(cfg, subsets, kp_dir, meta_csv):
    st.markdown("#### Watch what the model sees")
    st.markdown(explain.TAB_HELP["watch"])
    if not meta_csv.exists():
        st.info(f"No clip list yet at `{meta_csv}`. Run `make metadata`.")
        return

    df = get_metadata(str(meta_csv))
    c1, c2, c3, c4 = st.columns([3, 2, 2, 3])
    with c1:
        labels = df.drop_duplicates("sign_id").set_index("sign_id").sign_label.to_dict()
        sign = st.selectbox("Which sign", sorted(df.sign_id.unique()),
                            format_func=lambda s: f"{labels.get(s, '?')}  (#{s:02d})")
    sub_df = df[df.sign_id == sign]
    with c2:
        signer = st.selectbox("Which person", sorted(sub_df.signer_id.unique()),
                              format_func=lambda p: f"Person {p}")
    rep_df = sub_df[sub_df.signer_id == signer]
    with c3:
        rep = st.selectbox("Which attempt", sorted(rep_df.repetition.unique()),
                           format_func=lambda r: f"Attempt {r}")
    with c4:
        order = sorted(subsets, key=lambda n: subsets[n].n_points)
        subset_name = st.selectbox(
            "How many keypoints", order,
            index=order.index("all_543") if "all_543" in order else 0,
            format_func=lambda n: f"{subsets[n].n_points} points — {n}")

    row = rep_df[rep_df.repetition == rep].iloc[0]
    subset = subsets[subset_name]
    path = npz_path(kp_dir, row.clip_id)
    if not path.exists():
        st.info(f"Keypoints for `{row.clip_id}` not extracted yet. Run `make extract`.")
        return

    coords, mask, meta = get_clip(str(kp_dir), row.clip_id)
    keep = {int(i) for i in subset.indices}
    n_frames = coords.shape[0]

    opt1, opt2 = st.columns([3, 2])
    with opt1:
        frame = st.slider("Frame", 0, max(0, n_frames - 1), min(n_frames // 2, n_frames - 1))
    with opt2:
        show_bones = st.checkbox("Join the dots", value=True)

    video_path = Path(meta.get("source", ""))
    left, right = st.columns(2)

    with left:
        st.markdown("**The real video, with the keypoints drawn on it**")
        frame_rgb = get_video_frame(str(video_path), frame) if video_path.exists() else None
        if frame_rgb is None:
            st.info(
                "Video file not found, so only the keypoint view is available.\n\n"
                f"Expected at `{video_path}`."
            )
            aspect = 1.0
        else:
            fig = figure_over_video(frame_rgb, coords[frame], mask[frame], keep, show_bones)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            aspect = frame_rgb.shape[0] / frame_rgb.shape[1]
        st.markdown(
            '<div class="quiet">Use this to check the tracker is following the '
            "hands properly. The model never sees this picture.</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("**What the model actually receives**")
        bounds = clip_bounds(coords, mask, keep)
        fig = figure_points_only(coords[frame], mask[frame], keep, show_bones,
                                 bounds, aspect if frame_rgb is not None else 1.0)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        visible = int(mask[frame][np.array(sorted(keep), dtype=int)].sum())
        st.markdown(
            f'<div class="quiet">{visible} of {subset.n_points} points visible in '
            f"this frame. {subset.comment}</div>",
            unsafe_allow_html=True,
        )

    if st.button("Play this clip as an animation"):
        with st.spinner("Rendering…"):
            st.image(render_gif(coords, mask, keep, show_bones,
                                clip_bounds(coords, mask, keep),
                                meta.get("fps", 60)))


def tab_results(results_dir):
    st.markdown("#### Every experiment")
    st.markdown(explain.TAB_HELP["results"])
    res = get_results(str(results_dir), results_fingerprint(results_dir))
    if res is None:
        st.info(f"No results in `{results_dir}` yet. Run `make grid`.")
        return

    from spt.runner import aggregate

    c1, c2 = st.columns(2)
    tasks = c1.multiselect(
        "Show", sorted(res.task.unique()), default=sorted(res.task.unique()),
        format_func=lambda t: "Naming the sign" if t == "sign_recognition"
        else "Identifying the person")
    models = c2.multiselect("Model", sorted(res.model.unique()),
                            default=sorted(res.model.unique()))
    f = res[res.task.isin(tasks) & res.model.isin(models)]
    if f.empty:
        st.info("Nothing selected.")
        return

    agg = aggregate(f).rename(columns={
        "subset": "Keypoint set", "n_points": "Points",
        "n_face_points": "Face points", "split_kind": "Tested on",
        "model": "Model", "accuracy_mean": "Accuracy",
        "accuracy_std": "± std", "macro_f1_mean": "Macro-F1",
        "top3_mean": "Top-3", "eer_mean": "EER", "chance": "Chance",
        "accuracy_count": "Runs"})
    cols = ["Keypoint set", "Points", "Face points", "Tested on", "Model",
            "Accuracy", "± std", "Macro-F1", "Top-3", "EER", "Chance", "Runs"]
    st.dataframe(agg[cols].round(4), hide_index=True, width="stretch", height=430)
    st.download_button("Download these results as CSV",
                       f.to_csv(index=False), "results.csv", "text/csv")


def tab_tradeoff(results_dir):
    st.markdown("#### Reading the sign against recognising the signer")
    st.markdown(explain.TAB_HELP["tradeoff"])
    res = get_results(str(results_dir), results_fingerprint(results_dir))
    if res is None:
        st.info("Run `make grid` first.")
        return
    from spt.runner import aggregate

    agg = aggregate(res)
    tasks = agg.groupby("model").task.nunique()
    model = st.selectbox("Model", sorted(tasks[tasks == 2].index), key="trade_model")
    fig = tradeoff_figure(agg, model)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown(
        '<div class="quiet">Both lines are percentages of the same kind, so they '
        "share one vertical axis. Putting them on two separate axes would let the "
        "lines be slid against each other until they appear to cross wherever you "
        "like — and where they cross is the entire point.</div>",
        unsafe_allow_html=True,
    )


def tab_attacker(results_dir):
    """Worst-case attacker: the number a privacy claim must actually be based on."""
    st.markdown("#### How exposed is the signer?")
    st.markdown(explain.ATTACKER_EXPLAINER)
    res = get_results(str(results_dir), results_fingerprint(results_dir))
    if res is None:
        st.info("Run `make grid` first.")
        return

    from spt.analysis import attacker_sensitivity, attacker_summary, worst_case_attacker

    wc = worst_case_attacker(res)
    if wc.empty:
        st.info("No signer-identification runs yet.")
        return

    n_attackers = int(wc.attackers_tried.max())
    if n_attackers < 2:
        st.warning(
            f"Only **one** attacker has been run so far, so these are that "
            f"model's numbers rather than a worst case. Run `make attack` and "
            f"`make baseline` to train stronger adversaries on the same keypoints."
        )

    sens = attacker_sensitivity(res)
    if sens:
        c1, c2, c3 = st.columns(3)
        c1.metric("Weakest attacker, average", f"{sens['mean_weakest']:.1%}")
        c2.metric("Strongest attacker, average", f"{sens['mean_worst_case']:.1%}",
                  delta=f"{sens['mean_worst_case'] - sens['mean_weakest']:+.1%}",
                  delta_color="inverse")      # more identity recovered is worse
        c3.metric("Largest gap on one subset", f"{sens['max_spread']:.1%}",
                  help=f"on {sens['max_spread_subset']}")
        st.markdown(
            f'<div class="quiet">Swapping the attacker changes how much identity '
            f"comes out by <strong>{sens['mean_spread']:.1%} on average</strong>. "
            "Any privacy figure quoted from a single model is that model's limit, "
            "not the data's.</div>",
            unsafe_allow_html=True,
        )

    show = wc.rename(columns={
        "subset": "Keypoint set", "n_points": "Points",
        "weakest_signer_acc": "Weakest attacker", "weakest_attacker": "(model)",
        "worst_case_signer_acc": "Strongest attacker", "worst_case_attacker": "(model) ",
        "best_eer_for_attacker": "Best EER achieved", "spread": "Gap",
        "attackers_tried": "Attackers",
    })
    st.dataframe(
        show[["Keypoint set", "Points", "Weakest attacker", "(model)",
              "Strongest attacker", "(model) ", "Best EER achieved", "Gap",
              "Attackers"]].round(3),
        hide_index=True, width="stretch", height=430,
    )

    with st.expander("Can these attackers be compared with each other?"):
        st.markdown(explain.ATTACKER_COMPARABILITY)
        summary = attacker_summary(res).rename(columns={
            "model": "Attacker", "runs": "Runs", "splits": "Splits",
            "seeds": "Seeds", "n_train": "Training clips", "epochs": "Epochs",
            "test_acc": "Signer identified"})
        st.dataframe(
            summary[["Attacker", "Signer identified", "Training clips", "Runs",
                     "Splits", "Seeds", "Epochs"]].round(3),
            hide_index=True, width="stretch")

    fig, ax = plt.subplots(figsize=(10, 5.0), facecolor=CANVAS)
    ax.set_facecolor(CANVAS)
    xs = range(len(wc))
    ax.plot(xs, wc.weakest_signer_acc, color=SIGNAL, marker="o", linewidth=2,
            markersize=6, label="Weakest attacker tried",
            markeredgecolor=CANVAS, markeredgewidth=1.4)
    ax.plot(xs, wc.worst_case_signer_acc, color=RISK, marker="D", linewidth=2,
            markersize=6, label="Strongest attacker tried",
            markeredgecolor=CANVAS, markeredgewidth=1.4)
    ax.fill_between(xs, wc.weakest_signer_acc, wc.worst_case_signer_acc,
                    color=RISK, alpha=0.10)
    chance = float(res[res.task == "signer_id"].chance.iloc[0])
    ax.axhline(chance, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(wc) - 0.5, chance, "  random guess", color=INK_SOFT, fontsize=8,
            va="center")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r.subset}  ({int(r.n_points)})" for r in wc.itertuples()],
                       fontsize=7.5, rotation=38, ha="right",
                       rotation_mode="anchor", color=INK_SOFT)
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(True, color=RULE, linewidth=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.set_ylabel("How often the signer was identified", color=INK_SOFT)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2,
                    frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_SOFT)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown(
        '<div class="quiet">The shaded band is the range between the weakest and '
        "strongest attacker on identical keypoints. A wide band means that set's "
        "privacy is unresolved.</div>",
        unsafe_allow_html=True,
    )


def tab_emails():
    """Outlook-style composer and archive for the weekly supervisor updates.

    Drafting only. There is no send path, no SMTP, no network call -- "Mark as
    sent" records that *you* sent it from your own mail client.
    """
    import datetime as dt

    from spt import progress_emails as pe

    st.markdown("#### Weekly progress emails to your professor")
    mails = pe.load_all()
    if not mails:
        st.info("No drafts yet in `drafts/emails/`.")
        return

    summary = pe.progress_summary(mails)
    due = pe.next_unsent(mails)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weekly updates", summary["total"])
    c2.metric("Sent", summary["sent"])
    c3.metric("Ready to send", summary["ready"])
    c4.metric("Not written yet", summary["scaffold"])

    if summary["overdue"]:
        st.warning(f"{summary['overdue']} draft(s) past their date and not yet sent.")

    st.markdown(
        '<div class="quiet">This is a drafting tool. Nothing is emailed from here — '
        "“Mark as sent” just records that you sent it yourself. Copy the text into "
        "Outlook and read it before it goes.</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 2.4])

    with left:
        st.markdown("**Inbox**")
        labels = []
        for m in mails:
            icon = "✓" if m.is_sent else ("✎" if m.status == pe.STATUS_DRAFT else "·")
            labels.append(f"{icon}  Week {m.week} — {m.date.strftime('%d %b')}")
        default = mails.index(due) if due in mails else 0
        choice = st.radio("Week", range(len(mails)), index=default,
                          format_func=lambda i: labels[i], label_visibility="collapsed")
        mail = mails[choice]

    with right:
        if mail.is_scaffold:
            st.markdown(
                f'<div class="mail-flag">Not written yet — outline only. '
                f"Generated for real in the week of "
                f"{mail.date.strftime('%d %B %Y')}, from whatever has actually "
                f"happened by then.</div>",
                unsafe_allow_html=True,
            )
        elif mail.is_sent:
            st.markdown(
                f'<div class="mail-sent">Sent {mail.sent_at.replace("T", " ")}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
<div class="mail-head">
  <div class="mail-row"><span class="mail-k">To</span><span class="mail-v">{mail.to}</span></div>
  <div class="mail-row"><span class="mail-k">Cc</span><span class="mail-v">{mail.cc or "—"}</span></div>
  <div class="mail-row"><span class="mail-k">Subject</span><span class="mail-v"><strong>{mail.subject}</strong></span></div>
  <div class="mail-row"><span class="mail-k">Date</span><span class="mail-v">{mail.date.strftime("%A, %d %B %Y")}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )

        edited = st.text_area("Message", value=mail.body.strip(), height=430,
                              label_visibility="collapsed", key=f"body_{mail.week}")

        b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
        if b1.button("Save draft", key=f"save_{mail.week}"):
            mail.body = edited
            if mail.status == pe.STATUS_SCAFFOLD and edited.strip() != mail.body.strip():
                mail.status = pe.STATUS_DRAFT
            pe.save(mail)
            st.success(f"Saved to {mail.path.relative_to(REPO_ROOT)}")

        if b2.button("Copy for Outlook", key=f"copy_{mail.week}"):
            st.session_state[f"show_copy_{mail.week}"] = True

        if not mail.is_sent:
            if b3.button("Mark as sent", key=f"sent_{mail.week}",
                         disabled=mail.is_scaffold):
                mail.body = edited
                pe.mark_sent(mail)
                st.success(f"Recorded as sent {dt.date.today().isoformat()}.")
                st.rerun()
        else:
            b3.button("Already sent", key=f"re_{mail.week}", disabled=True)

        b4.markdown(
            f'<div class="quiet" style="padding-top:.5rem">{len(edited.split())} words'
            f'{" · " + mail.covers if mail.covers else ""}</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.get(f"show_copy_{mail.week}"):
            st.code(f"Subject: {mail.subject}\n\n{edited.strip()}\n", language=None)
            st.caption("Select all and copy, then paste into Outlook.")


def confusion_noun(stem: str) -> str:
    """What one row of a confusion matrix is, from its run's file name."""
    return "signer" if "__signer_id_" in stem else "sign"


def tab_confusion(results_dir):
    st.markdown("#### What gets mistaken for what")
    st.markdown(explain.TAB_HELP["confusion"])
    conf_dir = Path(results_dir) / "confusion"
    files = sorted(conf_dir.glob("*.npy")) if conf_dir.exists() else []
    if not files:
        st.info(f"No confusion matrices in `{conf_dir}` yet. Run `make grid`.")
        return

    choice = st.selectbox("Which experiment", [f.stem for f in files],
                          format_func=lambda s: s.replace("__", "  ·  "))
    cm = np.load(conf_dir / f"{choice}.npy")
    noun = confusion_noun(choice)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.4, 6.2), facecolor=CANVAS)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlabel("What the model guessed", color=INK_SOFT)
    ax.set_ylabel(f"The true {noun}", color=INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=7, length=0)
    for s in ax.spines.values():
        s.set_color(RULE)
    fig.colorbar(im, ax=ax, fraction=.045, label=f"share of that {noun}'s clips")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    c1, c2 = st.columns(2)
    c1.metric("Correct overall", f"{np.trace(cm) / max(1, cm.sum()):.1%}")
    c2.metric(f"Different {noun}s", cm.shape[0])


def tradeoff_figure(agg: pd.DataFrame, model: str):
    d = agg[agg.model == model]
    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor=CANVAS)
    ax.set_facecolor(CANVAS)

    for kind, color, marker, label in [
        ("leave_signers_out", SIGNAL, "o", "Names the sign (people never seen before)"),
        ("held_out_repetitions", SUPPORT, "s", "Names the sign (same people, new attempt)"),
    ]:
        sel = d[(d.task == "sign_recognition") & (d.split_kind == kind)]
        if sel.empty:
            continue
        g = sel.groupby("n_points").accuracy_mean.mean().reset_index().sort_values("n_points")
        ax.plot(g.n_points, g.accuracy_mean, color=color, marker=marker, linewidth=2,
                markersize=7, label=label, markeredgecolor=CANVAS, markeredgewidth=1.5)

    ident = d[d.task == "signer_id"]
    if not ident.empty:
        g = ident.groupby("n_points").accuracy_mean.mean().reset_index().sort_values("n_points")
        ax.plot(g.n_points, g.accuracy_mean, color=RISK, marker="D", linewidth=2,
                markersize=7, label="Identifies the person (we want this low)",
                markeredgecolor=CANVAS, markeredgewidth=1.5)
        c = float(ident.chance.iloc[0])
        ax.axhline(c, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(ax.get_xlim()[1], c, "  random guess", color=INK_SOFT,
                fontsize=8, va="center")

    pts = sorted(d.n_points.unique())
    names = {int(p): d[d.n_points == p].subset.iloc[0] for p in pts}
    ax.set_xscale("log")
    ax.set_xticks(pts)
    ax.set_xticklabels([f"{p}  {names[p]}" for p in pts], fontsize=7.5,
                       rotation=40, ha="right", rotation_mode="anchor", color=INK_SOFT)
    ax.minorticks_off()
    ax.set_ylim(-.03, 1.03)
    # Formatter, not set_yticklabels: the latter pins labels to whatever ticks
    # happen to exist at call time, so a later autoscale silently mislabels them.
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(True, color=RULE, linewidth=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.set_xlabel("Number of keypoints the model was given  (fewer ← → more)",
                  color=INK_SOFT)
    ax.set_ylabel("How often it was right", color=INK_SOFT)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
                    frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_SOFT)
    fig.tight_layout()
    return fig


def render_gif(coords, mask, keep, show_bones, bounds, fps) -> bytes:
    from PIL import Image

    frames, step = [], max(1, coords.shape[0] // 60)
    for t in range(0, coords.shape[0], step):
        fig = figure_points_only(coords[t], mask[t], keep, show_bones, bounds, 1.0)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=CANVAS, bbox_inches="tight", dpi=78)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    out = io.BytesIO()
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:],
                   duration=max(20, int(1000 * step / max(fps, 1))), loop=0)
    return out.getvalue()


# --------------------------------------------------------------------------
def render_version_badge() -> None:
    """Bottom-right corner: which build of the code this page is running.

    Streamlit re-runs this script on every interaction but keeps `spt` as it
    was imported at start-up, so a dashboard left running shows old code
    after an update. The badge turns orange and says so when that happens.
    """
    import html

    from spt.buildinfo import build_info

    info = build_info()
    cls = "build-badge stale" if info.stale else "build-badge"
    st.markdown(f'<div class="{cls}">{html.escape(info.label())}</div>',
                unsafe_allow_html=True)


def main() -> None:
    load_env()
    st.markdown(CSS, unsafe_allow_html=True)
    render_version_badge()

    cfg_files = sorted(p.name for p in (REPO_ROOT / "configs").glob("*.yaml")
                       if p.name not in {"subsets.yaml", "face_regions.yaml"})
    default_idx = cfg_files.index("default.yaml") if "default.yaml" in cfg_files else 0
    cfg_name = st.sidebar.selectbox("Experiment config", cfg_files, index=default_idx)
    st.sidebar.markdown(
        '<div class="quiet">Videos, pictures and keypoints never leave this computer. '
        "Only drafting the paper and looking up papers use the internet.</div>",
        unsafe_allow_html=True)
    cfg = get_config(f"configs/{cfg_name}")

    kp_dir = cfg.paths.resolve("keypoints_dir")
    meta_csv = cfg.paths.resolve("metadata_csv")
    results_dir = cfg.paths.resolve("results_dir")
    subsets = get_subsets()

    res = get_results(str(results_dir), results_fingerprint(results_dir))
    head = None
    n_runs = 0
    if res is not None and len(res):
        from spt.runner import aggregate

        n_runs = len(res)
        primary = "bigru" if "bigru" in set(res.model) else sorted(res.model)[0]
        head = explain.compute_headline(aggregate(res), model=primary)

    # A navigation bar across the top, one page per section. These used to be
    # st.tabs below the headline, which hid them twice over: a reader had to
    # scroll past the whole header to find them, and Streamlit scrolls tabs
    # that overflow the width without any affordance, so the last one
    # (the progress emails) was easy to never see at all.
    def overview():
        render_header(head, subsets, n_runs)
        render_number_guide()

    def watch():
        tab_watch(cfg, subsets, kp_dir, meta_csv)

    def rounds():
        studio.rounds_page(results_dir)

    def tradeoff():
        studio.tradeoff_page(results_dir)
        with st.expander("The original figure, for every model"):
            tab_tradeoff(results_dir)

    def sources():
        studio.sources_page(results_dir)

    def paper():
        studio.paper_page(results_dir)

    def exposure():
        tab_attacker(results_dir)

    def results():
        tab_results(results_dir)

    def confusions():
        tab_confusion(results_dir)

    def emails():
        tab_emails()

    page = {
        "rounds": st.Page(rounds, title="Rounds", url_path="rounds", default=True),
        "tradeoff": st.Page(tradeoff, title="Trade-off", url_path="tradeoff"),
        "sources": st.Page(sources, title="Sources", url_path="sources"),
        "paper": st.Page(paper, title="Research paper", url_path="paper"),
        "glossary": st.Page(studio.glossary_page, title="Glossary", url_path="glossary"),
        "emails": st.Page(emails, title="Progress emails", url_path="emails"),
    }
    more = [
        st.Page(overview, title="Overview", url_path="overview"),
        st.Page(watch, title="Watch a signer", url_path="watch"),
        st.Page(exposure, title="Signer exposure", url_path="exposure"),
        st.Page(results, title="All results", url_path="results"),
        st.Page(confusions, title="Confusions", url_path="confusions"),
    ]
    studio.PAGES.update(page)
    # An empty group name puts its pages straight on the bar; "More" is a menu.
    st.navigation({"": list(page.values()), "More": more}, position="top").run()


if __name__ == "__main__":
    main()
