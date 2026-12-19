"""The studio's pages: Rounds, Trade-off, Sources, Research Paper, Glossary.

A layer over finished results. Nothing here trains a model or computes a
metric; running a round hands over to the same scripts `make grid` uses.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from spt.config import load_config
from spt.studio import live, paper as paper_mod, paper_page as layout_mod, sources as src, writer
from spt.studio.glossary import load_glossary, tip_text
from spt.studio.paper import AI_DRAFT, APPROVED, SECTIONS, Paper
from spt.studio.plan import Kind, advice, kinds, next_step
from spt.studio.review import Review, best_first
from spt.studio.rounds import ROUNDS_DIR, Round, load_rounds, pct
from spt.studio.sources import AUTO, ME, Library, LookupFailed, Source
from spt.studio.store import STATE_DIR, load_settings, read_json, save_setting, write_json

from . import components as ui

#: Streamlit pages by name, filled in by dashboard.main() so pages can link.
PAGES: dict = {}

CSS = """<style>
  .pbadge { display:inline-block; font-size:.78rem; border-radius:4px; padding:.1rem .5rem;
    border:1px solid #b9c0c9; color:#5a626e; margin-right:.4rem; }
  .pbadge.ai { background:#fff3d6; border-color:#e5bb55; color:#6b4a00; }
  .pbadge.ok { background:#e7f5e9; border-color:#8fcf9b; color:#00600f; }
  .pbadge.warn { background:#fdf1f1; border-color:#e7a3a3; color:#a81f20; }
  .para { font-family:Charter,"Iowan Old Style",Georgia,serif; font-size:1.1rem;
    line-height:1.62; max-width:72ch; color:#10151c; margin:.35rem 0 .2rem; }
  .para a { color:#1c5cae; } .para ins { background:#d9f2de; text-decoration:none; }
  .para del { background:#fbe3e3; color:#8a5a5a; }
  .needs { background:#fdf1f1; color:#a81f20; padding:0 .25rem; border-radius:3px; }
  .ptitle { font-weight:600; font-size:1.08rem; line-height:1.35; }
  .ptitle a { color:#10151c; } .pmeta { color:#5a626e; font-size:.9rem; margin:.1rem 0 .4rem; }
  .pbody { max-width:78ch; line-height:1.5; }
  .psec { font-size:1.35rem; font-weight:600; border-bottom:1px solid #dfe3e8;
    padding-bottom:.25rem; margin-top:1.2rem; }
  .sticker { float:right; margin:.15rem .3rem .5rem 1rem; padding:.34rem .8rem .36rem .62rem;
    position:relative; overflow:hidden; transform:rotate(2.5deg); white-space:nowrap;
    font-weight:650; font-size:.92rem; color:#3b2500; background:#ffcf3f;
    border:3px solid #fff; border-radius:11px 11px 11px 4px;
    box-shadow:0 0 0 1px #d9a514, 0 2px 5px rgba(59,37,0,.28);
    animation:sticker-glow 2.4s ease-in-out infinite; }
  .sticker::before { content:"★"; margin-right:.35em; }
  .sticker::after { content:""; position:absolute; inset:0 auto 0 0; width:42%;
    background:linear-gradient(100deg, transparent, rgba(255,255,255,.85), transparent);
    transform:translateX(-120%); animation:sticker-shine 2.4s ease-in-out infinite; }
  @keyframes sticker-glow { 50% { background:#ffe07a;
    box-shadow:0 0 0 1px #d9a514, 0 2px 5px rgba(59,37,0,.2), 0 0 18px 5px rgba(255,190,20,.75); } }
  @keyframes sticker-shine { 35%, 100% { transform:translateX(340%); } }
  @media (prefers-reduced-motion: reduce) { .sticker, .sticker::after { animation:none; } }
  @media (max-width:640px) { .sticker { float:none; display:inline-block; margin:.2rem 0 .6rem; } }
  .preview { clear:right; border-left:3px solid #dfe3e8; padding:.05rem 0 .05rem .9rem;
    margin:.7rem 0 .5rem; max-width:78ch; line-height:1.5; }
  .preview.strong { border-color:#e0a800; } .preview b { font-weight:600; }
  .preview ul { margin:.2rem 0 .35rem; padding-left:1.1rem; }
  .preview li { margin:.12rem 0; } .preview p { margin:.2rem 0; }
  .st-key-guide [class*="st-key-kind_"] button { min-height:4.1rem; padding:.3rem .4rem; }
  .st-key-guide [class*="st-key-kind_"] button * { white-space:normal; overflow:visible;
    text-overflow:clip; line-height:1.25; }
</style>"""


# -------------------------------------------------------------------- loading
def _stamp(results_dir: Path) -> str:
    files = [*results_dir.glob("results*.csv"),
             *(results_dir / ROUNDS_DIR).glob("*/status.json")]
    return "|".join(f"{p}:{p.stat().st_mtime_ns}" for p in sorted(files))


@st.cache_data(show_spinner=False)
def _rounds(results_dir: str, stamp: str, settings: dict) -> list[Round]:
    del stamp
    return load_rounds(Path(results_dir), settings)


def shown_rounds(results_dir: Path, settings: dict) -> tuple[list[Round], list[Round]]:
    """(rounds shown on cards and the curve, every round including other models)."""
    every = _rounds(str(results_dir), _stamp(Path(results_dir)), settings)
    return [r for r in every if r.model == settings["rounds"]["primary_model"]], every


def _label(r: Round, locked: list[str]) -> str:
    extra = ", quick check" if r.quick else ", in your paper" if r.id in locked else ""
    when = f", {r.finished[:16].replace('T', ' ')}" if r.finished else ""
    return f"{r.title} ({r.n_points} points{extra}{when})"


def _money(x: float) -> str:
    return "less than $0.01" if x < .01 else f"about ${x:.2f}"


# ----------------------------------------------------------------- Rounds page
def rounds_page(results_dir: Path) -> None:
    settings, paper = load_settings(), Paper()
    rounds, _ = shown_rounds(results_dir, settings)
    st.html(CSS)
    st.markdown("#### Rounds")
    running = live.running(results_dir)

    if not running:
        _guide(results_dir, rounds, paper, settings)
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    if running:
        right.button("Run a new round", disabled=True, width="stretch")
    else:
        with right.popover("Run a new round", width="stretch", type="primary"):
            _new_round_form(results_dir, settings)
    if running:
        left.markdown("A round is running. You can leave this page; it keeps going.")
        _watch(running["dir"], results_dir, rounds)
        return
    if _failed_run(results_dir, rounds):
        return
    if not rounds:
        st.info("No finished rounds yet. Press “Run a new round” to make the first one.")
        return

    ids = [r.id for r in reversed(rounds)]
    by_id = {r.id: r for r in rounds}
    if st.session_state.get("round_pick") not in by_id:
        st.session_state["round_pick"] = _first_round(rounds)
    with left:
        pick = st.selectbox("Round", ids, key="round_pick",
                            format_func=lambda i: _label(by_id[i], paper.locked))
    r = by_id[pick]
    ui.flow_chart(r.subset, ui.saved_steps(r), r.id, ui.mini_curve(rounds, r.id),
                  scores={"sign": r.sign_acc, "who": r.signer_acc,
                          "signChance": r.sign_chance, "whoChance": r.signer_chance},
                  replay=1 + st.session_state.get("replay", 0))
    if st.button("Replay the animation", type="tertiary", icon=":material/replay:"):
        st.session_state["replay"] = st.session_state.get("replay", 0) + 1
        st.rerun()
    ui.report_card(ui.card_data(r, rounds, settings, paper.is_locked(r.id)))
    _lock_controls(r, rounds, paper, settings)
    _finding_popup(paper)


def _open_round(round_id: str) -> None:
    st.session_state["round_pick"] = round_id


def _start_full(subset: str, results_dir: Path, settings: dict) -> None:
    try:
        live.start(live.new_run(subset, "full", "lsa64", settings, results_dir))
    except live.RoundError as e:
        st.toast(str(e))


def _mark(k: Kind) -> str:
    return ":green[:material/check_circle:]" if k.enough else ":material/radio_button_unchecked:"


def _guide(results_dir: Path, rounds: list[Round], paper: Paper, settings: dict) -> None:
    """What to do next, and a check mark for every type with enough rounds."""
    every = kinds(rounds, paper.locked, settings)
    core, extra = [k for k in every if k.core], [k for k in every if not k.core]
    step, plan = next_step(every, settings), settings["plan"]
    with st.container(border=True, key="guide"):
        a, b = st.columns([3.4, 1], vertical_alignment="center")
        a.markdown(f"**Next step:** {step.text}")
        if step.action == "run":
            b.button("Start this round", type="primary", width="stretch", key="guide_go",
                     on_click=_start_full, args=(step.kind.subset, results_dir, settings),
                     help=_minutes(results_dir, settings, "lsa64", step.kind.subset, "full"))
        elif step.action == "lock":
            b.button(f"Open {step.kind.title}", type="primary", width="stretch", key="guide_go",
                     on_click=_open_round, args=(step.kind.round_id,))
        for col, k in zip(st.columns(len(core), gap="small"), core):
            col.button(f"{_mark(k)} {k.title}", key=f"kind_{k.subset}", width="stretch",
                       on_click=_open_round, args=(k.round_id,), disabled=not k.round_id,
                       help=f"{k.n_points} points. {k.about}")
            col.caption(("**In your paper**" if k.in_paper else k.state), text_alignment="center")
        done, used = sum(k.enough for k in core), sum(k.in_paper for k in core)
        st.caption(f"A green check means that type has enough rounds. {done} of {len(core)} "
                   f"suggested types have enough, and {used} of {len(core)} are in your paper.")
        with st.expander("How many rounds should I do?"):
            _how_many(core, extra, plan)


def _how_many(core: list[Kind], extra: list[Kind], plan: dict) -> None:
    need, most = plan["full_rounds_enough"], plan["full_rounds_most"]
    total = len(core) + len(extra)
    st.markdown(
        "| | Minimum | Good | Maximum |\n|---|---|---|---|\n"
        f"| **Full rounds of each type** | {need} | {need} | {most} |\n"
        f"| **Quick checks of each type** | 0 | 0 | {plan['quick_checks_most']} |\n"
        f"| **Different types in your paper** | {plan['paper_types_min']} | {len(core)} | {total} |")
    st.markdown(
        f"**Why {need} full round is enough:** one full round already repeats the test on every "
        "split of people and signs, with three random starts each. A second one uses the same "
        "random starts, so it only checks that the computer gives the same answer.\n\n"
        "**When to switch:** as soon as a type has its green check, move to the next one, even "
        "if you don’t like the score. Running again until a number looks better would make the "
        "paper unfair.\n\n"
        "**Quick checks:** only for trying an idea. They don’t count toward the check mark and "
        "can’t go in the paper.")
    st.markdown("**Optional types**, only if you want to write about them:")
    st.markdown("\n".join(f"- {_mark(k)} **{k.title}** ({k.n_points} points): {k.about}"
                          + (" *In your paper.*" if k.in_paper else "") for k in extra))


def _first_round(rounds: list[Round]) -> str:
    """Open on the newest round run from the app, else the smallest good one."""
    app = [r for r in rounds if r.finished]
    return (app or rounds)[-1].id


def _new_round_form(results_dir: Path, settings: dict) -> None:
    datasets = list(settings["rounds"]["base_configs"])
    dataset = (st.selectbox("Dataset", datasets, format_func=str.upper)
               if len(datasets) > 1 else datasets[0])
    rounds, _ = shown_rounds(results_dir, settings)
    every = {k.subset: k for k in kinds(rounds, Paper().locked, settings, dataset)}
    need = settings["plan"]["full_rounds_enough"]
    st.caption(f"Do {need} full round of each type, then move on. A ✓ means that type already "
               "has enough.")
    subset = st.selectbox("Keypoints to keep", list(every), key="new_subset", format_func=lambda k: (
        f"{'✓ ' if every[k].enough else ''}{every[k].title} ({every[k].n_points} points)"
        f"{'' if every[k].core else ', optional'}"))
    kind = every[subset]
    st.caption(f"{kind.about} **Done so far:** {kind.full} full, {kind.quick} quick. "
               f"{advice(kind)}")
    times = {p: _minutes(results_dir, settings, dataset, subset, p) for p in live.PRESETS}
    preset = st.radio("How thorough?", live.PRESETS, key="new_preset", format_func={
        "quick": "Quick check", "full": "Full round"}.get, captions=[
            f"One split, one seed. {times['quick']} Just for exploring: it can’t go in the "
            "paper.", f"Every split and seed. {times['full']} Can go in the paper."])
    if st.button("Start the round", type="primary"):
        try:
            live.start(live.new_run(subset, preset, dataset, settings, results_dir))
        except live.RoundError as e:
            st.error(str(e))
        else:
            st.rerun()


def _minutes(results_dir: Path, settings: dict, dataset: str, subset: str,
             preset: str) -> str:
    """How long a run should take, from how long this subset took before."""
    path = Path(results_dir) / "results.csv"
    if not path.exists():
        return ""
    d = pd.read_csv(path, usecols=["subset", "model", "train_seconds"])
    d = d[(d.model == settings["rounds"]["primary_model"]) & (d.subset == subset)]
    if d.empty:
        return ""
    cfg = load_config(settings["rounds"]["base_configs"][dataset])
    n = 2 if preset == "quick" else sum(live.count_runs(cfg))
    minutes = n * d.train_seconds.median() / 60
    return f"About {max(1, round(minutes))} min."


@st.fragment(run_every=1.0)
def _watch(run_dir: str, results_dir: Path, rounds: list[Round]) -> None:
    """The flow chart of a running round, refreshed every second."""
    status = live.read_status(Path(run_dir))
    ui.flow_chart(status["subset"], status["steps"], status["run_id"], ui.mini_curve(rounds),
                  live=True, error=status["error"], key="flow_live")
    if status["state"] == "done":
        new, _ = shown_rounds(results_dir, load_settings())
        mine = [r.id for r in new if r.id.startswith(status["run_id"])]
        if mine:
            st.session_state["round_pick"] = mine[0]
        st.rerun()
    if status["state"] == "failed":
        st.rerun()
    if st.button("Stop this round"):
        live.stop(Path(run_dir))
        st.rerun()


def _failed_run(results_dir: Path, rounds: list[Round]) -> bool:
    """Show the last run if it failed and nobody has closed it yet."""
    runs = live.all_runs(results_dir)
    if not runs or runs[-1][1].get("state") != "failed" or runs[-1][1].get("closed"):
        return False
    run_dir, status = runs[-1]
    ui.flow_chart(status["subset"], status["steps"], status["run_id"], ui.mini_curve(rounds),
                  error=status["error"], key="flow_failed")
    a, b, _ = st.columns([1, 1, 3])
    again = a.button("Try again", type="primary", width="stretch")
    if again or b.button("Close", width="stretch"):
        write_json(run_dir / "status.json", status | {"closed": True})
        if again:
            live.start(live.new_run(status["subset"], status["preset"], status["dataset"],
                                    load_settings(), results_dir))
        st.rerun()
    log = run_dir / "log.txt"
    if log.exists():
        with st.expander("Technical details"):
            st.code("".join(log.read_text().splitlines(keepends=True)[-25:]), language=None)
    return True


def _lock_controls(r: Round, rounds: list[Round], paper: Paper, settings: dict) -> None:
    a, b = st.columns([1, 3], vertical_alignment="center")
    if paper.is_locked(r.id):
        if a.button("Unlock this round", width="stretch", icon=":material/lock_open:"):
            with st.spinner("Taking this round out of the paper…"):
                paper.unlock(r.id, rounds, Library(), settings)
            st.toast("Taken out of the paper.")
            st.rerun()
        b.page_link(PAGES["paper"], label="Read it in your paper") if PAGES else None
        return
    if r.quick and not settings["rounds"]["allow_locking_quick_checks"]:
        a.button("Lock in this round", disabled=True, width="stretch", icon=":material/lock:")
        b.caption("A quick check is too small to put in the paper. Run the full round first.")
        return
    library = Library()
    go = a.button("Lock in this round", type="primary", width="stretch", icon=":material/lock:")
    ok, why = writer.ai_status(settings)
    spent = writer.Ledger().month_total()
    if ok:
        cost = paper.estimate(r, rounds, library, settings)
        b.caption(f"Adds it to your paper. Writing the update costs {_money(cost)}; you have "
                  f"used \\${spent:.2f} of \\${settings['writer']['monthly_cap_usd']:.2f} this "
                  "month. Only numbers, settings and source details are sent.")
    else:
        b.caption(f"Adds it to your paper. {why} Plain template text will be used, free.")
    if go:
        lock_in(r, rounds, paper, library, settings)
        st.rerun()


def lock_in(r: Round, rounds: list[Round], paper: Paper, library: Library,
            settings: dict) -> None:
    """Everything that follows a lock: write, then look for related papers."""
    with st.status("Adding this round to your paper", expanded=True) as box:
        st.write("Writing the Methods, Results and Discussion…")
        out = paper.lock(r, rounds, library, settings)
        st.write("Looking for related papers on Semantic Scholar, arXiv and ACL Anthology…")
        found = search_papers(r, library, settings)
        box.update(label="Done", state="complete")
    st.session_state["lock_note"] = {
        "note": out.note, "usd": out.usd, "added": [s.title for s in found["added"]],
        "suggested": len(found["suggested"]), "problems": found["problems"]}


def search_papers(r: Round, library: Library, settings: dict) -> dict:
    found = paper_mod.search_after_lock(r, library, settings,
                                        os.environ.get("SEMANTIC_SCHOLAR_API_KEY", ""))
    if found["added"]:
        writer.summarise(found["added"], settings)
        library.save()
    return found


def _finding_popup(paper: Paper) -> None:
    f = paper.open_finding()
    if f and st.session_state.get("finding_shown") != f["id"]:
        st.session_state["finding_shown"] = f["id"]
        _finding_dialog(f["id"])


@st.dialog("New finding", width="medium")
def _finding_dialog(finding_id: str) -> None:
    paper = Paper()
    f = next((x for x in paper.d["findings"] if x["id"] == finding_id), None)
    if f is None or f["status"] != "new":
        st.rerun()
    _finding_body(f, paper, "dialog")
    note = st.session_state.get("lock_note")
    if note:
        st.divider()
        if note["note"]:
            st.caption(f"Template text was used this time. {note['note']}".replace("$", "\\$"))
        elif note["usd"]:
            st.caption(f"The update is written and cost \\${note['usd']:.3f}.")
        if note["added"]:
            st.caption("Added to your sources after checking each link: "
                       + "; ".join(f"“{t}”" for t in note["added"]) + ".")
        if note["suggested"]:
            st.caption(f"{note['suggested']} more are waiting for your review in Sources.")
        for p in note["problems"]:
            st.caption(f"Not searched: {p}")


def _finding_body(f: dict, paper: Paper, where: str) -> None:
    s = Library().get(f["source_key"]) if f["source_key"] else None
    link = (f'<p class="pbody">This connects to <a href="sources?paper={s.key}" '
            f'target="_self">{html.escape(s.title)}</a> because {_esc(f["because"])}</p>'
            if s and f["because"] else "")
    st.html(f'<p class="para">{html.escape(f["headline"])}</p>{link}')
    a, b, _ = st.columns([1.2, 1, 1.2])
    if a.button("Add to draft", type="primary", key=f"add_{where}_{f['id']}", width="stretch"):
        paper.answer_finding(f["id"], True)
        st.rerun()
    if b.button("Dismiss", key=f"no_{where}_{f['id']}", width="stretch"):
        paper.answer_finding(f["id"], False)
        st.rerun()


def _esc(text: str) -> str:
    return html.escape(paper_mod._lower_first(text))


# -------------------------------------------------------------- Trade-off page
def tradeoff_page(results_dir: Path) -> None:
    settings, paper = load_settings(), Paper()
    rounds, _ = shown_rounds(results_dir, settings)
    st.markdown("#### The trade-off curve")
    st.markdown("Each point is one round. You want the blue line high and the orange line "
                "close to the dashed one. Hover over a point to see its report card.")
    if not rounds:
        st.info("No finished rounds yet. Run one on the Rounds page.")
        return
    ui.tradeoff_curve(ui.curve_data(rounds, settings, paper.locked))
    with st.expander("The numbers as a table"):
        st.dataframe(pd.DataFrame([{
            "Round": r.title, "Keypoints": r.n_points, "Sign accuracy": pct(r.sign_acc),
            "Signer ID": pct(r.signer_acc), "Strongest model on signer": pct(r.strongest_acc),
            "Guessing the signer": pct(r.signer_chance),
            "Type": "Quick check" if r.quick else "Full round",
            "In paper": "Yes" if paper.is_locked(r.id) else "No"}
            for r in sorted(rounds, key=lambda r: r.n_points)]), hide_index=True)


# ---------------------------------------------------------------- Sources page
def sources_page(results_dir: Path) -> None:
    settings, library, paper = load_settings(), Library(), Paper()
    st.html(CSS)
    st.markdown("#### Sources")
    st.markdown("The only papers your draft is allowed to cite. Every link here was opened "
                "and matched to the paper’s title.")
    with st.form("add_paper", clear_on_submit=True, border=False):
        a, b = st.columns([4, 1], vertical_alignment="bottom")
        ref = a.text_input("Add a paper", placeholder="Paste a DOI, or an arXiv or ACL "
                           "Anthology link")
        if b.form_submit_button("Add paper", width="stretch", type="primary") and ref:
            _add_by_reference(ref, library, settings)
    if msg := st.session_state.pop("source_msg", None):
        st.success(msg)

    waiting = best_first(library.suggested)
    strong = sum(r.strong for _, r in waiting)
    labels = [f"In your sources ({len(library.sources)})",
              f"Suggested, needs my review ({len(waiting)})"
              + (f" :material/star: {strong}" if strong else "")]
    # The counts are in the labels, so a change makes new tabs: reopen the one in use.
    tabs = st.tabs(labels, default=labels[st.session_state.get("sources_tab", 0)])
    cited = {k for name in SECTIONS for p in paper.section(name)
             for k in writer.cited_keys(p["text"])}
    with tabs[0]:
        wanted = st.query_params.get("paper", "")
        for s in sorted(library.sources, key=lambda s: s.key != wanted):
            _source_card(s, library, s.key in cited, s.key == wanted)
    with tabs[1]:
        rounds, _ = shown_rounds(results_dir, settings)
        mine = [r for r in rounds if paper.is_locked(r.id)]
        if mine and st.button("Look for more papers", icon=":material/search:", help="Searches "
                              "Semantic Scholar, arXiv and ACL Anthology on the topic of your "
                              "last locked-in round."):
            with st.spinner("Searching. This takes about 20 seconds…"):
                found = search_papers(mine[-1], library, settings)
            st.session_state["sources_tab"] = 1
            st.session_state["source_msg"] = (
                f"Added {len(found['added'])} and suggested {len(found['suggested'])}."
                + "".join(f" Not searched: {p}" for p in found["problems"]))
            st.rerun()
        if not waiting:
            st.caption("Nothing to review. Papers appear here after you lock in a round, when "
                       "they look useful but did not pass every check.")
        else:
            _review_notes(waiting, strong, paper, library)
        for i, (s, r) in enumerate(waiting):
            _suggestion_card(s, r, i, library, settings)


def _review_notes(waiting: list, strong: int, paper: Paper, library: Library) -> None:
    gaps = sum(p["text"].count(writer.NEEDS) for name in SECTIONS for p in paper.section(name))
    st.markdown((f"**{strong} of {len(waiting)}** could well go in your paper. They come first "
                 "and have a sticker." if strong else
                 "None of these is a strong fit yet. Each one has a short review.")
                + (f" Your draft still has **{gaps}** {'spot' if gaps == 1 else 'spots'} marked "
                   "[needs source]." if gaps else ""))
    st.caption("A sticker means: close to your question, peer-reviewed, link checked. The reviews "
               "come from fixed rules that read the title and abstract. Read a paper yourself "
               "before you cite it.")
    unchecked = sum(not s.checked for s, _ in waiting)
    if unchecked and st.button(f"Check {unchecked} unchecked "
                               f"{'paper' if unchecked == 1 else 'papers'}",
                               icon=":material/fact_check:", help="Opens each link, and looks for "
                               "a missing abstract or a peer-reviewed version."):
        with st.spinner("Opening the links…"):
            problems = src.check_suggestions(
                library, os.environ.get("SEMANTIC_SCHOLAR_API_KEY", ""))
        st.session_state["sources_tab"] = 1
        st.session_state["source_msg"] = " ".join(["Finished checking.", *problems])
        st.rerun()


def _add_by_reference(ref: str, library: Library, settings: dict) -> None:
    try:
        with st.spinner("Checking the paper…"):
            s = library.add(src.lookup(ref), ME)
            writer.summarise([s], settings)
            library.save()
    except LookupFailed as e:
        st.error(str(e))
        return
    st.session_state["source_msg"] = f"Added “{s.title}”."
    st.rerun()


def _source_text(s: Source) -> str:
    who = ", ".join(s.authors[:6]) + (" and others" if len(s.authors) > 6 else "")
    ident = s.doi or (f"arXiv {s.arxiv}" if s.arxiv else f"ACL {s.acl}")
    return (f'<div class="ptitle"><a href="{html.escape(s.url, quote=True)}" target="_blank" '
            f'rel="noopener">{html.escape(s.title)}</a></div>'
            f'<div class="pmeta">{html.escape(who)}. {s.year}. {html.escape(s.venue)}. '
            f'{html.escape(ident)}</div>')


def _source_card(s: Source, library: Library, cited: bool, wanted: bool) -> None:
    with st.container(border=True):
        badges = f'<span class="pbadge">{s.added_by}</span>'
        if cited:
            badges += '<span class="pbadge ok">cited in your draft</span>'
        if wanted:
            badges += '<span class="pbadge ai">the paper you clicked</span>'
        st.html(_source_text(s) + f'<p class="pbody">{html.escape(s.summary)}</p>'
                f'<p class="pbody"><b>How it relates to my research:</b> '
                f'{html.escape(s.relevance or "Not written yet.")}</p>' + badges)
        with st.popover("Change", type="tertiary"):
            summary = st.text_area("Plain summary", s.summary, key=f"sum_{s.key}")
            rel = st.text_area("How it relates to my research", s.relevance, key=f"rel_{s.key}")
            if st.button("Save", key=f"save_{s.key}", type="primary"):
                s.summary, s.relevance = summary.strip(), rel.strip()
                library.save()
                st.rerun()
            st.caption("Removing a paper that your draft cites turns the citation into "
                       "[needs source].")
            if st.button("Remove this paper", key=f"rm_{s.key}"):
                library.remove(s.key)
                st.rerun()


STICKER = '<div class="sticker">Strong fit for your paper</div>'


def _review_text(r: Review) -> str:
    """The review under a suggestion: what it brings, where, what to check."""
    items = "".join(f"<li>{html.escape(x)}</li>" for x in r.good)
    where = f"<p><b>Where it could go:</b> {', '.join(r.where)}.</p>" if r.where else ""
    watch = f"<p><b>Watch out:</b> {html.escape(' '.join(r.watch))}</p>" if r.watch else ""
    return (f'<div class="preview {r.level}"><p><b>Review: {r.verdict}.</b></p>'
            f'<ul>{items}</ul>{where}{watch}</div>')


def _suggestion_card(s: Source, r: Review, i: int, library: Library, settings: dict) -> None:
    with st.container(border=True):
        why = " ".join(s.why_not_added)
        st.html((STICKER if r.strong else "") + _source_text(s)
                + f'<p class="pbody">{html.escape(src.first_sentences(s.abstract))}</p>'
                + _review_text(r)
                + f'<p class="pmeta">Why it wasn’t added for you: {html.escape(why)}</p>')
        a, b, _ = st.columns([1, 1, 3])
        if a.button("Add to sources", key=f"sadd_{i}", width="stretch"):
            st.session_state["sources_tab"] = 1
            try:
                with st.spinner("Opening the link to check it…"):
                    live_copy = src.verify(s)
                    live_copy.relevance, live_copy.found_for = s.relevance, s.found_for
                    if s.peer_reviewed and not live_copy.peer_reviewed:
                        live_copy.venue, live_copy.peer_reviewed = s.venue, True
                    added = library.add(live_copy, ME)
                    writer.summarise([added], settings)
                    library.save()
            except LookupFailed as e:
                st.error(str(e))
            else:
                st.rerun()
        if b.button("Dismiss", key=f"sno_{i}", width="stretch"):
            st.session_state["sources_tab"] = 1
            library.dismiss(s)
            st.rerun()


# --------------------------------------------------------- Research Paper page
def paper_page(results_dir: Path) -> None:
    settings, paper, library = load_settings(), Paper(), Library()
    rounds, _ = shown_rounds(results_dir, settings)
    st.html(CSS)
    st.markdown("#### Research paper")
    by_id = {r.id: r for r in rounds}
    mine = [by_id[i] for i in paper.locked if i in by_id]
    bar = st.columns([1, 1, 1, 1, 1.9], vertical_alignment="center")
    with bar[0].popover("Export", width="stretch", disabled=not paper.d["paragraphs"]):
        st.download_button("Word-processor text (Markdown)", paper_mod.to_markdown(paper, library),
                           "paper.md", "text/markdown", width="stretch", on_click="ignore")
        st.download_button("LaTeX for Overleaf (.zip)", paper_mod.export_zip(paper, library, mine),
                           "paper-overleaf.zip", "application/zip", width="stretch",
                           on_click="ignore", help="In Overleaf: New Project, then Upload Project.")
        st.download_button("References only (BibTeX)", paper_mod.to_bibtex(library),
                           "references.bib", "text/plain", width="stretch", on_click="ignore")
    with bar[1].popover("Versions", width="stretch", disabled=not paper.d["version"]):
        _versions(paper)
    with bar[2].popover("AI settings", width="stretch"):
        _ai_settings(settings)
    with bar[3].popover("Title and authors", width="stretch"):
        _front_matter(paper)
    names = [by_id[i].title if i in by_id else i for i in paper.locked]
    if not paper.d["paragraphs"]:
        st.info("Your draft is empty. Open the Rounds page, pick a round and press “Lock in "
                "this round”. Its numbers are then written up here.")
        if PAGES:
            st.page_link(PAGES["rounds"], label="Go to Rounds")
        return
    bar[4].caption(f"Version {paper.d['version']}. Built from {len(names)} locked-in "
                   f"round{'s' if len(names) != 1 else ''}: {', '.join(names) or 'none'}.")

    n_ai = sum(p["status"] == AI_DRAFT for p in paper.d["paragraphs"])
    if n_ai:
        st.warning(f"{n_ai} paragraph{'s are' if n_ai > 1 else ' is'} still an AI draft. "
                   "Rewrite each in your own words before it goes into a paper you hand in.",
                   icon=":material/edit_note:")
    f = paper.open_finding()
    if f:
        with st.container(border=True):
            st.markdown("**New finding**")
            _finding_body(f, paper, "page")
    mode = st.segmented_control("View", ["Read", "Edit"], default="Read", key="paper_mode",
                                label_visibility="collapsed") or "Read"
    if mode == "Read":
        a, b = st.columns([3, 1], vertical_alignment="center")
        a.caption("This is how the paper looks on the page. To change words or approve a "
                  "paragraph, switch to Edit.")
        marks = b.toggle("Show drafting marks", key="paper_marks", help="Yellow: still an AI "
                         "draft. Green: changed in the last update. They never show in the PDF.")
        ui.paper_pages(layout_mod.document(paper, library, mine), marks)
        return
    show = False
    if paper.d["changes"]:
        kinds = {p["section"] for p in paper.d["changes"]}
        where = ", ".join(SECTIONS[s] for s in SECTIONS if s in kinds)
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(f"**What changed:** {_md(paper.d['note'])} Sections touched: {where}.")
        show = b.toggle("Highlight changes", value=True, key="show_diff")
    changes = {c["slot"]: c for c in paper.d["changes"]} if show else {}
    for name, label in SECTIONS.items():
        st.html(f'<div class="psec">{label}</div>')
        for p in paper.section(name):
            _paragraph(p, paper, library, changes.get(p["slot"]))
        for c in changes.values():
            if c["kind"] == "removed" and c["section"] == name:
                st.html(f'<p class="para"><del>{html.escape(c["old"])}</del></p>')
        with st.popover("Add my own paragraph", type="tertiary"):
            text = st.text_area("Your paragraph", key=f"own_{name}_{paper.d['version']}", help=(
                "Cite a source by its key, like [@dossantos2025proper]."))
            if st.button("Add", key=f"ownadd_{name}") and text.strip():
                paper.add_own(name, writer.clean_citations(text, {s.key for s in library.sources}))
                st.rerun()
    _references(paper, library)


def _front_matter(paper: Paper) -> None:
    with st.form("front", border=False):
        title = st.text_input("Title", paper.d["title"])
        authors = st.text_input("Authors", paper.front["authors"],
                                placeholder="First Author, Second Author")
        affiliation = st.text_input("University or lab", paper.front["affiliation"])
        keywords = st.text_input("Keywords", paper.front["keywords"])
        st.caption("Names stay on this computer. They are never sent to the AI.")
        if st.form_submit_button("Save", type="primary"):
            paper.set_title(title)
            paper.set_front(authors=authors, affiliation=affiliation, keywords=keywords)
            st.rerun()


def _md(text: str) -> str:
    """Plain text that Markdown will show as written."""
    for ch in "\\`*_$[]<>#":
        text = text.replace(ch, "\\" + ch)
    return text


def _linked(escaped: str, library: Library) -> str:
    """Escaped paragraph text with its citations as links into Sources."""
    out = paper_mod.render_citations(escaped, library, lambda s: (
        f'<a href="sources?paper={s.key}" target="_self" title="{html.escape(s.title, True)}">'
        f"{html.escape(paper_mod.short_cite(s))}</a>"))
    return out.replace(writer.NEEDS, f'<span class="needs">{writer.NEEDS}</span>')


def _paragraph(p: dict, paper: Paper, library: Library, change: dict | None) -> None:
    slot = p["slot"]
    edit_key = f"editing_{slot}"
    badge = {AI_DRAFT: ("ai", "AI draft"), APPROVED: ("ok", "Approved by you")}.get(
        p["status"], ("ok", "Yours" if p["origin"] == "you" else "Edited by you"))
    badges = f'<span class="pbadge {badge[0]}">{badge[1]}</span>'
    if p["status"] == AI_DRAFT and p["origin"] == "template":
        badges += '<span class="pbadge">from a template</span>'
    if p["check_numbers"]:
        badges += ('<span class="pbadge warn">check these numbers: '
                   f'{html.escape(", ".join(p["check_numbers"]))}</span>')
    if change and change["kind"] == "changed":
        text = paper_mod.diff_html(change["old"], p["text"])
    elif change:
        text = f"<ins>{html.escape(p['text'])}</ins>"
    else:
        text = html.escape(p["text"])
    if st.session_state.get(edit_key):
        new = st.text_area("Edit this paragraph", p["text"], height=220, key=f"text_{slot}")
        a, b, c, _ = st.columns([1, 1, 1, 3])
        if a.button("Save", type="primary", key=f"esave_{slot}", width="stretch"):
            st.session_state[edit_key] = False
            paper.edit(slot, writer.clean_citations(new, {s.key for s in library.sources}))
            st.rerun()
        if b.button("Cancel", key=f"ecancel_{slot}", width="stretch"):
            st.session_state[edit_key] = False
            st.rerun()
        if c.button("Delete", key=f"edel_{slot}", width="stretch"):
            st.session_state[edit_key] = False
            paper.delete(slot)
            st.rerun()
        return
    body, side = st.columns([3.4, 1], vertical_alignment="top")
    body.html(f'{badges}<p class="para">{_linked(text, library)}</p>')
    with side.container(horizontal=True):
        if st.button("Edit", key=f"edit_{slot}", type="tertiary", icon=":material/edit:"):
            st.session_state[edit_key] = True
            st.rerun()
        if p["status"] == AI_DRAFT and st.button("Approve", key=f"ok_{slot}", type="tertiary",
                                                 icon=":material/check:"):
            paper.approve(slot)
            st.rerun()
    if p["offer"]:
        with st.expander("A newer draft of this paragraph is ready. Yours was kept."):
            diff = paper_mod.diff_html(p["text"], p["offer"]["text"])
            st.html(f'<p class="para">{_linked(diff, library)}</p>')
            a, b, _ = st.columns([1, 1, 2])
            if a.button("Use the newer one", key=f"take_{slot}", width="stretch"):
                paper.take_offer(slot, True)
                st.rerun()
            if b.button("Keep mine", key=f"keep_{slot}", width="stretch"):
                paper.take_offer(slot, False)
                st.rerun()


def _references(paper: Paper, library: Library) -> None:
    st.html('<div class="psec">References</div>')
    refs = sorted(paper_mod._cited(paper, library), key=lambda s: paper_mod.short_cite(s).lower())
    st.html("".join(
        f'<p class="pbody">{html.escape(", ".join(s.authors))} ({s.year}). '
        f'<a href="sources?paper={s.key}" target="_self">{html.escape(s.title)}</a>. '
        f"<i>{html.escape(s.venue)}</i>.</p>" for s in refs)
        or '<p class="pbody">No sources are cited yet.</p>')


def _versions(paper: Paper) -> None:
    st.caption("Going back makes a new version, so nothing is ever lost. The locked-in rounds "
               "go back too.")
    for v in paper.versions()[:30]:
        a, b = st.columns([3, 1.3], vertical_alignment="center")
        a.markdown(f"**Version {v['version']}** {v['updated'][:16].replace('T', ' ')}  \n"
                   f"{_md(v['note'])}")
        if v["version"] == paper.d["version"]:
            b.caption("Current")
        elif b.button("Go back", key=f"back_{v['version']}"):
            paper.roll_back(v["version"])
            st.rerun()


def _ai_settings(settings: dict) -> None:
    w = settings["writer"]
    ok, why = writer.ai_status(settings)
    entries = writer.Ledger().entries()
    spent = writer.Ledger().month_total()
    st.progress(min(1.0, spent / max(.01, float(w["monthly_cap_usd"]))),
                text=f"\\${spent:.2f} of \\${w['monthly_cap_usd']:.2f} used this month")
    if entries:
        st.caption(f"The last update cost \\${entries[-1]['usd']:.3f}.")
    if not ok:
        st.caption(why)
    on = st.toggle("Let the AI write drafts", w["enabled"])
    models = list(dict.fromkeys([w["model"], *w["prices"]]))
    model = st.selectbox("Model", models, format_func=lambda m: (
        f"{m} (\\${writer.price(m, settings)[0]:g} in, \\${writer.price(m, settings)[1]:g} out "
        "per million tokens)").replace("\\", ""))
    cap = st.number_input("Monthly cap in US dollars", 0.0, 500.0, float(w["monthly_cap_usd"]), .5)
    for key, value in (("enabled", on), ("model", model), ("monthly_cap_usd", cap)):
        if value != w[key]:
            save_setting("writer", key, value)
            st.rerun()
    st.caption("An update that could go over the cap is not sent. The AI only ever gets "
               "numbers, settings and source details, never videos, images or keypoint files.")


# --------------------------------------------------------------- Glossary page
def glossary_page() -> None:
    st.markdown("#### Glossary")
    st.markdown("Every technical word in this app, in plain language.")
    find = st.text_input("Find a word", placeholder="For example: chance").strip().lower()
    terms = sorted(load_glossary().values(), key=lambda t: t.term.lower())
    hits = [t for t in terms if find in f"{t.term} {t.plain} {t.paper}".lower()]
    if not hits:
        st.caption("No match. Try a shorter word.")
    for t in hits:
        with st.container(border=True):
            st.markdown(tip_text(t.key))
