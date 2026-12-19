"""Weekly progress emails: a mock of the finished email, pictures included.

Drafting only. There is no send path and no network call: "Mark as sent" only
records that you sent it yourself.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from spt import progress_emails as pe
from spt.studio import pictures as pics
from spt.studio.store import load_settings

CSS = """<style>
  .mail { border:1px solid #b9c0c9; border-radius:8px; background:#fff; overflow:hidden;
    box-shadow:0 2px 10px rgba(16,21,28,.08); color:#10151c; }
  .mail-top { background:#f5f6f8; border-bottom:1px solid #dfe3e8; padding:.9rem 1.5rem; }
  .mail-top .subject { font-size:1.18rem; font-weight:600; margin-bottom:.4rem; }
  .mail-row { display:flex; gap:.8rem; font-size:.92rem; line-height:1.6; }
  .mail-k { width:3.6rem; color:#5a626e; flex-shrink:0; }
  .mail-body { padding:1.4rem 1.5rem 1.8rem; font-family:Aptos,Calibri,"Helvetica Neue",Arial,
    sans-serif; font-size:1rem; line-height:1.55; }
  .mail-body p { margin:0 0 1rem; max-width:80ch; } .mail-body p.out { white-space:pre-wrap; }
  .shot { margin:1.4rem 0 1.7rem; max-width:800px; }
  .shot .lbl { color:#5a626e; font-size:.88rem; margin-bottom:.45rem; }
  .shot .frame { padding:7px; background:
      linear-gradient(#2a78d6,#2a78d6) 0 0/22px 2px, linear-gradient(#2a78d6,#2a78d6) 0 0/2px 22px,
      linear-gradient(#2a78d6,#2a78d6) 100% 0/22px 2px, linear-gradient(#2a78d6,#2a78d6) 100% 0/2px 22px,
      linear-gradient(#2a78d6,#2a78d6) 0 100%/22px 2px, linear-gradient(#2a78d6,#2a78d6) 0 100%/2px 22px,
      linear-gradient(#2a78d6,#2a78d6) 100% 100%/22px 2px,
      linear-gradient(#2a78d6,#2a78d6) 100% 100%/2px 22px; background-repeat:no-repeat; }
  .shot img { display:block; width:100%; border:1px solid #dfe3e8; }
  .mail-note { background:#fff6e8; border-radius:6px; padding:.6rem .9rem; font-size:.92rem;
    color:#10151c; margin-bottom:.7rem; }
  .mail-note.sent { background:#e7f5e9; }
</style>"""


@st.cache_data(show_spinner="Drawing the pictures…", max_entries=40)
def _draw(name: str, results_dir: str, stamp: str, settings: dict) -> tuple[bytes, str]:
    """(picture, "") or (nothing, why there is none)."""
    del stamp
    try:
        return pics.draw(name, pics.Data.load(Path(results_dir), settings)), ""
    except pics.NoData as e:
        return b"", str(e)


def emails_page(results_dir: Path) -> None:
    st.html(CSS)
    st.markdown("#### Weekly progress emails to your professor")
    mails = pe.load_all()
    if not mails:
        st.info("No drafts yet in `drafts/emails/`.")
        return
    summary = pe.progress_summary(mails)
    st.markdown(f"{summary['sent']} of {summary['total']} sent, {summary['ready']} ready to send, "
                f"{summary['scaffold']} not written yet. Nothing is emailed from here: copy the "
                "text into Outlook, add the pictures, and read it before it goes.")
    if summary["overdue"]:
        n = summary["overdue"]
        st.warning(f"{n} draft{'s are' if n > 1 else ' is'} past the planned date and not sent.")

    left, right = st.columns([1, 3.6], gap="medium")
    due = pe.next_unsent(mails)
    with left:
        pick = st.radio("Week", range(len(mails)), index=mails.index(due) if due else 0,
                        format_func=lambda i: _label(mails[i]), key="mail_week")
    with right:
        _one(mails[pick], Path(results_dir))


def _label(m: pe.ProgressEmail) -> str:
    icon = (":green[:material/check_circle:]" if m.is_sent else
            ":material/edit:" if not m.is_scaffold else ":material/radio_button_unchecked:")
    return f"{icon} Week {m.week}, {m.date.strftime('%d %b')}"


def _one(mail: pe.ProgressEmail, results_dir: Path) -> None:
    settings, week = load_settings(), mail.week
    kept = f"mail_text_{week}"          # survives switching between Preview and Edit
    st.session_state.setdefault(kept, mail.body.strip())
    if mail.is_scaffold:
        st.html('<div class="mail-note">Not written yet, this is only an outline. It gets '
                f"written in the week of {mail.date.strftime('%d %B %Y')} from what really "
                "happened. The pictures already use your real results.</div>")
    elif mail.is_sent:
        st.html(f'<div class="mail-note sent">Sent {html.escape(mail.sent_at.replace("T", " "))}'
                "</div>")
    mode = st.segmented_control("View", ["Preview", "Edit text"], default="Preview",
                                key=f"mail_mode_{week}", label_visibility="collapsed") or "Preview"
    if mode == "Edit text":
        st.session_state[kept] = st.text_area("Message", st.session_state[kept], height=460,
                                              label_visibility="collapsed", key=f"body_{week}")
    text = st.session_state[kept]
    chosen = _choose(mail, settings)
    stamp = "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in sorted(
        [*results_dir.glob("results*.csv"), *(results_dir / "rounds").glob("*/status.json"),
         *(results_dir / "ablations").glob("ablation_summary.csv")]))
    drawn = {n: _draw(n, str(results_dir), stamp, settings) for n in chosen}
    _actions(mail, text)
    if mode == "Preview":
        st.html(preview(mail, text, drawn))
    for i, (n, (data, _)) in enumerate(((n, d) for n, d in drawn.items() if d[0]), 1):
        st.download_button(f"Download picture {i}: {pics.PICTURES[n].name}", data,
                           f"week{week:02d}-{n}.png", "image/png", on_click="ignore",
                           key=f"dl_{week}_{n}", icon=":material/download:", type="tertiary")


def _choose(mail: pe.ProgressEmail, settings: dict) -> list[str]:
    suggested = settings.get("email_pictures", {}).get(mail.week, [])
    now = mail.pictures if mail.pictures is not None else suggested
    now = [n for n in now if n in pics.PICTURES]
    new = st.multiselect("Pictures in this email", list(pics.PICTURES), now,
                         format_func=lambda n: pics.PICTURES[n].name, key=f"pics_{mail.week}",
                         placeholder="No pictures. Choose one to add it.",
                         help="Drawn from your saved results. They never show a real signer.")
    if new != now:
        mail.pictures = new
        pe.save(mail)
    return new


def _actions(mail: pe.ProgressEmail, text: str) -> None:
    week = mail.week
    a, b, c, d = st.columns([1, 1.2, 1, 1.6], vertical_alignment="center")
    changed = text.strip() != mail.body.strip()
    if a.button("Save draft", key=f"save_{week}", width="stretch", disabled=not changed):
        mail.body = text
        if mail.is_scaffold:
            mail.status = pe.STATUS_DRAFT
        pe.save(mail)
        st.toast("Draft saved.")
        st.rerun()
    if b.button("Copy for Outlook", key=f"copy_{week}", width="stretch"):
        st.session_state[f"show_copy_{week}"] = not st.session_state.get(f"show_copy_{week}")
    if c.button("Already sent" if mail.is_sent else "Mark as sent", key=f"sent_{week}",
                width="stretch", disabled=mail.is_sent or mail.is_scaffold):
        mail.body = text
        pe.mark_sent(mail)
        st.rerun()
    d.caption(f"{len(text.split())} words" + (". You have unsaved changes." if changed else ""))
    if st.session_state.get(f"show_copy_{week}"):
        st.caption("Use the copy button in the corner of the box. The pictures are not included.")
        st.code(f"Subject: {mail.subject}\n\n{text.strip()}\n", language=None, wrap_lines=True)


def preview(mail: pe.ProgressEmail, text: str, drawn: dict[str, tuple[bytes, str]]) -> str:
    """The email as it should look in Outlook, with each picture where it belongs."""
    esc = html.escape
    rows = [("To", mail.to), *([("Cc", mail.cc)] if mail.cc else []),
            ("Date", mail.date.strftime("%A, %d %B %Y"))]
    head = "".join(f'<div class="mail-row"><span class="mail-k">{k}</span><span>{esc(v)}</span>'
                   "</div>" for k, v in rows)
    body, n = [], 0
    for kind, value in pe.place_pictures(text, {k: pics.PICTURES[k].near for k in drawn}):
        if kind == "text":
            # Drafts are hard-wrapped; a mail client flows each paragraph.
            keep = mail.is_scaffold or value.startswith("Best,")
            shown = esc(value) if keep else esc(" ".join(value.split()))
            body.append(f'<p class="{"out" if keep else ""}">{shown}</p>')
            continue
        data, why = drawn[value]
        pic = pics.PICTURES[value]
        if not data:
            body.append(f'<div class="mail-note">No picture for “{esc(pic.name)}”: {esc(why)}</div>')
            continue
        n += 1
        src = base64.b64encode(data).decode()
        body.append(f'<div class="shot"><div class="lbl">Picture {n}. Press Shift + Command + 4 '
                    'and drag from one blue corner to the other.</div><div class="frame">'
                    f'<img src="data:image/png;base64,{src}" alt="{esc(pic.alt, True)}"></div></div>')
    return (f'<div class="mail"><div class="mail-top"><div class="subject">{esc(mail.subject)}</div>'
            f'{head}</div><div class="mail-body">{"".join(body)}</div></div>')
