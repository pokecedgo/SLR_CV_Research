"""Weekly progress emails to the supervisor: storage, schedule, and status.

This is a drafting and archive tool. It never sends anything and has no network
access -- "Send" marks a draft as sent and copies it out for pasting into a real
mail client. Nothing about a research update should be dispatched by software
without the person whose name is on it reading it first.

Drafts live as markdown with YAML front matter in `drafts/emails/`, one file per
week, so they are editable outside the dashboard and diff cleanly.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

__all__ = [
    "ProgressEmail", "load_all", "save", "mark_sent", "schedule",
    "next_unsent", "progress_summary", "place_pictures",
    "STATUS_DRAFT", "STATUS_SENT", "STATUS_SCAFFOLD",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
EMAIL_DIR = REPO_ROOT / "drafts" / "emails"

#: Weekly cadence, Mondays, from the first week of work to the end of January.
FIRST_MONDAY = dt.date(2026, 12, 14)
LAST_DATE = dt.date(2027, 1, 31)

STATUS_DRAFT = "draft"
STATUS_SENT = "sent"
STATUS_SCAFFOLD = "scaffold"


@dataclass
class ProgressEmail:
    week: int
    date: dt.date
    subject: str
    body: str
    status: str = STATUS_DRAFT
    to: str = "Professor"
    cc: str = ""
    sent_at: str = ""
    #: Short note on what this week is *meant* to cover, for scaffolds.
    covers: str = ""
    #: Pictures chosen for this email. None means "use the suggested ones".
    pictures: list[str] | None = None
    path: Path | None = field(default=None, repr=False)

    @property
    def is_scaffold(self) -> bool:
        return self.status == STATUS_SCAFFOLD

    @property
    def is_sent(self) -> bool:
        return self.status == STATUS_SENT

    @property
    def word_count(self) -> int:
        return len(self.body.split())

    def as_plain_text(self) -> str:
        """The thing you paste into Outlook."""
        return f"Subject: {self.subject}\n\n{self.body.strip()}\n"

    def to_markdown(self) -> str:
        meta = {
            "week": self.week,
            "date": self.date.isoformat(),
            "subject": self.subject,
            "to": self.to,
            "cc": self.cc,
            "status": self.status,
            "sent_at": self.sent_at,
            "covers": self.covers,
        }
        if self.pictures is not None:
            meta["pictures"] = list(self.pictures)
        front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
        return f"---\n{front}\n---\n\n{self.body.strip()}\n"


def schedule(first: dt.date = FIRST_MONDAY, last: dt.date = LAST_DATE) -> list[dt.date]:
    """Every Monday from `first` through `last`."""
    out, cur = [], first
    while cur <= last:
        out.append(cur)
        cur += dt.timedelta(days=7)
    return out


def _parse(path: Path) -> ProgressEmail | None:
    text = path.read_text()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return None
    meta = yaml.safe_load(m.group(1)) or {}
    date = meta.get("date")
    if isinstance(date, str):
        date = dt.date.fromisoformat(date)
    return ProgressEmail(
        week=int(meta.get("week", 0)),
        date=date or FIRST_MONDAY,
        subject=str(meta.get("subject", "")),
        body=m.group(2),
        status=str(meta.get("status", STATUS_DRAFT)),
        to=str(meta.get("to", "Professor")),
        cc=str(meta.get("cc", "") or ""),
        sent_at=str(meta.get("sent_at", "") or ""),
        covers=str(meta.get("covers", "") or ""),
        pictures=meta.get("pictures"),
        path=path,
    )


def load_all(email_dir: Path | None = None) -> list[ProgressEmail]:
    """Every draft on disk, ordered by week."""
    email_dir = Path(email_dir or EMAIL_DIR)
    if not email_dir.exists():
        return []
    mails = [e for p in sorted(email_dir.glob("week*.md")) if (e := _parse(p))]
    return sorted(mails, key=lambda e: e.week)


def save(email: ProgressEmail, email_dir: Path | None = None) -> Path:
    email_dir = Path(email_dir or EMAIL_DIR)
    email_dir.mkdir(parents=True, exist_ok=True)
    path = email.path or (email_dir / f"week{email.week:02d}.md")
    path.write_text(email.to_markdown())
    email.path = path
    return path


def mark_sent(email: ProgressEmail, when: dt.datetime | None = None,
              email_dir: Path | None = None) -> Path:
    """Record that this draft was pasted into a real client and sent.

    Deliberately a *record*, not an action: nothing is transmitted from here.
    """
    email.status = STATUS_SENT
    email.sent_at = (when or dt.datetime.now()).isoformat(timespec="minutes")
    return save(email, email_dir)


def next_unsent(mails: list[ProgressEmail], today: dt.date | None = None) -> ProgressEmail | None:
    """The draft that is due now: earliest unsent whose date has arrived."""
    today = today or dt.date.today()
    due = [m for m in mails if not m.is_sent and m.date <= today]
    if due:
        return min(due, key=lambda m: m.week)
    upcoming = [m for m in mails if not m.is_sent]
    return min(upcoming, key=lambda m: m.week) if upcoming else None


def progress_summary(mails: list[ProgressEmail], today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    return {
        "total": len(mails),
        "sent": sum(1 for m in mails if m.is_sent),
        "ready": sum(1 for m in mails if m.status == STATUS_DRAFT),
        "scaffold": sum(1 for m in mails if m.is_scaffold),
        "overdue": sum(1 for m in mails
                       if not m.is_sent and m.date < today and m.status == STATUS_DRAFT),
    }


def place_pictures(body: str, near: dict[str, str]) -> list[tuple[str, str]]:
    """The email as ("text", paragraph) and ("picture", name) parts, in order.

    Each picture goes after the first paragraph that has its `near` words, or
    just before the sign-off when no paragraph mentions it.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
    end = next((i for i, p in enumerate(paras) if p.startswith("Best,")), len(paras))
    flat = [re.sub(r"\s+", " ", p).lower() for p in paras]
    after: dict[int, list[str]] = {}
    for name, words in near.items():
        at = next((i for i, p in enumerate(flat[:end]) if words.lower() in p), end - 1)
        after.setdefault(at, []).append(name)
    parts = [("picture", n) for n in after.get(-1, [])]
    for i, p in enumerate(paras):
        parts += [("text", p), *(("picture", n) for n in after.get(i, []))]
    return parts
