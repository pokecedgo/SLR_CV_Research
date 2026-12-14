"""Weekly progress emails: schedule, round-trip, status, and the no-send rule."""

from __future__ import annotations

import datetime as dt

import pytest

from spt import progress_emails as pe


@pytest.fixture
def mail():
    return pe.ProgressEmail(
        week=1,
        date=dt.date(2026, 12, 14),
        subject="Progress update - week 1",
        body="Hi Professor,\n\nShort update.\n\nThanks,\nCedric",
        covers="setup",
    )


# ------------------------------------------------------------------ schedule
def test_schedule_is_weekly_mondays_through_january():
    dates = pe.schedule()
    assert dates[0] == dt.date(2026, 12, 14)
    assert dates[-1] <= dt.date(2027, 1, 31)
    assert all(d.weekday() == 0 for d in dates), "every date must be a Monday"
    assert all((b - a).days == 7 for a, b in zip(dates, dates[1:]))
    assert len(dates) == 7


def test_schedule_covers_the_end_of_january():
    assert dt.date(2027, 1, 25) in pe.schedule()


# ---------------------------------------------------------------- round-trip
def test_markdown_round_trip_preserves_everything(tmp_path, mail):
    pe.save(mail, tmp_path)
    (loaded,) = pe.load_all(tmp_path)
    assert loaded.week == mail.week
    assert loaded.date == mail.date
    assert loaded.subject == mail.subject
    assert loaded.body.strip() == mail.body.strip()
    assert loaded.covers == mail.covers
    assert loaded.status == pe.STATUS_DRAFT


def test_load_all_sorts_by_week(tmp_path):
    for w in (3, 1, 2):
        pe.save(pe.ProgressEmail(week=w, date=dt.date(2026, 12, 14),
                                 subject=f"w{w}", body="x"), tmp_path)
    assert [m.week for m in pe.load_all(tmp_path)] == [1, 2, 3]


def test_load_all_empty_dir(tmp_path):
    assert pe.load_all(tmp_path / "nope") == []


def test_malformed_file_is_skipped(tmp_path):
    (tmp_path / "week09.md").write_text("no front matter here")
    assert pe.load_all(tmp_path) == []


# ------------------------------------------------------------------- status
def test_mark_sent_records_time_and_persists(tmp_path, mail):
    pe.save(mail, tmp_path)
    pe.mark_sent(mail, dt.datetime(2026, 12, 14, 9, 30), tmp_path)
    (loaded,) = pe.load_all(tmp_path)
    assert loaded.is_sent
    assert loaded.sent_at.startswith("2026-12-14T09:30")


def test_scaffold_flagged_and_not_sent(tmp_path):
    s = pe.ProgressEmail(week=2, date=dt.date(2026, 12, 21), subject="w2",
                         body="outline", status=pe.STATUS_SCAFFOLD)
    pe.save(s, tmp_path)
    (loaded,) = pe.load_all(tmp_path)
    assert loaded.is_scaffold
    assert not loaded.is_sent


def test_next_unsent_picks_earliest_due(tmp_path):
    for w, d in [(1, dt.date(2026, 12, 14)), (2, dt.date(2026, 12, 21))]:
        pe.save(pe.ProgressEmail(week=w, date=d, subject=f"w{w}", body="x"), tmp_path)
    mails = pe.load_all(tmp_path)
    assert pe.next_unsent(mails, today=dt.date(2026, 12, 22)).week == 1


def test_next_unsent_skips_sent(tmp_path):
    for w, d in [(1, dt.date(2026, 12, 14)), (2, dt.date(2026, 12, 21))]:
        pe.save(pe.ProgressEmail(week=w, date=d, subject=f"w{w}", body="x"), tmp_path)
    mails = pe.load_all(tmp_path)
    pe.mark_sent(mails[0], email_dir=tmp_path)
    assert pe.next_unsent(pe.load_all(tmp_path), today=dt.date(2026, 12, 22)).week == 2


def test_next_unsent_returns_future_when_nothing_due(tmp_path):
    pe.save(pe.ProgressEmail(week=5, date=dt.date(2027, 1, 11),
                             subject="w5", body="x"), tmp_path)
    assert pe.next_unsent(pe.load_all(tmp_path), today=dt.date(2026, 12, 1)).week == 5


def test_progress_summary_counts(tmp_path):
    pe.save(pe.ProgressEmail(week=1, date=dt.date(2026, 12, 14), subject="a",
                             body="x"), tmp_path)
    pe.save(pe.ProgressEmail(week=2, date=dt.date(2026, 12, 21), subject="b",
                             body="x", status=pe.STATUS_SCAFFOLD), tmp_path)
    s = pe.progress_summary(pe.load_all(tmp_path), today=dt.date(2027, 1, 1))
    assert s == {"total": 2, "sent": 0, "ready": 1, "scaffold": 1, "overdue": 1}


# --------------------------------------------------------------- no sending
def test_module_has_no_send_capability():
    """This tool must never transmit. Nothing here may touch a mail transport.

    'Mark as sent' is a record of a human action, not an action. If someone
    later adds smtplib here, this fails and they have to think about it.
    """
    import inspect

    source = inspect.getsource(pe)
    for forbidden in ("smtplib", "sendmail", "SMTP", "requests.post",
                      "urllib.request", "socket."):
        assert forbidden not in source, f"{forbidden} must not appear in this module"


def test_plain_text_includes_subject(mail):
    text = mail.as_plain_text()
    assert text.startswith("Subject: Progress update - week 1")
    assert "Hi Professor," in text


def test_word_count(mail):
    assert mail.word_count == len(mail.body.split())


# -------------------------------------------------------- the shipped drafts
def test_shipped_week_one_is_real_and_the_rest_are_scaffolds():
    """Only work that actually happened may be presented as progress."""
    mails = pe.load_all()
    if not mails:
        pytest.skip("no drafts generated in this checkout")
    first = next(m for m in mails if m.week == 1)
    assert first.status == pe.STATUS_DRAFT
    assert "NOT WRITTEN YET" not in first.body
    for m in mails:
        if m.week > 1:
            assert m.is_scaffold, f"week {m.week} must not claim unfinished work"
            assert "NOT WRITTEN YET" in m.body
