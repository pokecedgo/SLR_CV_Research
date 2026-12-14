"""Supervisor emails must stay in Ced's voice, not drift to generic prose.

The voice profile in drafts/VOICE.md was derived from a real email. These are
mechanical checks of the traits that are easy to lose when regenerating.
"""

from __future__ import annotations

import pytest

from spt import progress_emails as pe

mails = pe.load_all()
drafts = [m for m in mails if not m.is_scaffold]

pytestmark = pytest.mark.skipif(not drafts, reason="no written drafts present")


@pytest.mark.parametrize("mail", drafts, ids=lambda m: f"week{m.week}")
def test_greeting_and_signoff(mail):
    body = mail.body.strip()
    assert body.startswith("Hi Professor,"), "greeting drifted"
    assert body.endswith("Best,\nCed"), "sign-off drifted"


@pytest.mark.parametrize("mail", drafts, ids=lambda m: f"week{m.week}")
def test_no_em_dashes(mail):
    assert "—" not in mail.body, "Ced writes with commas, not em dashes"


@pytest.mark.parametrize("mail", drafts, ids=lambda m: f"week{m.week}")
def test_no_markdown_or_bullets_in_an_email(mail):
    assert "**" not in mail.body
    assert not any(
        line.strip().startswith(("- ", "* ", "• ")) for line in mail.body.splitlines()
    ), "the real emails use prose paragraphs, not bullet lists"


@pytest.mark.parametrize("mail", drafts, ids=lambda m: f"week{m.week}")
def test_asks_the_supervisor_something(mail):
    assert "?" in mail.body, "these updates are meant to invite a reply"
