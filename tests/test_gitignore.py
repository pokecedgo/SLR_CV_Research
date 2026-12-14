"""Participant data must never become committable by accident."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IGNORE = (ROOT / ".gitignore").read_text()


@pytest.mark.parametrize("pattern", ["data/", "*.mp4", "*.npz", "drafts/emails/"])
def test_sensitive_paths_are_ignored(pattern):
    assert pattern in IGNORE, f"{pattern} must stay gitignored"


def test_licence_reasoning_is_recorded():
    assert "CC BY-NC-SA" in IGNORE


def test_no_videos_or_keypoints_are_tracked():
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True
    ).stdout.splitlines()
    offenders = [
        f for f in tracked
        if f.startswith("data/") or f.endswith((".mp4", ".avi", ".npz"))
    ]
    assert not offenders, f"dataset files are tracked: {offenders[:5]}"
