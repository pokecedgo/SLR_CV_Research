"""The dashboard's version badge must say when it is showing old code."""

from __future__ import annotations

from datetime import datetime

from spt import __version__
from spt.buildinfo import BuildInfo, build_info, disk_version

T = datetime(2026, 12, 17, 1, 5)


def _info(loaded="0.2.0", disk="0.2.0", commit="abc1234", dirty=False):
    return BuildInfo(loaded, disk, commit, dirty, T)


def test_disk_version_matches_package_in_a_fresh_process():
    assert disk_version() == __version__


def test_fresh_build_is_not_stale():
    info = build_info()
    assert info.loaded_version == __version__
    assert not info.stale


def test_label_shows_version_commit_and_load_time():
    assert _info().label() == "v0.2.0 · abc1234 · loaded Dec 17 01:05"


def test_label_marks_uncommitted_code():
    assert "abc1234+" in _info(dirty=True).label()


def test_newer_code_on_disk_is_flagged_with_a_restart_hint():
    info = _info(loaded="0.1.0", disk="0.2.0")
    assert info.stale
    assert info.label().endswith("v0.2.0 on disk, restart to load it")


def test_missing_git_or_pyproject_degrades_quietly():
    info = _info(disk=None, commit=None)
    assert not info.stale
    assert info.label() == "v0.2.0 · loaded Dec 17 01:05"
