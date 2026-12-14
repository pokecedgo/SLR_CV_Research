"""The package version is the handle on a result, so it must be well-formed."""

from __future__ import annotations

import re

import spt


def test_version_is_semver_like():
    assert re.fullmatch(r"\d+\.\d+\.\d+", spt.__version__), spt.__version__


def test_version_matches_pyproject():
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text())
    assert data["project"]["version"] == spt.__version__
