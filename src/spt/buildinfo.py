"""Which build of the code is running -- for the dashboard's version badge.

A long-running dashboard keeps the `spt` package it imported at start-up even
after the code on disk changes: Streamlit re-executes the page script on every
interaction but never re-imports its dependencies. So the version that matters
is the one *loaded* (`spt.__version__`, fixed at import), compared with the
one *on disk* (`pyproject.toml`, read fresh on every call). When they differ
the page is showing old code and needs a restart.
"""

from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__ as LOADED_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
#: When this module was imported, i.e. when the running process loaded spt.
LOADED_AT = datetime.now()
#: Paths whose uncommitted edits count as "local code changes". Results and
#: figures change on every run and are not code.
CODE_PATHS = ("src", "app", "scripts", "configs", "pyproject.toml")

__all__ = ["BuildInfo", "build_info", "disk_version", "LOADED_VERSION", "LOADED_AT"]


@dataclass(frozen=True)
class BuildInfo:
    loaded_version: str
    disk_version: str | None
    commit: str | None
    local_changes: bool
    loaded_at: datetime

    @property
    def stale(self) -> bool:
        """True when the code on disk is newer than the code running."""
        return self.disk_version is not None and self.disk_version != self.loaded_version

    def label(self) -> str:
        parts = [f"v{self.loaded_version}"]
        if self.commit:
            parts.append(self.commit + ("+" if self.local_changes else ""))
        parts.append(f"loaded {self.loaded_at:%b %d %H:%M}")
        text = " · ".join(parts)
        if self.stale:
            text += f" — v{self.disk_version} on disk, restart to load it"
        return text


def disk_version(root: Path = REPO_ROOT) -> str | None:
    try:
        return tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None


def _git(*args: str, root: Path) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_info(root: Path = REPO_ROOT) -> BuildInfo:
    head = _git("rev-parse", "--short", "HEAD", root=root)
    commit = head.stdout.strip() if head and head.returncode == 0 else None
    dirty = _git("status", "--porcelain", "--", *CODE_PATHS, root=root)
    return BuildInfo(
        loaded_version=LOADED_VERSION,
        disk_version=disk_version(root),
        commit=commit or None,
        local_changes=bool(dirty and dirty.stdout.strip()),
        loaded_at=LOADED_AT,
    )
