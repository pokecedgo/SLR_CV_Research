"""The Makefile is the documented interface, so its targets must exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = (REPO_ROOT / "Makefile").read_text()
# Join line continuations first. A greedy [^\n]* consumes the trailing
# backslash, so a regex applied to the raw text silently sees only the first
# physical line of a continued .PHONY declaration.
MAKEFILE_JOINED = MAKEFILE.replace("\\\n", " ")

TARGETS = re.findall(r"^([a-zA-Z_-]+):.*?## ", MAKEFILE, re.M)


def test_targets_are_documented():
    assert len(TARGETS) >= 10, TARGETS


@pytest.mark.parametrize("target", TARGETS)
def test_documented_target_is_phony(target):
    """An undeclared target silently no-ops when a file of that name exists."""
    phony = re.search(r"\.PHONY:([^\n]*)", MAKEFILE_JOINED)
    assert phony, "no .PHONY declaration"
    declared = phony.group(1).split()
    assert target in declared, f"{target} is documented but not in .PHONY"


@pytest.mark.parametrize("script", re.findall(r"scripts/([a-z_]+\.py)", MAKEFILE))
def test_referenced_scripts_exist(script):
    assert (REPO_ROOT / "scripts" / script).exists(), script
