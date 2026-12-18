"""An option nothing reads is worse than a missing one.

`training.early_stop_patience` was accepted, documented and set in three
configs, and no code ever read it: setting it changed nothing, silently. The
config loader rejects unknown keys for the same reason.
"""

from __future__ import annotations

import re
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

import spt.config as C

ROOT = Path(__file__).resolve().parents[1]
CODE = "\n".join(
    p.read_text() for d in ("src", "scripts", "app")
    for p in (ROOT / d).rglob("*.py") if p.name != "config.py"
)
CONFIG_SRC = (ROOT / "src/spt/config.py").read_text()

OPTIONS = sorted(
    (cls.__name__, f.name)
    for cls in vars(C).values()
    if isinstance(cls, type) and is_dataclass(cls) and cls.__module__ == C.__name__
    for f in fields(cls)
)


@pytest.mark.parametrize("cls,name", OPTIONS)
def test_every_option_is_read_somewhere(cls, name):
    read = re.search(rf"\.{name}\b|[\"']{name}[\"']", CODE)
    read = read or re.search(rf"self\.{name}\b", CONFIG_SRC)
    assert read, f"{cls}.{name} is accepted by the config loader but never read"
