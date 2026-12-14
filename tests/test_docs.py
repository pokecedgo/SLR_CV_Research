"""Documentation must not drift from the code it describes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted((REPO_ROOT / "docs").glob("*.md")) + [
    REPO_ROOT / "README.md",
]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc):
    """A broken link in the README is the first thing a new reader hits."""
    broken = []
    for text, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", doc.read_text()):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = (doc.parent / target.split("#")[0]).resolve()
        if not path.exists():
            broken.append(f"{text} -> {target}")
    assert not broken, f"{doc.name} has broken links: {broken}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_no_unfilled_placeholders(doc):
    text = doc.read_text()
    for marker in ("TODO", "FIXME", "XXX", "<your-", "TBD"):
        assert marker not in text, f"{doc.name} still contains {marker!r}"
