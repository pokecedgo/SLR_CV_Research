"""The plain-words glossary behind every tooltip."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import yaml

from .store import CONFIG_DIR


@dataclass(frozen=True)
class Term:
    key: str
    term: str
    plain: str
    paper: str


@lru_cache(maxsize=1)
def load_glossary() -> dict[str, Term]:
    raw = yaml.safe_load((CONFIG_DIR / "glossary.yaml").read_text(encoding="utf-8"))
    return {k: Term(k, v["term"], v["plain"], v["paper"]) for k, v in raw.items()}


def tip(key: str) -> dict:
    """What a tooltip shows. An unknown key is a bug, so it raises."""
    t = load_glossary()[key]
    return {"term": t.term, "plain": t.plain, "paper": t.paper}


def tip_text(key: str) -> str:
    t = load_glossary()[key]
    return f"**{t.term}.** {t.plain}\n\n*In your paper:* {t.paper}"
