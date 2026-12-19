"""Keep every test away from the user's draft, API key and the internet bill."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Set before any studio module is imported, because it reads this once.
STATE = Path(tempfile.mkdtemp(prefix="studio-tests-"))
os.environ["STUDIO_STATE_DIR"] = str(STATE)
for _key in ("ANTHROPIC_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"):
    os.environ.pop(_key, None)


@pytest.fixture
def state():
    """An empty studio state folder."""
    shutil.rmtree(STATE, ignore_errors=True)
    STATE.mkdir(parents=True)
    yield STATE
    shutil.rmtree(STATE, ignore_errors=True)


@pytest.fixture
def no_network(monkeypatch):
    import requests

    def refuse(*a, **k):
        raise requests.ConnectionError("tests do not use the network")
    monkeypatch.setattr(requests, "get", refuse)
    monkeypatch.setattr(requests.Session, "request", refuse)
