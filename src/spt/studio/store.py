"""Where the studio keeps its own files, and how it reads and writes them.

Everything personal (the paper draft, the source list, spending) lives in
`research/`, which git ignores: this repository is public and a draft is not.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs" / "studio"
# Tests and demos point this elsewhere so they never touch a real draft.
STATE_DIR = Path(os.environ.get("STUDIO_STATE_DIR") or REPO_ROOT / "research")
SETTINGS_FILE = CONFIG_DIR / "settings.yaml"

#: The only variables read from a .env file. Anything else there is ignored.
ENV_KEYS = ("ANTHROPIC_API_KEY", "SEMANTIC_SCHOLAR_API_KEY")


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, value: Any) -> None:
    """Write whole or not at all, so a crash cannot leave half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_settings(state_dir: Path = STATE_DIR) -> dict:
    """settings.yaml, with the few choices made in the app laid on top."""
    s = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))
    for section, values in read_json(Path(state_dir) / "settings.json", {}).items():
        s.setdefault(section, {}).update(values)
    return s


def save_setting(section: str, key: str, value: Any, state_dir: Path = STATE_DIR) -> None:
    path = Path(state_dir) / "settings.json"
    saved = read_json(path, {})
    saved.setdefault(section, {})[key] = value
    write_json(path, saved)


def load_env(path: Path = REPO_ROOT / ".env") -> None:
    """Read the keys above from .env. A value already in the environment wins."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip().strip("'\"")
        if sep and name in ENV_KEYS and value and not os.environ.get(name):
            os.environ[name] = value
