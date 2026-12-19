"""Run one round and report its progress in plain words.

A round is the existing grid, run unchanged by `scripts/run_grid.py` on a
config that lists a single keypoint subset. This module writes that config,
starts the script, and turns the lines it already prints into step states the
flow chart can draw.

Rounds started here save to `results/rounds/<run id>/`, never to `results/`,
so a short test cannot leak into the study's main tables.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from ..config import load_config
from .rounds import ROUNDS_DIR
from .store import REPO_ROOT, now, read_json, write_json

STEPS = ("videos", "pose", "subset", "sign_model", "signer_model", "scores", "curve")
PENDING, ACTIVE, DONE, FAILED = "pending", "active", "done", "failed"
PRESETS = ("quick", "full")


class RoundError(RuntimeError):
    """A problem worth showing to the user in exactly these words."""


# ------------------------------------------------------------- building a run
def round_config(base: str, subset: str, preset: str, results_dir: str) -> dict:
    """The base experiment config, narrowed to one subset.

    `quick` keeps the model, training budget and split rules and only runs
    fewer repeats: the first fold of each protocol, one seed.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = yaml.safe_load((REPO_ROOT / base).read_text(encoding="utf-8"))
    cfg["subsets"] = [subset]
    cfg["tag"] = f"studio-{preset}"
    cfg["paths"]["results_dir"] = results_dir
    cfg["paths"]["results_name"] = "results.csv"
    if preset == "quick":
        cfg["seeds"] = cfg["seeds"][:1]
        cfg["splits"] = [s | {"first_fold_only": True} for s in cfg["splits"]
                         if s["kind"] != "held_out_repetitions"]
    return cfg


def new_run(subset: str, preset: str, dataset: str, settings: dict,
            results_dir: Path) -> Path:
    """Write the config and first status of a run; returns its folder."""
    active = running(results_dir)
    if active:
        raise RoundError(f"A round is already running ({active['subset']}). "
                         "Wait for it to finish or stop it first.")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{subset}-{preset}"
    run_dir = Path(results_dir) / ROUNDS_DIR / run_id
    base = settings["rounds"]["base_configs"][dataset]
    cfg = round_config(base, subset, preset, str(run_dir))
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(run_dir / "status.json", {
        "run_id": run_id, "dataset": dataset, "subset": subset, "preset": preset,
        "state": "running", "started": now(), "finished": "",
        "steps": {s: {"state": PENDING, "note": ""} for s in STEPS}, "error": ""})
    return run_dir


def start(run_dir: Path) -> None:
    """Launch the run in the background, without any API keys in its environment."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_round.py"), str(run_dir)],
        cwd=REPO_ROOT, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    status = read_json(run_dir / "status.json", {})
    write_json(run_dir / "pid.json", {"pid": proc.pid, "run_id": status["run_id"]})


# ------------------------------------------------------------------ reading it
def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)      # our own child: reap it
        if done == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def read_status(run_dir: Path) -> dict:
    """The run's status. A run whose process died is reported as failed."""
    run_dir = Path(run_dir)
    status = read_json(run_dir / "status.json", {})
    if status.get("state") != "running":
        return status
    pid = read_json(run_dir / "pid.json", {}).get("pid")
    if pid and not _alive(pid):
        status = read_json(run_dir / "status.json", {})      # may have just finished
        if status.get("state") == "running":
            fail(status, "The round stopped before it finished. Nothing was saved from "
                         "it, so you can safely start it again.")
            write_json(run_dir / "status.json", status)
    return status


def all_runs(results_dir: Path) -> list[tuple[Path, dict]]:
    dirs = sorted(p.parent for p in (Path(results_dir) / ROUNDS_DIR).glob("*/status.json"))
    return [(d, read_status(d)) for d in dirs]


def running(results_dir: Path) -> dict | None:
    for d, s in all_runs(results_dir):
        if s.get("state") == "running":
            return s | {"dir": str(d)}
    return None


def stop(run_dir: Path) -> None:
    """Stop a run this app started, and its training process with it."""
    pid = read_json(Path(run_dir) / "pid.json", {}).get("pid")
    if _alive(pid):
        os.killpg(pid, signal.SIGTERM)
    status = read_json(Path(run_dir) / "status.json", {})
    if status.get("state") == "running":
        fail(status, "You stopped this round.")
        write_json(Path(run_dir) / "status.json", status)


# --------------------------------------------------------------- step tracking
def fail(status: dict, message: str) -> None:
    """Turn the step that was running red, with a message in plain words."""
    active = [s for s in STEPS if status["steps"][s]["state"] == ACTIVE]
    waiting = [s for s in STEPS if status["steps"][s]["state"] == PENDING]
    step = (active or waiting or ["scores"])[0]
    status["steps"][step].update(state=FAILED, note=message)
    for s in active[1:]:
        status["steps"][s]["state"] = PENDING
    status.update(state="failed", error=message, finished=now())


def check_inputs(cfg) -> tuple[int, int]:
    """(videos listed, videos with keypoints), or a RoundError that says what to do."""
    meta, kp = cfg.paths.resolve("metadata_csv"), cfg.paths.resolve("keypoints_dir")
    if not meta.exists():
        raise RoundError("The list of videos is missing. Run `make metadata` first.")
    clips = pd.read_csv(meta).clip_id.astype(str)
    have = {p.stem for p in kp.glob("*.npz")} if kp.exists() else set()
    n = int(clips.isin(have).sum())
    if n < len(clips):
        raise RoundError(f"{len(clips) - n} of {len(clips)} videos have no keypoints "
                         "yet. Run `make extract` first.")
    return len(clips), n


_RUN = re.compile(r"^\[(\d+)/(\d+)\] ([^/]+)/([^/]+)/")
_ACC = re.compile(r"^\s+acc=([0-9.]+)")


class Progress:
    """Turns `run_grid.py` output lines into step states."""

    def __init__(self, status: dict, n_sign: int, n_signer: int):
        self.steps = status["steps"]
        self.total = {"sign_model": n_sign, "signer_model": n_signer}
        self.accs: dict[str, list[float]] = {"sign_model": [], "signer_model": []}
        self.current = ""
        self.count = {"sign_model": 0, "signer_model": 0}
        self.shown = False      # does this run's protocol feed the report card?

    def _set(self, step: str, state: str, note: str = "") -> None:
        self.steps[step].update(state=state, note=note or self.steps[step]["note"])

    def line(self, text: str) -> bool:
        """Feed one output line. Returns True if anything changed."""
        if m := _RUN.match(text):
            self._set("subset", DONE, "All other points removed")
            self.current = ("signer_model" if m[4].startswith("signer_id")
                            else "sign_model")
            if self.current == "signer_model" and self.total["sign_model"]:
                self._set("sign_model", DONE)
            # Sign scores are quoted for unseen signers only, as on the card.
            self.shown = not m[4].startswith("held_out_repetitions")
            k = self.count[self.current] + 1
            self._set(self.current, ACTIVE, f"Training {k} of {self.total[self.current]}")
            return True
        if (m := _ACC.match(text)) and self.current:
            accs = self.accs[self.current]
            if self.shown:
                accs.append(float(m[1]))
            self.count[self.current] += 1
            finished = self.count[self.current] >= self.total[self.current]
            self._set(self.current, DONE if finished else ACTIVE,
                      f"Right {100 * sum(accs) / len(accs):.0f}% of the time so far"
                      if not finished else
                      f"Right {100 * sum(accs) / len(accs):.0f}% of the time")
            return True
        if text.startswith("[grid]") and " runs in " in text:
            self._set("scores", ACTIVE, "Adding up the scores")
            return True
        return False


#: What a technical failure means, in words that say what to do about it.
PLAIN_ERRORS = [
    (r"out of memory|MPS backend out of memory",
     "The computer ran out of memory. Close other heavy apps and try again."),
    (r"No space left on device", "The disk is full. Free some space and try again."),
    (r"LeakageError",
     "The safety check found the same data in training and testing, so the round was "
     "stopped before it could give a false score."),
    (r"ConfigError", "The experiment settings file has a mistake in it."),
    (r"ModuleNotFoundError|ImportError",
     "A needed Python package is missing. Run `make setup`."),
    (r"FileNotFoundError", "A file this round needs is missing."),
]


def plain_error(output: str) -> str:
    for pattern, message in PLAIN_ERRORS:
        if re.search(pattern, output):
            return message
    return "Something went wrong while training. The technical details are in log.txt."


def count_runs(cfg) -> tuple[int, int]:
    """(sign runs, signer runs) the grid will do for one subset."""
    sign = signer = 0
    for s in cfg.split_cfgs:
        if s.kind == "signer_id_held_out_signs":
            signer += 1 if s.first_fold_only else s.n_sign_folds
        elif s.kind == "leave_signers_out":
            sign += 1 if s.first_fold_only else s.n_folds
        else:
            sign += 1
    per = len(cfg.seeds) * len(cfg.model_cfgs)
    return sign * per, signer * per


def execute(run_dir: Path) -> dict:
    """Run the round to the end, updating status.json as it goes."""
    run_dir = Path(run_dir)
    path = run_dir / "status.json"
    status = read_json(path, {})
    steps = status["steps"]
    save = lambda: write_json(path, status)                     # noqa: E731
    try:
        cfg = load_config(run_dir / "config.yaml")
        steps["videos"].update(state=ACTIVE, note="Checking the videos")
        save()
        n, _ = check_inputs(cfg)
        steps["videos"].update(state=DONE, note=f"{n:,} videos")
        steps["pose"].update(state=DONE, note="Already done, reusing saved keypoints")
        steps["subset"].update(state=ACTIVE, note="Keeping only the chosen points")
        save()

        progress = Progress(status, *count_runs(cfg))
        tail: list[str] = []
        with open(run_dir / "log.txt", "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(REPO_ROOT / "scripts" / "run_grid.py"),
                 "--config", str(run_dir / "config.yaml")],
                cwd=REPO_ROOT, text=True, bufsize=1,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                tail = (tail + [line])[-60:]
                if progress.line(line.rstrip("\n")):
                    save()
        if proc.wait() != 0:
            raise RoundError(plain_error("".join(tail)))
        steps["scores"].update(state=DONE, note="Scores saved")
        steps["curve"].update(state=DONE, note="Point added")
        status.update(state="done", finished=now())
    except RoundError as e:
        fail(status, str(e))
    except Exception as e:                  # never leave a round spinning forever
        fail(status, plain_error(f"{type(e).__name__}: {e}"))
    save()
    return status
