"""The pins that keep this project working are load-bearing, so assert them."""

from __future__ import annotations

import re
from pathlib import Path

REQ = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text()


def test_mediapipe_is_pinned_exactly():
    """Later releases deleted mp.solutions.holistic, which this study needs."""
    assert re.search(r"^mediapipe==0\.10\.21\s*$", REQ, re.M), (
        "mediapipe must be pinned exactly; a range would pull a release with no "
        "Holistic model"
    )


def test_numpy_held_below_two():
    assert re.search(r"^numpy<2\s*$", REQ, re.M)


def test_pyarrow_held_below_eighteen():
    """pyarrow >= 18 requires numpy >= 2, which mediapipe forbids."""
    assert re.search(r"^pyarrow<18\s*$", REQ, re.M)


def test_pins_carry_their_reasoning():
    for pin in ("mediapipe==0.10.21", "pyarrow<18"):
        idx = REQ.index(pin)
        preceding = REQ[:idx].rstrip().splitlines()[-1]
        assert preceding.lstrip().startswith("#"), (
            f"{pin} has no comment explaining why it is pinned"
        )


def test_colab_installs_are_not_cut_short_by_a_comment():
    """`!pip install a b  # why c d` never installs c or d."""
    import json

    nb = json.loads((Path(__file__).resolve().parents[1]
                     / "notebooks/colab.ipynb").read_text())
    for cell in nb["cells"]:
        for line in "".join(cell["source"]).splitlines():
            if line.startswith("!pip"):
                assert " #" not in line, line
