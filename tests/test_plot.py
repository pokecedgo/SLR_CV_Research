"""Figures must describe the data they show."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_plot as P  # noqa: E402


def test_subtitle_counts_seeds_from_the_data():
    assert P._averaged_over(pd.DataFrame({"accuracy_count": [3, 3]})) == "Mean over 3 seeds"
    assert "no error bars" in P._averaged_over(pd.DataFrame({"accuracy_count": [1]}))
    assert "1-3" in P._averaged_over(pd.DataFrame({"accuracy_count": [1, 3]}))
