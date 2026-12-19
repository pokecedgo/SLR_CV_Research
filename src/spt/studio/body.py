"""The generic figure used to show which points a set keeps. Not a real person."""

from __future__ import annotations

import json
from functools import lru_cache

from .. import layout
from ..subsets import load_subsets
from .store import CONFIG_DIR

# Lines of the drawn figure, as pairs of keypoint numbers.
_P, _L, _R = layout.POSE_START, layout.LHAND_START, layout.RHAND_START
_FINGERS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11),
            (11, 12), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)]
_BODY = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
BONES = ([[_P + a, _P + b] for a, b in _BODY]
         + [[s + a, s + b] for s in (_L, _R) for a, b in _FINGERS])


@lru_cache(maxsize=1)
def body_points() -> list[list[float]]:
    pts = json.loads((CONFIG_DIR / "body_layout.json").read_text())["points"]
    (ax, ay), (bx, by) = pts[_P + 11], pts[_P + 12]
    # One extra point some sets add: the middle of the chest, between the shoulders.
    return [*pts, [(ax + bx) / 2, (ay + by) / 2]]


def kept_points(subset: str) -> list[int]:
    s = load_subsets().get(subset)
    return [*s.indices, *([layout.N_TOTAL] if s.derived else [])] if s else []
