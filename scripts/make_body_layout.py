#!/usr/bin/env python3
"""Build configs/studio/body_layout.json, the drawing of a body used on the Rounds page.

It is a generic figure, not a person from any dataset. The body and hands are
placed by hand below. The face is MediaPipe's own average face model
(canonical_face_model.obj, Apache 2.0), so every face point sits where it
belongs. Run once; the result is committed.

    python scripts/make_body_layout.py [path/to/canonical_face_model.obj]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spt import layout  # noqa: E402

OBJ = ("https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/"
       "mediapipe/modules/face_geometry/data/canonical_face_model.obj")
OUT = ROOT / "configs" / "studio" / "body_layout.json"

# Drawing units: x runs 0-200 and y 0-250, down. The figure faces the reader,
# so its left hand is on the right of the picture.
FACE_CENTRE, FACE_SCALE = (100, 47), 3.55
POSE = {
    "nose": (100, 50), "left_eye_inner": (105, 40), "left_eye": (111, 40),
    "left_eye_outer": (117, 41), "left_ear": (128, 46), "mouth_left": (107, 63),
    "left_shoulder": (139, 105), "left_elbow": (162, 158), "left_wrist": (146, 128),
    "left_pinky": (150, 112), "left_index": (139, 110), "left_thumb": (135, 119),
    "left_hip": (124, 205), "left_knee": (126, 226), "left_ankle": (127, 240),
    "left_heel": (124, 244), "left_foot_index": (133, 246),
}
# One open hand, palm forward, wrist at the origin and fingers up.
HAND = [(0, 0), (-8, -4), (-14, -10), (-19, -16), (-23, -21),
        (-8, -20), (-10, -29), (-11, -35), (-12, -41),
        (-2, -22), (-2, -32), (-2, -39), (-2, -45),
        (4, -20), (5, -29), (6, -36), (7, -41),
        (9, -16), (12, -23), (14, -28), (16, -33)]
HAND_AT = (158, 122)


def mirror(p):
    return (200 - p[0], p[1])


def main() -> None:
    text = (Path(sys.argv[1]).read_text() if len(sys.argv) > 1
            else requests.get(OBJ, timeout=60).text)
    verts = [tuple(map(float, line.split()[1:4])) for line in text.splitlines()
             if line.startswith("v ")]
    assert len(verts) == layout.N_FACE, f"expected 468 face points, got {len(verts)}"
    face = [(FACE_CENTRE[0] + FACE_SCALE * x, FACE_CENTRE[1] - FACE_SCALE * y)
            for x, y, _ in verts]

    def pose(name):
        if name in POSE:
            return POSE[name]
        swapped = name.replace("right", "left")
        return mirror(POSE[swapped])

    left = [(HAND_AT[0] + 0.95 * x, HAND_AT[1] + 0.95 * y) for x, y in HAND]
    points = (face + left + [pose(n) for n in layout.POSE_LANDMARKS]
              + [mirror(p) for p in left])
    assert len(points) == layout.N_TOTAL
    OUT.write_text(json.dumps({
        "about": "A generic figure, not a real person. Made by scripts/make_body_layout.py",
        "size": [200, 250],
        "points": [[round(x, 1), round(y, 1)] for x, y in points]}) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
