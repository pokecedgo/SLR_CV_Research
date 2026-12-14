"""Canonical 543-point MediaPipe Holistic index layout.

IMPORTANT — index order is NOT pose-first.

We deliberately adopt the layout used by the dos Santos `islr-subset` repo
(github.com/danielelvs/islr-subset, MIT), because every published subset index
list we reuse is defined against it. Changing the order would silently
invalidate all of them.

    [  0 : 468 )  face       (468 points)
    [468 : 489 )  left hand  ( 21 points)
    [489 : 522 )  pose       ( 33 points)
    [522 : 543 )  right hand ( 21 points)
                  ------------------------
                  543 points total

Source: islr-subset/src/preprocessing/landmark_subsets.py module docstring and
islr-subset/src/extraction/mediapipe_extractor.py, whose `extract_landmarks`
builds the row in exactly this order (face, hand_0, pose, hand_1).
"""

from __future__ import annotations

N_FACE = 468
N_HAND = 21
N_POSE = 33
N_TOTAL = N_FACE + N_HAND + N_POSE + N_HAND  # 543

FACE_START, FACE_END = 0, 468
LHAND_START, LHAND_END = 468, 489
POSE_START, POSE_END = 489, 522
RHAND_START, RHAND_END = 522, 543

REGIONS: dict[str, tuple[int, int]] = {
    "face": (FACE_START, FACE_END),
    "left_hand": (LHAND_START, LHAND_END),
    "pose": (POSE_START, POSE_END),
    "right_hand": (RHAND_START, RHAND_END),
}

# MediaPipe Pose landmark names, in model order (index 0..32).
POSE_LANDMARKS = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]
assert len(POSE_LANDMARKS) == N_POSE

HAND_LANDMARKS = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
assert len(HAND_LANDMARKS) == N_HAND


def pose_index(name: str) -> int:
    """Global index of a named pose landmark.

    Raises ValueError naming the available landmarks, rather than letting
    list.index raise a bare "x is not in list".
    """
    if name not in POSE_LANDMARKS:
        raise ValueError(
            f"unknown pose landmark {name!r}; expected one of {POSE_LANDMARKS}"
        )
    return POSE_START + POSE_LANDMARKS.index(name)


# Shoulders drive normalization (centre) and scale (inter-shoulder distance).
LEFT_SHOULDER = pose_index("left_shoulder")    # 500
RIGHT_SHOULDER = pose_index("right_shoulder")  # 501


def region_of(index: int) -> str:
    """Return the region name owning a global landmark index."""
    for name, (lo, hi) in REGIONS.items():
        if lo <= index < hi:
            return name
    raise ValueError(f"index {index} out of range [0, {N_TOTAL})")


def describe(index: int) -> str:
    """Human-readable name for a global index, e.g. 'pose:left_shoulder'."""
    region = region_of(index)
    if region == "face":
        return f"face:{index}"
    if region == "pose":
        return f"pose:{POSE_LANDMARKS[index - POSE_START]}"
    if region == "left_hand":
        return f"left_hand:{HAND_LANDMARKS[index - LHAND_START]}"
    return f"right_hand:{HAND_LANDMARKS[index - RHAND_START]}"
