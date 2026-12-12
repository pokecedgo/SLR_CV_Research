"""MediaPipe Holistic estimator: 543 landmarks per frame.

Landmarks are written in the canonical order from spt.layout
(face, left hand, pose, right hand) -- NOT MediaPipe's own call order -- so the
published subset indices apply directly.

Requires mediapipe == 0.10.21; later releases removed `mp.solutions.holistic`.
See the pin note in requirements.txt.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .. import layout
from .base import PoseEstimationError, PoseEstimator, register

# Quiet the native TF/glog chatter before mediapipe is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@register
class MediaPipeHolistic(PoseEstimator):
    name = "mediapipe_holistic"
    n_landmarks = layout.N_TOTAL  # 543

    def __init__(
        self,
        min_detection_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
        model_complexity: int = 1,
        refine_face_landmarks: bool = False,
    ):
        """Defaults match the islr-subset reference extractor (0.4 / 0.4).

        `refine_face_landmarks` must stay False: refinement returns 478 face
        points instead of 468, which would shift every index above the face
        block and invalidate all published subsets.
        """
        if refine_face_landmarks:
            raise PoseEstimationError(
                "refine_face_landmarks=True yields 478 face points and breaks the "
                "543-point canonical layout; keep it False"
            )
        self._cfg = dict(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
            refine_face_landmarks=False,
        )
        self._holistic = None  # lazily built, so the object is fork-safe

    # ------------------------------------------------------------------ setup
    @property
    def holistic(self):
        if self._holistic is None:
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                raise PoseEstimationError(
                    f"mediapipe {mp.__version__} has no `solutions` API; "
                    "Holistic was removed after ~0.10.21. Pin mediapipe==0.10.21."
                )
            self._holistic = mp.solutions.holistic.Holistic(**self._cfg)
        return self._holistic

    def close(self) -> None:
        if self._holistic is not None:
            self._holistic.close()
            self._holistic = None

    # ------------------------------------------------------------- extraction
    def process_video(self, path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2

        path = Path(path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise PoseEstimationError(f"cannot open video {path}")

        coords_frames: list[np.ndarray] = []
        mask_frames: list[np.ndarray] = []
        vis_frames: list[np.ndarray] = []

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = self.holistic.process(frame_rgb)

                c, m, v = self._frame_arrays(results)
                coords_frames.append(c)
                mask_frames.append(m)
                vis_frames.append(v)
        finally:
            cap.release()

        if not coords_frames:
            raise PoseEstimationError(f"no decodable frames in {path}")

        coords = np.stack(coords_frames).astype(np.float32)
        mask = np.stack(mask_frames)
        visibility = np.stack(vis_frames).astype(np.float32)
        self.validate(coords, mask, visibility, self.n_landmarks)
        return coords, mask, visibility

    def _frame_arrays(self, results) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One frame -> (543,3) NaN-filled coords, (543,) mask, (543,) visibility."""
        coords = np.full((self.n_landmarks, 3), np.nan, dtype=np.float32)
        mask = np.zeros(self.n_landmarks, dtype=bool)
        visibility = np.zeros(self.n_landmarks, dtype=np.float32)

        # Canonical order: face, left hand, pose, right hand.
        groups = (
            (results.face_landmarks, layout.FACE_START, layout.N_FACE),
            (results.left_hand_landmarks, layout.LHAND_START, layout.N_HAND),
            (results.pose_landmarks, layout.POSE_START, layout.N_POSE),
            (results.right_hand_landmarks, layout.RHAND_START, layout.N_HAND),
        )

        for landmarks, start, expected_n in groups:
            if landmarks is None:
                continue  # stays NaN / mask False -- missing, not zero
            lms = landmarks.landmark
            if len(lms) != expected_n:
                raise PoseEstimationError(
                    f"expected {expected_n} landmarks at offset {start}, got {len(lms)}"
                )
            block = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            coords[start: start + expected_n] = block
            mask[start: start + expected_n] = True
            # Only the pose model reports per-landmark visibility; face and hand
            # models report none, so an observed point gets 1.0.
            if start == layout.POSE_START:
                visibility[start: start + expected_n] = np.array(
                    [getattr(lm, "visibility", 1.0) for lm in lms], dtype=np.float32
                )
            else:
                visibility[start: start + expected_n] = 1.0

        # A landmark can be reported as NaN by the model itself; keep mask honest.
        bad = np.isnan(coords).any(axis=1)
        mask[bad] = False
        visibility[bad] = 0.0
        coords[bad] = np.nan
        return coords, mask, visibility
