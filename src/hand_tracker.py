"""MediaPipe HandLandmarker wrapper with adaptive One-Euro landmark smoothing."""

from __future__ import annotations

import math
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Avoid Matplotlib font/cache permission warnings inside restricted directories
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.config import HAND_LANDMARKER_MODEL_URL, TrackerConfig


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end) for conn in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
)


class _OneEuroFilter:
    """Vectorized One-Euro filter for smooth yet responsive 21x3 landmark tracking."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def update(self, x: np.ndarray, timestamp_sec: float) -> np.ndarray:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = timestamp_sec
            return x.copy()

        dt = max(timestamp_sec - self._t_prev, 1e-4)
        self._t_prev = timestamp_sec

        dx = (x - self._x_prev) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


@dataclass
class HandData:
    """Tracked hand landmarks and derived pixel anchor points."""

    landmarks: np.ndarray  # (21, 3) normalized [0..1]
    pixel_landmarks: np.ndarray  # (21, 2) int32 pixel coordinates
    handedness: str
    confidence: float
    center_px: tuple[int, int]
    pinch_point_px: tuple[int, int]


def ensure_model_exists(model_path: Path) -> Path:
    """Ensure the MediaPipe hand_landmarker.task file exists locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(model_path))
    return model_path


class HandTracker:
    """Detects and smooths 21-point hand landmarks in real time using MediaPipe Tasks."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        model_path = ensure_model_exists(config.model_path)

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._filters: dict[int, _OneEuroFilter] = {}
        self._last_timestamp_ms: int = -1

    def process(self, frame_bgr: np.ndarray, timestamp_sec: float) -> list[HandData]:
        """Detect and smooth hands from a BGR video frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(timestamp_sec * 1000.0)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            self._filters.clear()
            return []

        detected_count = len(result.hand_landmarks)
        for idx in list(self._filters.keys()):
            if idx >= detected_count:
                del self._filters[idx]

        hands: list[HandData] = []
        for idx, lm_list in enumerate(result.hand_landmarks):
            raw = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)

            if idx not in self._filters:
                self._filters[idx] = _OneEuroFilter(
                    min_cutoff=self.config.smoothing_min_cutoff,
                    beta=self.config.smoothing_beta,
                    d_cutoff=self.config.smoothing_d_cutoff,
                )

            smoothed = self._filters[idx].update(raw, timestamp_sec)
            px_coords = np.empty((21, 2), dtype=np.int32)
            px_coords[:, 0] = np.clip(np.round(smoothed[:, 0] * w), 0, w - 1).astype(np.int32)
            px_coords[:, 1] = np.clip(np.round(smoothed[:, 1] * h), 0, h - 1).astype(np.int32)

            palm_indices = (0, 5, 9, 13, 17)
            center_xy = np.mean(px_coords[palm_indices, :], axis=0)
            center_px = (int(center_xy[0]), int(center_xy[1]))

            pinch_xy = 0.5 * (px_coords[4] + px_coords[8])
            pinch_point_px = (int(pinch_xy[0]), int(pinch_xy[1]))

            handedness = "Hand"
            confidence = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = cat.category_name or "Hand"
                confidence = float(cat.score)

            hands.append(
                HandData(
                    landmarks=smoothed,
                    pixel_landmarks=px_coords,
                    handedness=handedness,
                    confidence=confidence,
                    center_px=center_px,
                    pinch_point_px=pinch_point_px,
                )
            )

        return hands

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None  # type: ignore[assignment]
