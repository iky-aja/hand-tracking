"""Webcam capture management with graceful error handling and FPS measurement."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import CameraConfig


@dataclass
class CameraStatus:
    """Snapshot of the camera state for HUD display."""

    connected: bool
    resolution: tuple[int, int]
    fps: float
    error_message: str | None = None


class WebcamCapture:
    """Manages OpenCV VideoCapture lifecycle, frame reading, and FPS calculation."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self._last_frame_time: float | None = None
        self._fps_ema: float = 0.0
        self._error_message: str | None = None
        self._resolution: tuple[int, int] = (config.width, config.height)

    def open(self) -> bool:
        """Open the configured webcam device, returning True if successful."""
        self.release()
        self._error_message = None

        backends: list[int] = []
        if platform.system() == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.config.device_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    self._cap = cap
                    h, w = test_frame.shape[:2]
                    self._resolution = (w, h)
                    self._last_frame_time = time.perf_counter()
                    return True
                cap.release()

        self._error_message = (
            f"Webcam index {self.config.device_index} tidak tersedia atau sedang digunakan."
        )
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a frame from the webcam, optionally mirroring it and updating FPS."""
        if self._cap is None or not self._cap.isOpened():
            self._error_message = "Koneksi webcam terputus."
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            self._error_message = "Gagal membaca frame dari webcam."
            return False, None

        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = max(now - self._last_frame_time, 1e-6)
            instant_fps = 1.0 / dt
            if self._fps_ema == 0.0:
                self._fps_ema = instant_fps
            else:
                self._fps_ema = 0.15 * instant_fps + 0.85 * self._fps_ema
        self._last_frame_time = now

        if self.config.mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        self._resolution = (w, h)
        self._error_message = None
        return True, frame

    @property
    def status(self) -> CameraStatus:
        """Return current camera status metadata."""
        connected = self._cap is not None and self._cap.isOpened() and self._error_message is None
        return CameraStatus(
            connected=connected,
            resolution=self._resolution,
            fps=self._fps_ema,
            error_message=self._error_message,
        )

    def release(self) -> None:
        """Release the underlying VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
