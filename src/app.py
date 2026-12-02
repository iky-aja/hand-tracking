"""Main application orchestrating webcam input, tracking, gestures, effects, and UI."""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.camera import CameraStatus, WebcamCapture
from src.config import AppConfig, GestureType
from src.effects.manager import EffectManager
from src.gesture_recognizer import GestureRecognizer, GestureResult
from src.hand_tracker import HandData, HandTracker
from src.renderer import VisualRenderer


class HandTrackingApp:
    """Interactive real-time AI hand tracking and visual effects application."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.camera = WebcamCapture(self.config.camera)
        self.tracker = HandTracker(self.config.tracker)
        self.recognizer = GestureRecognizer(self.config.gesture)
        self.effects = EffectManager(
            fade_in_speed=self.config.effect_fade_in_speed,
            fade_out_speed=self.config.effect_fade_out_speed,
        )
        self.renderer = VisualRenderer(self.config.ui)

        self._show_hud: bool = True
        self._start_time: float = time.perf_counter()
        self._last_time: float = self._start_time

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: float | None = None,
        camera_status: CameraStatus | None = None,
    ) -> tuple[np.ndarray, list[HandData], GestureResult]:
        """Process a single BGR frame through tracking, gesture detection, effects, and HUD."""
        now = timestamp_sec if timestamp_sec is not None else time.perf_counter()
        dt = max(1e-4, min(now - self._last_time, 0.1))
        self._last_time = now
        elapsed = max(0.0, now - self._start_time)

        h, w = frame.shape[:2]
        aspect_ratio = w / max(1.0, float(h))

        hands = self.tracker.process(frame, now)
        gesture = self.recognizer.update(
            hands,
            now,
            aspect_ratio=aspect_ratio,
            frame_shape=(h, w),
        )

        working = frame.copy()
        self.effects.update(
            dt=dt,
            frame_shape=(h, w),
            active_gesture=gesture.active_gesture,
            anchor_px=gesture.anchor_px,
        )

        output = self.effects.render(working)
        output = self.renderer.render_hands(output, hands, gesture, elapsed_sec=elapsed)

        status = camera_status or self.camera.status
        output = self.renderer.render_hud(
            output,
            hands=hands,
            gesture=gesture,
            camera_status=status,
            elapsed_sec=elapsed,
            show_hud=self._show_hud,
        )
        return output, hands, gesture

    def run(self, max_frames: int | None = None) -> int:
        """Start the real-time webcam loop. Returns exit code (0 on clean exit)."""
        camera_ready = self.camera.open()
        window_name = self.config.ui.window_title
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.config.camera.width, self.config.camera.height)

        frame_count = 0
        try:
            while True:
                if max_frames is not None and frame_count >= max_frames:
                    break

                if camera_ready:
                    ok, frame = self.camera.read()
                    if not ok or frame is None:
                        camera_ready = False
                        continue

                    rendered, _, _ = self.process_frame(frame)
                    cv2.imshow(window_name, rendered)
                    frame_count += 1
                else:
                    err_msg = self.camera.status.error_message or "Webcam tidak ditemukan."
                    err_frame = self.renderer.render_camera_error(
                        self.config.camera.width,
                        self.config.camera.height,
                        err_msg,
                    )
                    cv2.imshow(window_name, err_frame)
                    frame_count += 1

                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                if key in (ord("h"), ord("H")):
                    self._show_hud = not self._show_hud
                elif key in (ord("r"), ord("R")) and not camera_ready:
                    camera_ready = self.camera.open()

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.close()

        return 0

    def close(self) -> None:
        """Cleanly release camera, tracker, and OpenCV windows."""
        self.camera.release()
        self.tracker.close()
        cv2.destroyAllWindows()
