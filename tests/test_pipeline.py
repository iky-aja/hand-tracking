"""Integration tests for the end-to-end frame processing pipeline and UI renderer."""

from __future__ import annotations

import numpy as np

from src.app import HandTrackingApp
from src.camera import CameraStatus
from src.config import AppConfig, GestureType, UIConfig
from src.gesture_recognizer import GestureResult
from src.hand_tracker import HandData
from src.renderer import VisualRenderer


def test_process_frame_no_hand_is_clean_and_active_filter_shows_badge() -> None:
    app = HandTrackingApp(AppConfig())
    try:
        frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        status = CameraStatus(connected=True, resolution=(1280, 720), fps=30.0)
        out, hands, gesture = app.process_frame(frame, timestamp_sec=1.0, camera_status=status)

        assert hands == []
        assert gesture.active_gesture == GestureType.NONE
        assert out.shape == frame.shape
        assert out.dtype == np.uint8
        # Clean camera view: no clutter overlays when no filter is running
        assert np.array_equal(out, frame)

        # When a filter is active, only the top-left badge region is rendered
        hud_out = app.renderer.render_hud(
            frame.copy(),
            hands=[],
            gesture=GestureResult(GestureType.FIST, GestureType.FIST, 0.9, (640, 360)),
            camera_status=status,
            elapsed_sec=1.0,
        )
        assert not np.array_equal(hud_out[:80, :360], frame[:80, :360])
        assert np.array_equal(hud_out[100:, :], frame[100:, :])
    finally:
        app.close()


def test_render_neon_hand_and_camera_error_screen() -> None:
    renderer = VisualRenderer(UIConfig())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    px = np.tile(np.array([[320, 240]], dtype=np.int32), (21, 1))
    for i in range(21):
        px[i] = [280 + (i % 5) * 20, 300 - (i // 5) * 30]
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = px[:, 0] / 640.0
    lm[:, 1] = px[:, 1] / 480.0

    fake_hand = HandData(
        landmarks=lm,
        pixel_landmarks=px,
        handedness="Right",
        confidence=0.98,
        center_px=(320, 240),
        pinch_point_px=(305, 210),
    )
    gesture = GestureResult(
        active_gesture=GestureType.HEART_HANDS,
        raw_gesture=GestureType.HEART_HANDS,
        confidence=0.95,
        anchor_px=(305, 210),
    )
    out = renderer.render_hands(frame.copy(), [fake_hand], gesture, elapsed_sec=1.2)
    assert out.shape == frame.shape
    assert out.sum() > 0

    err = renderer.render_camera_error(640, 480, "Webcam not found")
    assert err.shape == (480, 640, 3)
    assert err.sum() > 0


def test_hand_sensor_colors_distinct_per_effect() -> None:
    renderer = VisualRenderer(UIConfig())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    px = np.array([[280 + (i % 5) * 20, 300 - (i // 5) * 30] for i in range(21)], dtype=np.int32)
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = px[:, 0] / 640.0
    lm[:, 1] = px[:, 1] / 480.0
    hand = HandData(
        landmarks=lm,
        pixel_landmarks=px,
        handedness="Right",
        confidence=0.98,
        center_px=(320, 240),
        pinch_point_px=(305, 210),
    )

    rain_img = renderer.render_hands(
        frame.copy(),
        [hand],
        GestureResult(GestureType.TWO_FINGERS, GestureType.TWO_FINGERS, 0.9, (320, 240)),
        elapsed_sec=1.0,
    )
    love_img = renderer.render_hands(
        frame.copy(),
        [hand],
        GestureResult(GestureType.HEART_HANDS, GestureType.HEART_HANDS, 0.9, (320, 240)),
        elapsed_sec=1.0,
    )
    disco_img = renderer.render_hands(
        frame.copy(),
        [hand],
        GestureResult(GestureType.FIST, GestureType.FIST, 0.9, (320, 240)),
        elapsed_sec=1.0,
    )

    # Rain: blue channel dominates red; Love: red channel dominates blue; Disco: yellow (G & R > B)
    assert rain_img[:, :, 0].sum() > rain_img[:, :, 2].sum()
    assert love_img[:, :, 2].sum() > love_img[:, :, 0].sum()
    assert disco_img[:, :, 1].sum() > disco_img[:, :, 0].sum()
    assert disco_img[:, :, 2].sum() > disco_img[:, :, 0].sum()
