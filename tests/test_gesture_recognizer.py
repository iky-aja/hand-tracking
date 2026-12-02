"""Unit tests for geometric gesture recognition and temporal stabilization."""

from __future__ import annotations

import numpy as np

from src.config import GestureConfig, GestureType
from src.gesture_recognizer import GestureRecognizer


def _base_hand() -> np.ndarray:
    """Create a neutral normalized 21x3 hand skeleton template (upright, palm facing camera)."""
    lm = np.zeros((21, 3), dtype=np.float32)
    # Wrist & palm base
    lm[0] = [0.50, 0.80, 0.0]
    lm[1] = [0.43, 0.74, 0.0]
    lm[2] = [0.39, 0.65, 0.0]
    lm[5] = [0.44, 0.54, 0.0]
    lm[9] = [0.50, 0.52, 0.0]
    lm[13] = [0.56, 0.54, 0.0]
    lm[17] = [0.62, 0.57, 0.0]
    return lm


def _set_finger_extended(lm: np.ndarray, mcp: int, pip: int, dip: int, tip: int, dx: float = 0.0) -> None:
    base = lm[mcp].copy()
    lm[pip] = base + np.array([dx * 0.35, -0.10, 0.0], dtype=np.float32)
    lm[dip] = base + np.array([dx * 0.70, -0.19, 0.0], dtype=np.float32)
    lm[tip] = base + np.array([dx * 1.00, -0.27, 0.0], dtype=np.float32)


def _set_finger_curled(lm: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> None:
    base = lm[mcp].copy()
    lm[pip] = base + np.array([0.0, -0.05, -0.02], dtype=np.float32)
    lm[dip] = base + np.array([0.0, 0.04, -0.03], dtype=np.float32)
    lm[tip] = base + np.array([0.0, 0.11, -0.02], dtype=np.float32)


def make_two_fingers_landmarks() -> np.ndarray:
    lm = _base_hand()
    lm[3] = [0.43, 0.60, -0.02]
    lm[4] = [0.49, 0.59, -0.03]
    _set_finger_extended(lm, 5, 6, 7, 8, dx=-0.04)
    _set_finger_extended(lm, 9, 10, 11, 12, dx=0.04)
    _set_finger_curled(lm, 13, 14, 15, 16)
    _set_finger_curled(lm, 17, 18, 19, 20)
    return lm


def make_two_hand_heart_landmarks() -> tuple[np.ndarray, np.ndarray]:
    """Create left and right hand skeletons forming the 🫶 two-hand heart gesture."""
    left = np.zeros((21, 3), dtype=np.float32)
    left[0] = [0.36, 0.68, 0.0]
    left[5] = [0.40, 0.48, 0.0]
    left[9] = [0.39, 0.52, 0.0]
    left[13] = [0.38, 0.56, 0.0]
    left[17] = [0.37, 0.60, 0.0]
    left[4] = [0.49, 0.58, 0.0]   # Thumb tip meets bottom center
    left[8] = [0.49, 0.36, 0.0]   # Index tip arches to top center
    left[12] = [0.48, 0.39, 0.0]

    right = left.copy()
    right[:, 0] = 1.0 - left[:, 0]  # Mirror horizontally around x=0.5
    return left, right


def make_fist_landmarks() -> np.ndarray:
    lm = _base_hand()
    lm[3] = [0.44, 0.59, -0.03]
    lm[4] = [0.51, 0.59, -0.04]
    _set_finger_curled(lm, 5, 6, 7, 8)
    _set_finger_curled(lm, 9, 10, 11, 12)
    _set_finger_curled(lm, 13, 14, 15, 16)
    _set_finger_curled(lm, 17, 18, 19, 20)
    return lm


def make_open_palm_landmarks() -> np.ndarray:
    lm = _base_hand()
    lm[3] = [0.33, 0.56, 0.0]
    lm[4] = [0.27, 0.48, 0.0]
    _set_finger_extended(lm, 5, 6, 7, 8, dx=-0.04)
    _set_finger_extended(lm, 9, 10, 11, 12, dx=0.0)
    _set_finger_extended(lm, 13, 14, 15, 16, dx=0.03)
    _set_finger_extended(lm, 17, 18, 19, 20, dx=0.06)
    return lm


def make_metal_landmarks(thumb_out: bool = False) -> np.ndarray:
    lm = _base_hand()
    if thumb_out:
        lm[3] = [0.33, 0.58, 0.0]
        lm[4] = [0.26, 0.52, 0.0]
    else:
        lm[3] = [0.45, 0.60, -0.02]
        lm[4] = [0.53, 0.59, -0.03]
    _set_finger_extended(lm, 5, 6, 7, 8, dx=-0.03)
    _set_finger_curled(lm, 9, 10, 11, 12)
    _set_finger_curled(lm, 13, 14, 15, 16)
    _set_finger_extended(lm, 17, 18, 19, 20, dx=0.05)
    return lm


class _FakeHand:
    def __init__(self, lm: np.ndarray) -> None:
        self.landmarks = lm
        self.center_px = (320, 240)
        self.pinch_point_px = (300, 200)


def test_classify_two_fingers_rain() -> None:
    rec = GestureRecognizer(GestureConfig())
    gesture, conf = rec.classify_landmarks(make_two_fingers_landmarks(), aspect_ratio=16 / 9)
    assert gesture == GestureType.TWO_FINGERS
    assert conf > 0.7


def test_classify_two_hand_heart() -> None:
    rec = GestureRecognizer(GestureConfig())
    left, right = make_two_hand_heart_landmarks()
    matched, conf, center = rec.classify_two_hand_heart(left, right, aspect_ratio=16 / 9)
    assert matched
    assert conf > 0.75
    assert center is not None

    for i in range(4):
        res = rec.update(
            [_FakeHand(left), _FakeHand(right)],
            timestamp_sec=1.0 + i * 0.033,
            aspect_ratio=16 / 9,
            frame_shape=(720, 1280),
        )
    assert res.active_gesture == GestureType.HEART_HANDS


def test_two_fists_do_not_trigger_two_hand_heart() -> None:
    rec = GestureRecognizer(GestureConfig())
    fist_l = make_fist_landmarks()
    fist_l[:, 0] -= 0.12
    fist_r = make_fist_landmarks()
    fist_r[:, 0] += 0.12
    matched, _, _ = rec.classify_two_hand_heart(fist_l, fist_r, aspect_ratio=16 / 9)
    assert not matched


def test_classify_fist_disco() -> None:
    rec = GestureRecognizer(GestureConfig())
    gesture, conf = rec.classify_landmarks(make_fist_landmarks(), aspect_ratio=16 / 9)
    assert gesture == GestureType.FIST
    assert conf > 0.7


def test_classify_metal_fireworks() -> None:
    rec = GestureRecognizer(GestureConfig())
    for thumb_out in (False, True):
        gesture, conf = rec.classify_landmarks(
            make_metal_landmarks(thumb_out=thumb_out), aspect_ratio=16 / 9
        )
        assert gesture == GestureType.METAL
        assert conf > 0.7


def test_metal_and_two_fingers_are_mutually_exclusive() -> None:
    rec = GestureRecognizer(GestureConfig())
    metal_g, _ = rec.classify_landmarks(make_metal_landmarks(), aspect_ratio=16 / 9)
    two_g, _ = rec.classify_landmarks(make_two_fingers_landmarks(), aspect_ratio=16 / 9)
    assert metal_g == GestureType.METAL
    assert two_g == GestureType.TWO_FINGERS
    assert metal_g != two_g


def test_open_palm_is_none() -> None:
    rec = GestureRecognizer(GestureConfig())
    gesture, _ = rec.classify_landmarks(make_open_palm_landmarks(), aspect_ratio=16 / 9)
    assert gesture == GestureType.NONE


def test_temporal_stabilization_prevents_flicker() -> None:
    cfg = GestureConfig(history_window=6, activation_frames=4, release_frames=5, switch_cooldown_sec=0.2)
    rec = GestureRecognizer(cfg)

    # Single-frame spike should NOT trigger Rain
    res = rec.update([_FakeHand(make_two_fingers_landmarks())], timestamp_sec=1.0)
    assert res.active_gesture == GestureType.NONE

    # Sustained frames activate Rain
    for i in range(4):
        res = rec.update([_FakeHand(make_two_fingers_landmarks())], timestamp_sec=1.05 + i * 0.033)
    assert res.active_gesture == GestureType.TWO_FINGERS

    # Single noisy NONE frame should keep Rain active
    res = rec.update([], timestamp_sec=1.25)
    assert res.active_gesture == GestureType.TWO_FINGERS

    # Sustained no-hand frames release back to NONE
    for i in range(5):
        res = rec.update([], timestamp_sec=1.30 + i * 0.033)
    assert res.active_gesture == GestureType.NONE
