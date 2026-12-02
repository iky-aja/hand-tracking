"""Central configuration for the Real-Time AI Hand Tracking Interactive Effects app."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class GestureType(str, Enum):
    """Supported hand gesture states."""

    NONE = "NONE"
    TWO_FINGERS = "RAIN"
    HEART_HANDS = "HEART"
    FIST = "DISCO"
    METAL = "FIREWORKS"


GESTURE_DISPLAY_INFO: dict[GestureType, dict[str, str | tuple[int, int, int]]] = {
    GestureType.NONE: {
        "label": "TRACKING READY",
        "effect": "Standby",
        "accent_bgr": (255, 220, 40),
    },
    GestureType.TWO_FINGERS: {
        "label": "TWO FINGERS",
        "effect": "Storm & Rain",
        "accent_bgr": (255, 200, 70),
    },
    GestureType.HEART_HANDS: {
        "label": "HEART HANDS",
        "effect": "Red Love Burst",
        "accent_bgr": (55, 55, 255),
    },
    GestureType.FIST: {
        "label": "FIST DETECTED",
        "effect": "Club Disco",
        "accent_bgr": (45, 240, 255),
    },
    GestureType.METAL: {
        "label": "METAL / ROCK ON",
        "effect": "NYE Fireworks",
        "accent_bgr": (65, 210, 255),
    },
}


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture configuration."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True)
class TrackerConfig:
    """MediaPipe hand landmarker & landmark smoothing configuration."""

    model_path: Path = DEFAULT_MODEL_PATH
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.6
    min_hand_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    # One-Euro style adaptive smoothing parameters
    smoothing_min_cutoff: float = 1.6
    smoothing_beta: float = 0.04
    smoothing_d_cutoff: float = 1.0


@dataclass(frozen=True)
class GestureConfig:
    """Gesture classification & temporal stabilization configuration."""

    history_window: int = 6
    activation_frames: int = 4
    release_frames: int = 5
    switch_cooldown_sec: float = 0.25

    # Finger extension angle thresholds (degrees at PIP/IP joint)
    finger_extended_min_angle: float = 148.0
    finger_curled_max_angle: float = 120.0

    # Normalized distance thresholds (relative to palm_size)
    two_hand_heart_max_top_gap: float = 0.85
    two_hand_heart_max_thumb_gap: float = 0.85
    two_hand_heart_min_wrist_sep: float = 0.65
    fist_max_tip_to_palm_dist: float = 0.92


@dataclass(frozen=True)
class UIConfig:
    """Futuristic HUD & neon hand skeleton palette (BGR colors)."""

    window_title: str = "AI Hand Tracking - Interactive Effects"
    neon_cyan: tuple[int, int, int] = (255, 240, 60)
    neon_blue: tuple[int, int, int] = (255, 130, 30)
    neon_core: tuple[int, int, int] = (255, 255, 235)
    hud_bg: tuple[int, int, int] = (18, 20, 28)
    hud_border: tuple[int, int, int] = (240, 200, 60)
    text_primary: tuple[int, int, int] = (245, 248, 255)
    text_muted: tuple[int, int, int] = (175, 185, 205)
    status_ok: tuple[int, int, int] = (130, 245, 90)
    status_warn: tuple[int, int, int] = (90, 200, 255)
    status_err: tuple[int, int, int] = (95, 95, 255)


@dataclass(frozen=True)
class AppConfig:
    """Top-level application settings."""

    camera: CameraConfig = CameraConfig()
    tracker: TrackerConfig = TrackerConfig()
    gesture: GestureConfig = GestureConfig()
    ui: UIConfig = UIConfig()
    effect_fade_in_speed: float = 4.2
    effect_fade_out_speed: float = 3.2
