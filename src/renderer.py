"""Modern neon hand skeleton rendering and futuristic minimalist HUD UI."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.camera import CameraStatus
from src.config import GESTURE_DISPLAY_INFO, GestureType, UIConfig
from src.gesture_recognizer import GestureResult
from src.hand_tracker import HAND_CONNECTIONS, HandData


_FINGERTIP_INDICES = {4, 8, 12, 16, 20}
_PALM_POLYGON_INDICES = (0, 5, 9, 13, 17)

# Per-gesture neon sensor themes (BGR): (primary_glow, secondary_base, palm_fill)
_HAND_SENSOR_THEMES: dict[
    GestureType, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
] = {
    GestureType.NONE: ((255, 240, 60), (255, 130, 30), (110, 60, 15)),
    GestureType.TWO_FINGERS: ((255, 240, 60), (255, 130, 30), (110, 60, 15)),
    GestureType.HEART_HANDS: ((55, 50, 255), (25, 20, 210), (25, 20, 125)),
    GestureType.FIST: ((45, 245, 255), (20, 185, 240), (20, 105, 135)),
    GestureType.METAL: ((245, 95, 235), (60, 195, 255), (110, 40, 120)),
}


def _blend_rounded_panel(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_color: tuple[int, int, int],
    border_color: tuple[int, int, int],
    alpha: float = 0.62,
    radius: int = 12,
) -> None:
    """Draw a sleek translucent glassmorphic panel with rounded corners and thin neon border."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    pw, ph = x2 - x1, y2 - y1
    r = min(radius, pw // 2, ph // 2)

    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (pw - r, ph), 255, -1)
    cv2.rectangle(mask, (0, r), (pw, ph - r), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1)
    cv2.circle(mask, (pw - r, r), r, 255, -1)
    cv2.circle(mask, (r, ph - r), r, 255, -1)
    cv2.circle(mask, (pw - r, ph - r), r, 255, -1)

    overlay[mask > 0] = bg_color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)

    # Subtle outer neon border along rounded contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, contours, -1, border_color, 1, cv2.LINE_AA)


class VisualRenderer:
    """Renders neon cyber-hand tracking and a futuristic minimalist HUD."""

    def __init__(self, ui_config: UIConfig) -> None:
        self.ui = ui_config

    def render_hands(
        self,
        frame: np.ndarray,
        hands: list[HandData],
        gesture: GestureResult,
        elapsed_sec: float,
    ) -> np.ndarray:
        """Render glowing neon hand outlines, cyber joints, and fingertip accents."""
        if not hands:
            return frame

        h, w = frame.shape[:2]
        sw, sh = max(1, w // 2), max(1, h // 2)
        glow_small = np.zeros((sh, sw, 3), dtype=np.uint8)
        core_layer = np.zeros_like(frame)

        accent = tuple(
            int(c) for c in GESTURE_DISPLAY_INFO[gesture.active_gesture]["accent_bgr"]
        )
        primary_col, secondary_col, palm_fill = _HAND_SENSOR_THEMES.get(
            gesture.active_gesture,
            (self.ui.neon_cyan, self.ui.neon_blue, (110, 60, 15)),
        )
        pulse = 0.5 + 0.5 * math.sin(elapsed_sec * 4.5)

        for hand in hands:
            pts = hand.pixel_landmarks
            pts_half = (pts * 0.5).astype(np.int32)

            # Subtle cybernetic palm mesh fill
            palm_poly = pts[list(_PALM_POLYGON_INDICES)]
            palm_overlay = frame.copy()
            cv2.fillPoly(palm_overlay, [palm_poly], palm_fill)
            cv2.addWeighted(palm_overlay, 0.14, frame, 0.86, 0, dst=frame)

            # Multi-pass glowing bone connections
            for start_idx, end_idx in HAND_CONNECTIONS:
                p1 = tuple(int(v) for v in pts[start_idx])
                p2 = tuple(int(v) for v in pts[end_idx])
                hp1 = tuple(int(v) for v in pts_half[start_idx])
                hp2 = tuple(int(v) for v in pts_half[end_idx])

                is_palm_bone = start_idx in _PALM_POLYGON_INDICES and end_idx in _PALM_POLYGON_INDICES
                outer_col = secondary_col if is_palm_bone else primary_col
                mid_col = primary_col if is_palm_bone else accent

                # Soft glow stroke on half-res buffer
                cv2.line(glow_small, hp1, hp2, outer_col, 4, cv2.LINE_AA)
                # Crisp vibrant mid line + bright core on full-res layer
                cv2.line(core_layer, p1, p2, mid_col, 2, cv2.LINE_AA)
                cv2.line(core_layer, p1, p2, self.ui.neon_core, 1, cv2.LINE_AA)

            # Stylized cybernetic landmark nodes
            for idx in range(21):
                cx, cy = int(pts[idx, 0]), int(pts[idx, 1])
                hcx, hcy = int(pts_half[idx, 0]), int(pts_half[idx, 1])

                if idx in _FINGERTIP_INDICES:
                    ring_r = int(8 + 2 * pulse)
                    cv2.circle(glow_small, (hcx, hcy), max(3, ring_r // 2), primary_col, -1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), ring_r, primary_col, 1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 4, accent, -1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 2, self.ui.neon_core, -1, cv2.LINE_AA)
                elif idx == 0:
                    # Wrist anchor ring
                    cv2.circle(glow_small, (hcx, hcy), 5, secondary_col, -1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 9, secondary_col, 2, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 4, self.ui.neon_core, -1, cv2.LINE_AA)
                else:
                    cv2.circle(glow_small, (hcx, hcy), 2, secondary_col, -1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 4, secondary_col, -1, cv2.LINE_AA)
                    cv2.circle(core_layer, (cx, cy), 2, self.ui.neon_core, -1, cv2.LINE_AA)

            # Highlight heart center during Two-Hand Heart gesture
            if gesture.active_gesture == GestureType.HEART_HANDS and gesture.anchor_px is not None:
                px, py = gesture.anchor_px
                cv2.circle(glow_small, (px // 2, py // 2), 11, (55, 55, 255), -1, cv2.LINE_AA)
                cv2.circle(core_layer, (px, py), int(16 + 5 * pulse), (80, 80, 255), 1, cv2.LINE_AA)

        glow_blurred = cv2.GaussianBlur(glow_small, (0, 0), sigmaX=5.5)
        glow_full = cv2.resize(glow_blurred, (w, h), interpolation=cv2.INTER_LINEAR)

        out = cv2.addWeighted(frame, 1.0, glow_full, 0.85, 0)
        out = cv2.add(out, core_layer)
        return out

    def render_hud(
        self,
        frame: np.ndarray,
        hands: list[HandData],
        gesture: GestureResult,
        camera_status: CameraStatus,
        elapsed_sec: float,
        show_hud: bool = True,
    ) -> np.ndarray:
        """Render a clean minimal badge showing only the currently active filter at top-left."""
        if not show_hud or gesture.active_gesture == GestureType.NONE:
            return frame

        font = cv2.FONT_HERSHEY_SIMPLEX
        info = GESTURE_DISPLAY_INFO[gesture.active_gesture]
        accent = tuple(int(c) for c in info["accent_bgr"])  # type: ignore[arg-type]
        label = str(info["effect"]).upper()

        (tw, th), _ = cv2.getTextSize(label, font, 0.56, 1)
        x1, y1 = 18, 16
        x2 = x1 + 42 + tw + 18
        y2 = y1 + 40

        _blend_rounded_panel(
            frame, x1, y1, x2, y2, self.ui.hud_bg, accent, alpha=0.64, radius=12
        )
        cv2.circle(frame, (x1 + 20, (y1 + y2) // 2), 6, accent, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (x1 + 36, (y1 + y2) // 2 + th // 2),
            font,
            0.56,
            self.ui.text_primary,
            1,
            cv2.LINE_AA,
        )
        return frame

    def render_camera_error(
        self,
        width: int,
        height: int,
        error_message: str,
    ) -> np.ndarray:
        """Render a clean diagnostic screen if the webcam cannot be opened."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:, :] = (16, 18, 26)
        font = cv2.FONT_HERSHEY_SIMPLEX

        cx, cy = width // 2, height // 2
        half_w = min(340, max(200, width // 2 - 20))
        _blend_rounded_panel(
            canvas,
            cx - half_w,
            cy - 110,
            cx + half_w,
            cy + 110,
            (24, 26, 36),
            self.ui.status_err,
            alpha=0.92,
            radius=16,
        )

        title = "WEBCAM UNAVAILABLE"
        (tw, _), _ = cv2.getTextSize(title, font, 0.9, 2)
        cv2.putText(canvas, title, (cx - tw // 2, cy - 42), font, 0.9, self.ui.status_err, 2, cv2.LINE_AA)

        (ew, _), _ = cv2.getTextSize(error_message, font, 0.52, 1)
        cv2.putText(canvas, error_message, (cx - ew // 2, cy + 4), font, 0.52, self.ui.text_primary, 1, cv2.LINE_AA)

        hint = "Press [R] to Retry   |   Press [ESC] to Exit"
        (hw, _), _ = cv2.getTextSize(hint, font, 0.50, 1)
        cv2.putText(canvas, hint, (cx - hw // 2, cy + 58), font, 0.50, self.ui.neon_cyan, 1, cv2.LINE_AA)
        return canvas
