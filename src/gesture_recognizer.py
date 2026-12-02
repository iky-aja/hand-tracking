"""Geometric hand gesture recognition with temporal stabilization and cooldown."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from src.config import GestureConfig, GestureType


@dataclass
class GestureResult:
    """Stabilized gesture classification output for the current frame."""

    active_gesture: GestureType
    raw_gesture: GestureType
    confidence: float
    anchor_px: tuple[int, int] | None = None


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute angle ABC in degrees for 2D/3D vectors."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = max(-1.0, min(1.0, cosine))
    return float(np.degrees(np.arccos(cosine)))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _to_aspect_pts(landmarks: np.ndarray, aspect_ratio: float) -> np.ndarray:
    pts = np.empty((21, 2), dtype=np.float32)
    pts[:, 0] = landmarks[:, 0] * aspect_ratio
    pts[:, 1] = landmarks[:, 1]
    return pts


class GestureRecognizer:
    """Recognizes Two Fingers (Rain), Two-Hand Heart (Love), Fist (Disco), and Metal (Fireworks)."""

    def __init__(self, config: GestureConfig) -> None:
        self.config = config
        self._history: deque[GestureType] = deque(maxlen=config.history_window)
        self._stable_gesture: GestureType = GestureType.NONE
        self._last_switch_time: float = -10.0

    def classify_two_hand_heart(
        self,
        lm_a: np.ndarray,
        lm_b: np.ndarray,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> tuple[bool, float, np.ndarray | None]:
        """Detect the two-hand heart gesture from two 21x3 hand skeletons."""
        if lm_a.shape[0] < 21 or lm_b.shape[0] < 21:
            return False, 0.0, None

        a = _to_aspect_pts(lm_a, aspect_ratio)
        b = _to_aspect_pts(lm_b, aspect_ratio)

        palm_a = max(_dist(a[0], a[9]), _dist(a[5], a[17]), 1e-4)
        palm_b = max(_dist(b[0], b[9]), _dist(b[5], b[17]), 1e-4)
        scale = max(palm_a, palm_b)

        # Two hands must be distinct, not overlapping wrists
        wrist_sep = _dist(a[0], b[0]) / scale
        if wrist_sep < self.config.two_hand_heart_min_wrist_sep:
            return False, 0.0, None

        # Top arch: closest upper fingertips (index 8 or middle 12) meeting
        top_pairs = (
            (a[8], b[8]),
            (a[12], b[12]),
            (a[8], b[12]),
            (a[12], b[8]),
        )
        best_p1, best_p2 = min(top_pairs, key=lambda pair: _dist(pair[0], pair[1]))
        top_gap = _dist(best_p1, best_p2) / scale

        # Bottom tip: thumb tips (4) meeting
        thumb_gap = _dist(a[4], b[4]) / scale

        if (
            top_gap > self.config.two_hand_heart_max_top_gap
            or thumb_gap > self.config.two_hand_heart_max_thumb_gap
        ):
            return False, 0.0, None

        top_mid = 0.5 * (best_p1 + best_p2)
        thumb_mid = 0.5 * (a[4] + b[4])

        # Heart orientation check: upper arch must sit above the thumb bottom tip
        vertical_span = (thumb_mid[1] - top_mid[1]) / scale
        if vertical_span < 0.14 or _dist(top_mid, thumb_mid) / scale < 0.24:
            return False, 0.0, None

        # Ensure fingers are forming an open arch rather than two closed fists pressed together
        arch_a = _dist(a[8], a[0]) / palm_a
        arch_b = _dist(b[8], b[0]) / palm_b
        if arch_a < 0.90 or arch_b < 0.90:
            return False, 0.0, None

        closeness = 1.0 - 0.5 * (
            top_gap / self.config.two_hand_heart_max_top_gap
            + thumb_gap / self.config.two_hand_heart_max_thumb_gap
        )
        conf = min(1.0, 0.76 + 0.24 * max(0.0, closeness))
        center_norm = np.array(
            [
                0.25 * (lm_a[4, 0] + lm_b[4, 0] + lm_a[8, 0] + lm_b[8, 0]),
                0.25 * (lm_a[4, 1] + lm_b[4, 1] + lm_a[8, 1] + lm_b[8, 1]),
            ],
            dtype=np.float32,
        )
        return True, conf, center_norm

    def classify_landmarks(
        self,
        landmarks: np.ndarray,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> tuple[GestureType, float]:
        """Classify a single hand's 21x3 landmarks into a raw GestureType and confidence."""
        if landmarks.shape[0] < 21:
            return GestureType.NONE, 0.0

        pts = _to_aspect_pts(landmarks, aspect_ratio)

        wrist = pts[0]
        palm_center = np.mean(pts[(0, 5, 9, 13, 17), :], axis=0)
        palm_size = max(_dist(wrist, pts[9]), _dist(pts[5], pts[17]), 1e-4)

        def finger_extended(mcp: int, pip: int, dip: int, tip: int) -> bool:
            ang_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
            ang_dip = _angle_deg(pts[pip], pts[dip], pts[tip])
            radial = _dist(pts[tip], wrist) > _dist(pts[pip], wrist) * 1.12
            return (
                ang_pip >= self.config.finger_extended_min_angle
                and ang_dip >= self.config.finger_extended_min_angle - 8.0
                and radial
            )

        def finger_curled(mcp: int, pip: int, dip: int, tip: int) -> bool:
            ang_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
            tip_to_wrist = _dist(pts[tip], wrist)
            pip_to_wrist = _dist(pts[pip], wrist)
            tip_to_mcp = _dist(pts[tip], pts[mcp])
            return (
                ang_pip <= self.config.finger_curled_max_angle
                or tip_to_wrist <= pip_to_wrist * 1.14
                or tip_to_mcp <= 0.58 * palm_size
            )

        index_ext = finger_extended(5, 6, 7, 8)
        middle_ext = finger_extended(9, 10, 11, 12)
        ring_ext = finger_extended(13, 14, 15, 16)
        pinky_ext = finger_extended(17, 18, 19, 20)

        index_curled = finger_curled(5, 6, 7, 8)
        middle_curled = finger_curled(9, 10, 11, 12)
        ring_curled = finger_curled(13, 14, 15, 16)
        pinky_curled = finger_curled(17, 18, 19, 20)

        pinch_dist = _dist(pts[4], pts[8]) / palm_size

        # 1. Two Fingers Open (Index + Middle up, Ring + Pinky curled)
        if (
            index_ext
            and middle_ext
            and ring_curled
            and pinky_curled
            and not ring_ext
            and not pinky_ext
            and pinch_dist > 0.30
        ):
            tip_sep = _dist(pts[8], pts[12]) / palm_size
            conf = min(1.0, 0.75 + 0.25 * min(1.0, tip_sep / 0.4))
            return GestureType.TWO_FINGERS, conf

        # 2. Metal / Rock On (Index + Pinky extended, Middle + Ring curled, Thumb natural)
        if (
            index_ext
            and pinky_ext
            and middle_curled
            and ring_curled
            and not middle_ext
            and not ring_ext
        ):
            span = _dist(pts[8], pts[20]) / palm_size
            conf = min(1.0, 0.76 + 0.24 * min(1.0, span / 0.8))
            return GestureType.METAL, conf

        # 3. Fist (All four fingers tightly curled into palm)
        if (
            index_curled
            and middle_curled
            and ring_curled
            and pinky_curled
            and not index_ext
            and not middle_ext
            and not ring_ext
            and not pinky_ext
        ):
            tips_to_palm = [
                _dist(pts[tip_idx], palm_center) / palm_size
                for tip_idx in (8, 12, 16, 20)
            ]
            max_tip_dist = max(tips_to_palm)
            thumb_tucked = (
                _dist(pts[4], pts[9]) / palm_size < 0.92
                or _dist(pts[4], pts[6]) / palm_size < 0.78
                or _dist(pts[4], pts[13]) / palm_size < 0.92
            )
            if max_tip_dist <= self.config.fist_max_tip_to_palm_dist and thumb_tucked:
                tightness = max(0.0, 1.0 - max_tip_dist / self.config.fist_max_tip_to_palm_dist)
                return GestureType.FIST, min(1.0, 0.76 + 0.24 * tightness)

        return GestureType.NONE, 0.0

    def update(
        self,
        hands: list,
        timestamp_sec: float,
        aspect_ratio: float = 16.0 / 9.0,
        frame_shape: tuple[int, int] = (720, 1280),
    ) -> GestureResult:
        """Evaluate all detected hands and return a stabilized GestureResult."""
        if not hands:
            self._history.append(GestureType.NONE)
            self._apply_temporal_stabilization(timestamp_sec)
            return GestureResult(
                active_gesture=self._stable_gesture,
                raw_gesture=GestureType.NONE,
                confidence=0.0,
                anchor_px=None,
            )

        best_gesture = GestureType.NONE
        best_conf = 0.0
        best_anchor: tuple[int, int] | None = None

        # Check two-hand Heart gesture first when at least two hands are visible
        if len(hands) >= 2:
            for i in range(len(hands)):
                for j in range(i + 1, len(hands)):
                    matched, conf, center_norm = self.classify_two_hand_heart(
                        hands[i].landmarks,
                        hands[j].landmarks,
                        aspect_ratio=aspect_ratio,
                    )
                    if matched and conf > best_conf:
                        best_gesture = GestureType.HEART_HANDS
                        best_conf = conf
                        if center_norm is not None:
                            h, w = frame_shape
                            best_anchor = (
                                int(np.clip(round(float(center_norm[0]) * w), 0, w - 1)),
                                int(np.clip(round(float(center_norm[1]) * h), 0, h - 1)),
                            )

        if best_gesture == GestureType.NONE:
            priority = {
                GestureType.METAL: 3,
                GestureType.TWO_FINGERS: 2,
                GestureType.FIST: 1,
                GestureType.NONE: 0,
            }
            for hand in hands:
                g, conf = self.classify_landmarks(hand.landmarks, aspect_ratio=aspect_ratio)
                if priority[g] > priority[best_gesture] or (
                    g == best_gesture and conf > best_conf
                ):
                    best_gesture = g
                    best_conf = conf
                    best_anchor = hand.center_px

        if best_anchor is None:
            best_anchor = hands[0].center_px

        self._history.append(best_gesture)
        self._apply_temporal_stabilization(timestamp_sec)

        return GestureResult(
            active_gesture=self._stable_gesture,
            raw_gesture=best_gesture,
            confidence=best_conf,
            anchor_px=best_anchor,
        )

    def _apply_temporal_stabilization(self, timestamp_sec: float) -> None:
        if not self._history:
            return

        counts = Counter(self._history)
        dominant, count = counts.most_common(1)[0]

        if dominant == self._stable_gesture:
            return

        in_cooldown = (timestamp_sec - self._last_switch_time) < self.config.switch_cooldown_sec
        if in_cooldown and dominant != GestureType.NONE:
            return

        required = (
            self.config.release_frames
            if dominant == GestureType.NONE
            else self.config.activation_frames
        )
        if count >= required:
            self._stable_gesture = dominant
            self._last_switch_time = timestamp_sec

    def reset(self) -> None:
        """Reset temporal gesture buffer."""
        self._history.clear()
        self._stable_gesture = GestureType.NONE
        self._last_switch_time = -10.0
