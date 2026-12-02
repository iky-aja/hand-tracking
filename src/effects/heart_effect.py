"""Full-screen vibrant red heart burst effect for the Two-Hand Heart gesture."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.effects.base import BaseEffect


def _build_unit_heart_polygon(num_points: int = 32) -> np.ndarray:
    """Precompute a smooth unit heart contour centered around (0, 0)."""
    t = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
    x = 16.0 * (np.sin(t) ** 3)
    y = -(13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t) - np.cos(4.0 * t))
    pts = np.stack([x, y], axis=1).astype(np.float32)
    pts /= 17.0
    return pts


_UNIT_HEART = _build_unit_heart_polygon()

# Rich vibrant RED palette in BGR
_RED_HEART_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (30, 25, 255),   # Bright vivid scarlet red
    (45, 20, 235),   # Deep crimson red
    (60, 45, 255),   # Neon red
    (20, 15, 210),   # Rich ruby red
    (75, 65, 255),   # Hot bright red
)


@dataclass
class _HeartParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    age: float
    lifetime: float
    phase: float
    sway_amp: float
    color_bgr: tuple[int, int, int]
    is_sparkle: bool = False


class HeartEffect(BaseEffect):
    """Floods the entire screen up to all edges with glowing red hearts and sparkles."""

    def __init__(
        self,
        max_particles: int = 210,
        fade_in_speed: float = 4.6,
        fade_out_speed: float = 3.0,
    ) -> None:
        super().__init__(fade_in_speed=fade_in_speed, fade_out_speed=fade_out_speed)
        self.max_particles = max_particles
        self._rng = np.random.default_rng(77)
        self._particles: list[_HeartParticle] = []
        self._spawn_accum: float = 0.0
        self._last_anchor: tuple[int, int] | None = None

    def _spawn_batch(self, h: int, w: int, anchor_px: tuple[int, int], count: int) -> None:
        ax, ay = anchor_px
        for _ in range(count):
            if len(self._particles) >= self.max_particles:
                break

            is_sparkle = bool(self._rng.random() < 0.28)
            color = _RED_HEART_COLORS_BGR[int(self._rng.integers(0, len(_RED_HEART_COLORS_BGR)))]
            mode = float(self._rng.random())

            if mode < 0.34:
                angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
                spread = float(self._rng.uniform(8.0, 55.0))
                speed = float(self._rng.uniform(110.0, 320.0))
                x = ax + math.cos(angle) * spread
                y = ay + math.sin(angle) * spread
                vx = math.cos(angle) * speed
                vy = math.sin(angle) * speed - 45.0
            elif mode < 0.72:
                x = float(self._rng.uniform(10.0, w - 10.0))
                y = float(self._rng.uniform(h * 0.45, h + 18.0))
                vx = float(self._rng.uniform(-95.0, 95.0))
                vy = float(self._rng.uniform(-220.0, -90.0))
            else:
                edge = int(self._rng.integers(0, 4))
                if edge == 0:
                    x = float(self._rng.uniform(6.0, w * 0.16))
                    y = float(self._rng.uniform(h * 0.15, h * 0.92))
                    vx = float(self._rng.uniform(-35.0, 75.0))
                    vy = float(self._rng.uniform(-165.0, -55.0))
                elif edge == 1:
                    x = float(self._rng.uniform(w * 0.84, w - 6.0))
                    y = float(self._rng.uniform(h * 0.15, h * 0.92))
                    vx = float(self._rng.uniform(-75.0, 35.0))
                    vy = float(self._rng.uniform(-165.0, -55.0))
                elif edge == 2:
                    x = float(self._rng.uniform(12.0, w - 12.0))
                    y = float(self._rng.uniform(16.0, h * 0.35))
                    vx = float(self._rng.uniform(-110.0, 110.0))
                    vy = float(self._rng.uniform(-95.0, 45.0))
                else:
                    x = float(self._rng.uniform(12.0, w - 12.0))
                    y = float(self._rng.uniform(h * 0.78, h - 8.0))
                    vx = float(self._rng.uniform(-120.0, 120.0))
                    vy = float(self._rng.uniform(-240.0, -110.0))

            size = (
                float(self._rng.uniform(3.5, 7.0))
                if is_sparkle
                else float(self._rng.uniform(12.0, 40.0))
            )

            self._particles.append(
                _HeartParticle(
                    x=x,
                    y=y,
                    vx=vx,
                    vy=vy,
                    size=size,
                    age=0.0,
                    lifetime=float(self._rng.uniform(1.3, 2.5)),
                    phase=float(self._rng.uniform(0.0, 2.0 * math.pi)),
                    sway_amp=float(self._rng.uniform(18.0, 48.0)),
                    color_bgr=color,
                    is_sparkle=is_sparkle,
                )
            )

    def _step(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        anchor_px: tuple[int, int] | None,
        active: bool,
    ) -> None:
        h, w = frame_shape
        if anchor_px is not None:
            self._last_anchor = anchor_px
        elif self._last_anchor is None:
            self._last_anchor = (w // 2, h // 2)

        if active and self._last_anchor is not None:
            self._spawn_accum += dt * 76.0
            spawn_count = int(self._spawn_accum)
            if spawn_count > 0:
                self._spawn_accum -= spawn_count
                self._spawn_batch(h, w, self._last_anchor, min(spawn_count, 16))

        alive: list[_HeartParticle] = []
        for p in self._particles:
            p.age += dt
            if p.age >= p.lifetime:
                continue
            p.vx *= max(0.0, 1.0 - 0.85 * dt)
            sway = math.sin(p.age * 3.1 + p.phase) * p.sway_amp
            p.x += (p.vx + sway) * dt
            p.y += p.vy * dt
            if -60.0 <= p.x <= w + 60.0 and -60.0 <= p.y <= h + 60.0:
                alive.append(p)
        self._particles = alive

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_visible:
            return frame

        h, w = frame.shape[:2]
        alpha = self.intensity

        red_tint = np.empty_like(frame)
        red_tint[:, :] = (32, 24, 155)
        blended = cv2.addWeighted(frame, 1.0 - 0.16 * alpha, red_tint, 0.16 * alpha, 0)

        heart_layer = np.zeros_like(frame)

        if self._last_anchor is not None:
            ax, ay = self._last_anchor
            pulse = 1.0 + 0.15 * math.sin(self._elapsed * 5.2)
            cv2.circle(
                heart_layer,
                (int(ax), int(ay)),
                int(88 * pulse),
                (int(25 * alpha), int(25 * alpha), int(160 * alpha)),
                -1,
                cv2.LINE_AA,
            )

        for p in self._particles:
            progress = p.age / p.lifetime
            pop = min(1.0, progress / 0.14)
            fade = max(0.0, 1.0 - max(0.0, progress - 0.60) / 0.40)
            opacity = pop * fade * alpha
            if opacity <= 0.02:
                continue

            color = (
                int(p.color_bgr[0] * opacity),
                int(p.color_bgr[1] * opacity),
                int(p.color_bgr[2] * opacity),
            )
            cx, cy = int(p.x), int(p.y)

            if p.is_sparkle:
                r = max(2, int(p.size * pop))
                cv2.line(heart_layer, (cx - r, cy), (cx + r, cy), color, 1, cv2.LINE_AA)
                cv2.line(heart_layer, (cx, cy - r), (cx, cy + r), color, 1, cv2.LINE_AA)
                cv2.circle(
                    heart_layer,
                    (cx, cy),
                    max(1, r // 3),
                    (int(180 * opacity), int(180 * opacity), int(255 * opacity)),
                    -1,
                )
            else:
                pulse_scale = 1.0 + 0.10 * math.sin(p.age * 7.0 + p.phase)
                scale = p.size * (0.45 + 0.55 * pop) * pulse_scale
                poly = np.round(_UNIT_HEART * scale + np.array([cx, cy], dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(heart_layer, [poly], color, cv2.LINE_AA)

                highlight = (
                    int(min(255, color[0] + 45 * opacity)),
                    int(min(255, color[1] + 55 * opacity)),
                    int(min(255, color[2] + 55 * opacity)),
                )
                cv2.polylines(heart_layer, [poly], True, highlight, 1, cv2.LINE_AA)

        sw, sh = max(1, w // 2), max(1, h // 2)
        small = cv2.resize(heart_layer, (sw, sh), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(
            small,
            (2, 2),
            (sw - 3, sh - 3),
            (int(25 * alpha), int(25 * alpha), int(175 * alpha)),
            4,
        )
        glow_small = cv2.GaussianBlur(small, (0, 0), sigmaX=7.0)
        glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

        result = cv2.addWeighted(blended, 1.0, glow, 0.78, 0)
        result = cv2.add(result, heart_layer)
        return result
