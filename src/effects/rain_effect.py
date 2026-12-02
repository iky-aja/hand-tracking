"""Intense thunderstorm rain effect with heavy wind, dramatic sky flashes, and branching lightning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.effects.base import BaseEffect


@dataclass
class _Splash:
    x: float
    y: float
    age: float
    max_age: float
    radius: float


@dataclass
class _LightningBolt:
    segments: list[tuple[tuple[int, int], tuple[int, int], int]]
    age: float
    max_age: float
    tint_bgr: tuple[int, int, int]


class RainEffect(BaseEffect):
    """Heavy thunderstorm rain with intense multi-branch lightning and dramatic flashes."""

    def __init__(
        self,
        num_drops: int = 360,
        fade_in_speed: float = 4.4,
        fade_out_speed: float = 3.0,
    ) -> None:
        super().__init__(fade_in_speed=fade_in_speed, fade_out_speed=fade_out_speed)
        self.num_drops = num_drops
        self._rng = np.random.default_rng(42)
        self._initialized_shape: tuple[int, int] | None = None

        self._x = np.zeros(num_drops, dtype=np.float32)
        self._y = np.zeros(num_drops, dtype=np.float32)
        self._speed = np.zeros(num_drops, dtype=np.float32)
        self._length = np.zeros(num_drops, dtype=np.float32)
        self._depth = np.zeros(num_drops, dtype=np.float32)
        self._splashes: list[_Splash] = []

        self._bolts: list[_LightningBolt] = []
        self._bolt_timer: float = 0.18
        self._flash_alpha: float = 0.0
        self._was_active: bool = False

    def _init_particles(self, h: int, w: int) -> None:
        self._initialized_shape = (h, w)
        self._x = self._rng.uniform(0, w, size=self.num_drops).astype(np.float32)
        self._y = self._rng.uniform(-h, h, size=self.num_drops).astype(np.float32)
        self._depth = self._rng.uniform(0.35, 1.0, size=self.num_drops).astype(np.float32)
        self._speed = (580.0 + 880.0 * self._depth).astype(np.float32)
        self._length = (16.0 + 32.0 * self._depth).astype(np.float32)

    def _spawn_lightning(self, h: int, w: int) -> None:
        start_x = float(self._rng.uniform(w * 0.10, w * 0.90))
        end_y = float(self._rng.uniform(h * 0.62, h * 0.94))
        segments: list[tuple[tuple[int, int], tuple[int, int], int]] = []

        def build_chain(
            x0: float,
            y0: float,
            x1: float,
            y1: float,
            steps: int,
            jitter: float,
            thickness: int,
            depth_left: int,
        ) -> None:
            px, py = x0, y0
            for s in range(1, steps + 1):
                t = s / steps
                nx = x0 + (x1 - x0) * t + (float(self._rng.uniform(-jitter, jitter)) if s < steps else 0.0)
                ny = y0 + (y1 - y0) * t
                segments.append(((int(px), int(py)), (int(nx), int(ny)), thickness))
                if depth_left > 0 and 1 <= s < steps and self._rng.random() < (0.58 if depth_left == 2 else 0.42):
                    side = -1.0 if self._rng.random() < 0.5 else 1.0
                    bx = nx + side * float(self._rng.uniform(45.0, 145.0))
                    by = ny + float(self._rng.uniform(45.0, 135.0))
                    build_chain(nx, ny, bx, by, 4, jitter * 0.55, max(1, thickness - 1), depth_left - 1)
                px, py = nx, ny

        target_x = start_x + float(self._rng.uniform(-140.0, 140.0))
        build_chain(start_x, 0.0, target_x, end_y, 12, 46.0, 4, 2)

        tint = (255, 200, 125) if self._rng.random() < 0.6 else (255, 165, 195)
        self._bolts.append(
            _LightningBolt(
                segments=segments,
                age=0.0,
                max_age=float(self._rng.uniform(0.28, 0.42)),
                tint_bgr=tint,
            )
        )
        self._flash_alpha = 1.0

    def _step(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        anchor_px: tuple[int, int] | None,
        active: bool,
    ) -> None:
        h, w = frame_shape
        if self._initialized_shape != (h, w):
            self._init_particles(h, w)

        if active and not self._was_active:
            self._bolt_timer = 0.14
        self._was_active = active

        if active:
            self._bolt_timer -= dt
            if self._bolt_timer <= 0.0:
                self._spawn_lightning(h, w)
                # Frequent multi-bolt storm clusters
                if self._rng.random() < 0.40:
                    self._spawn_lightning(h, w)
                if self._rng.random() < 0.48:
                    self._bolt_timer = float(self._rng.uniform(0.12, 0.22))
                else:
                    self._bolt_timer = float(self._rng.uniform(0.45, 1.05))

        self._flash_alpha = max(0.0, self._flash_alpha - 4.0 * dt)

        next_bolts: list[_LightningBolt] = []
        for bolt in self._bolts:
            bolt.age += dt
            if bolt.age < bolt.max_age:
                next_bolts.append(bolt)
        self._bolts = next_bolts

        wind_vx = -145.0 + 60.0 * math.sin(self._elapsed * 1.4)
        self._x += wind_vx * self._depth * dt
        self._y += self._speed * dt

        ground_y = h - 12.0
        hit_bottom = self._y >= ground_y
        if np.any(hit_bottom):
            hit_indices = np.flatnonzero(hit_bottom)
            for idx in hit_indices[:14]:
                if len(self._splashes) < 55 and self._depth[idx] > 0.50:
                    self._splashes.append(
                        _Splash(
                            x=float(self._x[idx]),
                            y=float(ground_y - self._rng.uniform(0.0, 14.0)),
                            age=0.0,
                            max_age=float(self._rng.uniform(0.22, 0.42)),
                            radius=float(self._rng.uniform(9.0, 20.0)),
                        )
                    )
            self._y[hit_indices] = self._rng.uniform(-90.0, -10.0, size=len(hit_indices))
            self._x[hit_indices] = self._rng.uniform(-40.0, w + 100.0, size=len(hit_indices))

        out_left = self._x < -70.0
        if np.any(out_left):
            self._x[out_left] += w + 130.0
        out_right = self._x > w + 100.0
        if np.any(out_right):
            self._x[out_right] -= w + 130.0

        if active and anchor_px is not None and len(self._splashes) < 58:
            ax, ay = anchor_px
            near_hand = (
                (np.abs(self._x - ax) < 55.0)
                & (np.abs(self._y - ay) < 32.0)
                & (self._depth > 0.62)
            )
            if np.any(near_hand):
                idx = int(np.flatnonzero(near_hand)[0])
                self._splashes.append(
                    _Splash(
                        x=float(self._x[idx]),
                        y=float(self._y[idx]),
                        age=0.0,
                        max_age=0.28,
                        radius=13.0,
                    )
                )
                self._y[idx] = -20.0

        next_splashes: list[_Splash] = []
        for s in self._splashes:
            s.age += dt
            if s.age < s.max_age:
                next_splashes.append(s)
        self._splashes = next_splashes

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_visible:
            return frame

        h, w = frame.shape[:2]
        alpha = self.intensity

        # Deep dark thunderstorm sky tint
        cool_tint = np.empty_like(frame)
        cool_tint[:, :] = (54, 24, 10)
        blended = cv2.addWeighted(frame, 1.0 - 0.34 * alpha, cool_tint, 0.34 * alpha, 0)

        # Dramatic multi-pulse lightning sky flash
        if self._flash_alpha > 0.02:
            strobe = 0.65 + 0.35 * math.sin(self._elapsed * 85.0)
            flash_strength = min(0.58, self._flash_alpha * 0.54 * strobe * alpha)
            flash_layer = np.empty_like(frame)
            flash_layer[:, :] = (255, 242, 225)
            blended = cv2.addWeighted(blended, 1.0 - flash_strength, flash_layer, flash_strength, 0)

        rain_layer = np.zeros_like(frame)
        sw, sh = max(1, w // 2), max(1, h // 2)
        glow_small = np.zeros((sh, sw, 3), dtype=np.uint8)

        wind_dx = -145.0 + 60.0 * math.sin(self._elapsed * 1.4)
        inv_norm = 1.0 / np.hypot(wind_dx * self._depth, self._speed)
        dx = wind_dx * self._depth * inv_norm * self._length
        dy = self._speed * inv_norm * self._length

        x0 = self._x.astype(np.int32)
        y0 = self._y.astype(np.int32)
        x1 = (self._x - dx).astype(np.int32)
        y1 = (self._y - dy).astype(np.int32)

        for i in range(self.num_drops):
            d = float(self._depth[i])
            thickness = 2 if d > 0.78 else 1
            b = int((195 + 60 * d) * alpha)
            g = int((165 + 85 * d) * alpha)
            r = int((105 + 135 * d) * alpha)
            cv2.line(
                rain_layer,
                (int(x0[i]), int(y0[i])),
                (int(x1[i]), int(y1[i])),
                (b, g, r),
                thickness,
                cv2.LINE_AA,
            )

        for s in self._splashes:
            t = s.age / s.max_age
            fade = (1.0 - t) * alpha
            rx = max(2, int(s.radius * (0.35 + 0.9 * t)))
            ry = max(1, int(rx * 0.35))
            color = (int(245 * fade), int(215 * fade), int(150 * fade))
            cx, cy = int(s.x), int(s.y)
            cv2.ellipse(rain_layer, (cx, cy), (rx, ry), 0, 0, 360, color, 1, cv2.LINE_AA)
            if t < 0.55:
                up = int(10 * math.sin(t / 0.55 * math.pi))
                cv2.circle(rain_layer, (cx - rx // 2, cy - up), 1, color, -1, cv2.LINE_AA)
                cv2.circle(rain_layer, (cx + rx // 2, cy - up), 1, color, -1, cv2.LINE_AA)

        # Render multi-branch fractal lightning bolts with intense electric glow
        for bolt in self._bolts:
            t = bolt.age / bolt.max_age
            flicker = 0.55 + 0.45 * abs(math.sin(bolt.age * 90.0))
            fade = max(0.0, 1.0 - t) * flicker * alpha
            halo_col = (
                int(bolt.tint_bgr[0] * fade),
                int(bolt.tint_bgr[1] * fade),
                int(bolt.tint_bgr[2] * fade),
            )
            core_col = (int(255 * fade), int(254 * fade), int(250 * fade))
            for p1, p2, thick in bolt.segments:
                cv2.line(
                    glow_small,
                    (p1[0] // 2, p1[1] // 2),
                    (p2[0] // 2, p2[1] // 2),
                    halo_col,
                    max(2, thick + 3),
                    cv2.LINE_AA,
                )
                cv2.line(rain_layer, p1, p2, halo_col, thick + 1, cv2.LINE_AA)
                cv2.line(rain_layer, p1, p2, core_col, max(1, thick - 1), cv2.LINE_AA)

        rain_small = cv2.resize(rain_layer, (sw, sh), interpolation=cv2.INTER_LINEAR)
        combined_glow = cv2.add(rain_small, glow_small)
        glow_blurred = cv2.GaussianBlur(combined_glow, (0, 0), sigmaX=4.8)
        glow = cv2.resize(glow_blurred, (w, h), interpolation=cv2.INTER_LINEAR)

        result = cv2.add(blended, rain_layer)
        result = cv2.addWeighted(result, 1.0, glow, 0.80 * alpha, 0)
        return result
