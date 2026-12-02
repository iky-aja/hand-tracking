"""Full Club Disco Party effect: mirror disco ball, lasers, confetti, sparkles, and neon wash."""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.effects.base import BaseEffect


def _hsv_to_bgr(hue: float, sat: float = 0.96, val: float = 1.0) -> tuple[int, int, int]:
    """Convert normalized hue [0..1] to OpenCV BGR tuple [0..255]."""
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, sat, val)
    return (int(b * 255), int(g * 255), int(r * 255))


@dataclass
class _DiscoOrb:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    hue_offset: float
    phase: float


@dataclass
class _Confetti:
    x: float
    y: float
    vx: float
    vy: float
    width: float
    height: float
    spin_phase: float
    spin_speed: float
    tilt: float
    hue_offset: float


@dataclass
class _Sparkle:
    x: float
    y: float
    age: float
    lifetime: float
    max_radius: float
    hue_offset: float


class DiscoEffect(BaseEffect):
    """Vibrant club disco party with mirror ball, sweeping lasers, confetti, and sparkles."""

    def __init__(
        self,
        num_orbs: int = 48,
        num_confetti: int = 90,
        fade_in_speed: float = 6.2,
        fade_out_speed: float = 3.2,
    ) -> None:
        super().__init__(fade_in_speed=fade_in_speed, fade_out_speed=fade_out_speed)
        self.num_orbs = num_orbs
        self.num_confetti = num_confetti
        self._rng = np.random.default_rng(99)
        self._orbs: list[_DiscoOrb] = []
        self._confetti: list[_Confetti] = []
        self._sparkles: list[_Sparkle] = []
        self._initialized_shape: tuple[int, int] | None = None
        self._anchor_px: tuple[int, int] | None = None
        self._sparkle_accum: float = 0.0

    def _init_particles(self, h: int, w: int) -> None:
        self._initialized_shape = (h, w)
        self._orbs = [
            _DiscoOrb(
                x=float(self._rng.uniform(0, w)),
                y=float(self._rng.uniform(0, h)),
                vx=float(self._rng.uniform(-125.0, 125.0)),
                vy=float(self._rng.uniform(-125.0, 125.0)),
                radius=float(self._rng.uniform(5.0, 22.0)),
                hue_offset=float(self._rng.uniform(0.0, 1.0)),
                phase=float(self._rng.uniform(0.0, 2.0 * math.pi)),
            )
            for _ in range(self.num_orbs)
        ]
        self._confetti = [
            _Confetti(
                x=float(self._rng.uniform(0, w)),
                y=float(self._rng.uniform(-h * 0.2, h)),
                vx=float(self._rng.uniform(-55.0, 55.0)),
                vy=float(self._rng.uniform(95.0, 225.0)),
                width=float(self._rng.uniform(7.0, 14.0)),
                height=float(self._rng.uniform(4.0, 9.0)),
                spin_phase=float(self._rng.uniform(0.0, 2.0 * math.pi)),
                spin_speed=float(self._rng.uniform(5.0, 11.0)),
                tilt=float(self._rng.uniform(-0.7, 0.7)),
                hue_offset=float(self._rng.uniform(0.0, 1.0)),
            )
            for _ in range(self.num_confetti)
        ]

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

        if anchor_px is not None:
            self._anchor_px = anchor_px

        for orb in self._orbs:
            orb.x += orb.vx * dt
            orb.y += orb.vy * dt
            if orb.x < 0:
                orb.x = 0.0
                orb.vx = abs(orb.vx)
            elif orb.x > w:
                orb.x = float(w)
                orb.vx = -abs(orb.vx)
            if orb.y < 0:
                orb.y = 0.0
                orb.vy = abs(orb.vy)
            elif orb.y > h:
                orb.y = float(h)
                orb.vy = -abs(orb.vy)

        # Fluttering tumbling confetti
        for cf in self._confetti:
            cf.spin_phase += cf.spin_speed * dt
            sway = 55.0 * math.sin(cf.spin_phase * 0.65)
            cf.x += (cf.vx + sway) * dt
            cf.y += cf.vy * dt
            if cf.y > h + 16:
                cf.y = float(self._rng.uniform(-35.0, -8.0))
                cf.x = float(self._rng.uniform(0.0, w))
            if cf.x < -20:
                cf.x += w + 40
            elif cf.x > w + 20:
                cf.x -= w + 40

        # Twinkling club starburst sparkles
        if active:
            self._sparkle_accum += dt * 36.0
            spawn = int(self._sparkle_accum)
            if spawn > 0:
                self._sparkle_accum -= spawn
                for _ in range(min(spawn, 8)):
                    if len(self._sparkles) < 42:
                        self._sparkles.append(
                            _Sparkle(
                                x=float(self._rng.uniform(16.0, w - 16.0)),
                                y=float(self._rng.uniform(16.0, h - 16.0)),
                                age=0.0,
                                lifetime=float(self._rng.uniform(0.32, 0.68)),
                                max_radius=float(self._rng.uniform(8.0, 18.0)),
                                hue_offset=float(self._rng.uniform(0.0, 1.0)),
                            )
                        )

        alive_sparkles: list[_Sparkle] = []
        for sp in self._sparkles:
            sp.age += dt
            if sp.age < sp.lifetime:
                alive_sparkles.append(sp)
        self._sparkles = alive_sparkles

    def _draw_disco_ball(
        self,
        sharp_layer: np.ndarray,
        light_small: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
        t: float,
        base_hue: float,
        beat: float,
        alpha: float,
    ) -> None:
        """Render a grand spinning 3D mirror disco ball with facet reflections & lens flares."""
        rod_col = (int(210 * alpha), int(215 * alpha), int(235 * alpha))
        cv2.line(sharp_layer, (cx, 0), (cx, max(0, cy - radius)), rod_col, 2, cv2.LINE_AA)

        halo_col = _hsv_to_bgr(base_hue + 0.15)
        cv2.circle(
            light_small,
            (cx // 2, cy // 2),
            max(10, int(radius * 0.85 * (1.0 + 0.20 * beat))),
            (int(halo_col[0] * 0.68 * alpha), int(halo_col[1] * 0.68 * alpha), int(halo_col[2] * 0.68 * alpha)),
            -1,
            cv2.LINE_AA,
        )

        cv2.circle(
            sharp_layer,
            (cx, cy),
            radius,
            (int(48 * alpha), int(50 * alpha), int(68 * alpha)),
            -1,
            cv2.LINE_AA,
        )

        spin = t * 1.85
        lat_bands = 8
        for b_idx in range(1, lat_bands):
            phi = math.pi * (b_idx / lat_bands - 0.5)
            ring_r = math.cos(phi) * radius
            y_off = math.sin(phi) * radius
            lon_count = max(7, int(16 * math.cos(phi)))

            for l_idx in range(lon_count):
                theta = (2.0 * math.pi * l_idx / lon_count) + spin
                if math.cos(theta) < -0.12:
                    continue
                fx = cx + math.sin(theta) * ring_r
                fy = cy + y_off

                shimmer = max(0.22, math.cos(theta)) * (0.55 + 0.45 * math.sin(t * 8.5 + b_idx * 1.3 + l_idx))
                tile_col = _hsv_to_bgr(base_hue + (b_idx * 0.10 + l_idx * 0.08))
                brightness = min(1.0, shimmer * (0.80 + 0.35 * beat)) * alpha
                bgr = (
                    int(min(255, (tile_col[0] * 0.62 + 105) * brightness)),
                    int(min(255, (tile_col[1] * 0.62 + 105) * brightness)),
                    int(min(255, (tile_col[2] * 0.62 + 105) * brightness)),
                )
                tile_w = max(2, int(radius * 0.14 * max(0.35, math.cos(theta))))
                tile_h = max(2, int(radius * 0.12))
                cv2.rectangle(
                    sharp_layer,
                    (int(fx - tile_w), int(fy - tile_h)),
                    (int(fx + tile_w), int(fy + tile_h)),
                    bgr,
                    -1,
                )
                # Specular lens flare on brightest facets
                if shimmer > 0.84:
                    fl_r = max(4, int(radius * 0.22))
                    fl_col = (int(255 * alpha), int(252 * alpha), int(245 * alpha))
                    cv2.line(sharp_layer, (int(fx) - fl_r, int(fy)), (int(fx) + fl_r, int(fy)), fl_col, 1, cv2.LINE_AA)
                    cv2.line(sharp_layer, (int(fx), int(fy) - fl_r), (int(fx), int(fy) + fl_r), fl_col, 1, cv2.LINE_AA)

        cv2.circle(
            sharp_layer,
            (cx, cy),
            radius,
            (int(240 * alpha), int(245 * alpha), int(255 * alpha)),
            1,
            cv2.LINE_AA,
        )

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_visible:
            return frame

        h, w = frame.shape[:2]
        alpha = self.intensity
        t = self._elapsed

        beat = abs(math.sin(t * math.pi * 2.2)) ** 2.0
        base_hue = (t * 0.38) % 1.0
        c1 = _hsv_to_bgr(base_hue)
        c2 = _hsv_to_bgr(base_hue + 0.25)
        c3 = _hsv_to_bgr(base_hue + 0.50)
        c4 = _hsv_to_bgr(base_hue + 0.75)

        # Richer club party tint & beat pulse wash
        wash = np.empty_like(frame)
        wash[:, :] = (
            int(c1[0] * 0.28 + c3[0] * 0.20),
            int(c1[1] * 0.28 + c3[1] * 0.20),
            int(c1[2] * 0.28 + c3[2] * 0.20),
        )
        tint_strength = (0.24 + 0.14 * beat) * alpha
        blended = cv2.addWeighted(frame, 1.0 - tint_strength, wash, tint_strength, 0)

        sw, sh = max(1, w // 2), max(1, h // 2)
        light_small = np.zeros((sh, sw, 3), dtype=np.uint8)
        sharp_layer = np.zeros_like(frame)

        # 1. Wide volumetric club spotlight cones
        beam_origins = (
            (int(sw * 0.12), 0, c1, 0.95),
            (int(sw * 0.50), 0, c4, -0.75),
            (int(sw * 0.88), 0, c2, -1.10),
        )
        beam_len = int(math.hypot(sw, sh) * 1.15)
        for ox, oy, col, speed in beam_origins:
            angle = math.pi * 0.5 + 0.60 * math.sin(t * 2.0 * speed + ox * 0.01)
            spread = 0.15 + 0.06 * beat
            p1 = (
                int(ox + math.cos(angle - spread) * beam_len),
                int(oy + math.sin(angle - spread) * beam_len),
            )
            p2 = (
                int(ox + math.cos(angle + spread) * beam_len),
                int(oy + math.sin(angle + spread) * beam_len),
            )
            beam_col = (
                int(col[0] * (0.28 + 0.22 * beat) * alpha),
                int(col[1] * (0.28 + 0.22 * beat) * alpha),
                int(col[2] * (0.28 + 0.22 * beat) * alpha),
            )
            poly = np.array([[ox, oy], [p1[0], p1[1]], [p2[0], p2[1]]], dtype=np.int32)
            cv2.fillPoly(light_small, [poly], beam_col, cv2.LINE_AA)

        # 2. High-energy club laser fans (4 emitters)
        laser_len = int(math.hypot(w, h) * 1.15)
        ball_cx = w // 2
        ball_cy = max(50, int(h * 0.14))
        laser_emitters = (
            (int(w * 0.06), 6, 6, 1.3),
            (int(w * 0.94), 6, 6, -1.4),
            (ball_cx, ball_cy, 8, 1.85),
            (int(w * 0.28), 4, 4, -1.1),
        )
        for ex, ey, count, speed in laser_emitters:
            base_sweep = math.pi * 0.5 + 0.58 * math.sin(t * 2.35 * speed)
            for k in range(count):
                fan_offset = (k - (count - 1) * 0.5) * (0.16 + 0.06 * math.sin(t * 3.8))
                ang = base_sweep + fan_offset
                lx = int(ex + math.cos(ang) * laser_len)
                ly = int(ey + math.sin(ang) * laser_len)
                ray_col = _hsv_to_bgr(base_hue + k * 0.13 + abs(speed) * 0.12)
                glow_col = (
                    int(ray_col[0] * (0.76 + 0.24 * beat) * alpha),
                    int(ray_col[1] * (0.76 + 0.24 * beat) * alpha),
                    int(ray_col[2] * (0.76 + 0.24 * beat) * alpha),
                )
                core_col = (
                    int(min(255, glow_col[0] + 155 * alpha)),
                    int(min(255, glow_col[1] + 155 * alpha)),
                    int(min(255, glow_col[2] + 155 * alpha)),
                )
                cv2.line(
                    light_small,
                    (ex // 2, ey // 2),
                    (lx // 2, ly // 2),
                    glow_col,
                    2,
                    cv2.LINE_AA,
                )
                cv2.line(sharp_layer, (ex, ey), (lx, ly), glow_col, 2, cv2.LINE_AA)
                cv2.line(sharp_layer, (ex, ey), (lx, ly), core_col, 1, cv2.LINE_AA)

        # 3. Rotating 3D Mirror Disco Ball
        ball_r = max(30, min(50, int(min(w, h) * 0.070)))
        self._draw_disco_ball(
            sharp_layer, light_small, ball_cx, ball_cy, ball_r, t, base_hue, beat, alpha
        )

        # 4. Colorful tumbling party confetti
        for cf in self._confetti:
            cf_col = _hsv_to_bgr(base_hue + cf.hue_offset, sat=0.98, val=1.0)
            col_scaled = (
                int(cf_col[0] * alpha),
                int(cf_col[1] * alpha),
                int(cf_col[2] * alpha),
            )
            spin_scale = abs(math.cos(cf.spin_phase))
            cw = max(2.0, cf.width * (0.25 + 0.75 * spin_scale))
            ch = cf.height
            cos_t = math.cos(cf.tilt)
            sin_t = math.sin(cf.tilt)
            hw, hh = cw * 0.5, ch * 0.5
            pts = np.array(
                [
                    [cf.x + (-hw * cos_t + hh * sin_t), cf.y + (-hw * sin_t - hh * cos_t)],
                    [cf.x + (hw * cos_t + hh * sin_t), cf.y + (hw * sin_t - hh * cos_t)],
                    [cf.x + (hw * cos_t - hh * sin_t), cf.y + (hw * sin_t + hh * cos_t)],
                    [cf.x + (-hw * cos_t - hh * sin_t), cf.y + (-hw * sin_t + hh * cos_t)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(sharp_layer, [pts], col_scaled, cv2.LINE_AA)

        # 5. Dancing neon bokeh orbs
        for orb in self._orbs:
            orb_col = _hsv_to_bgr(base_hue + orb.hue_offset)
            twinkle = 0.55 + 0.45 * math.sin(t * 6.0 + orb.phase)
            intensity = twinkle * (0.70 + 0.30 * beat) * alpha
            col_scaled = (
                int(orb_col[0] * intensity),
                int(orb_col[1] * intensity),
                int(orb_col[2] * intensity),
            )
            cv2.circle(
                light_small,
                (int(orb.x * 0.5), int(orb.y * 0.5)),
                max(2, int(orb.radius * 0.5 * (0.9 + 0.3 * beat))),
                col_scaled,
                -1,
                cv2.LINE_AA,
            )

        # 6. Twinkling 4-point starburst sparkles
        for sp in self._sparkles:
            prog = sp.age / sp.lifetime
            pulse = math.sin(prog * math.pi) * alpha
            if pulse <= 0.03:
                continue
            r = max(2, int(sp.max_radius * pulse))
            sp_col = _hsv_to_bgr(base_hue + sp.hue_offset, sat=0.55, val=1.0)
            col = (int(sp_col[0] * pulse), int(sp_col[1] * pulse), int(sp_col[2] * pulse))
            cx, cy = int(sp.x), int(sp.y)
            cv2.line(sharp_layer, (cx - r, cy), (cx + r, cy), col, 1, cv2.LINE_AA)
            cv2.line(sharp_layer, (cx, cy - r), (cx, cy + r), col, 1, cv2.LINE_AA)
            d = max(1, int(r * 0.55))
            cv2.line(sharp_layer, (cx - d, cy - d), (cx + d, cy + d), col, 1, cv2.LINE_AA)
            cv2.line(sharp_layer, (cx - d, cy + d), (cx + d, cy - d), col, 1, cv2.LINE_AA)
            cv2.circle(sharp_layer, (cx, cy), 2, (int(255 * pulse), int(255 * pulse), int(255 * pulse)), -1)

        # 7. Energy beat ring around user's fist
        if self._anchor_px is not None:
            ax, ay = self._anchor_px
            ring_r = int(40 + 60 * ((t * 2.1) % 1.0))
            ring_fade = (1.0 - ((t * 2.1) % 1.0)) * alpha
            ring_col = (
                int(c4[0] * ring_fade),
                int(c4[1] * ring_fade),
                int(c4[2] * ring_fade),
            )
            cv2.circle(sharp_layer, (int(ax), int(ay)), ring_r, ring_col, 2, cv2.LINE_AA)
            cv2.circle(
                light_small,
                (int(ax * 0.5), int(ay * 0.5)),
                max(10, int(ring_r * 0.5)),
                ring_col,
                2,
                cv2.LINE_AA,
            )

        border_col = (
            int(c3[0] * (0.52 + 0.48 * beat) * alpha),
            int(c3[1] * (0.52 + 0.48 * beat) * alpha),
            int(c3[2] * (0.52 + 0.48 * beat) * alpha),
        )
        cv2.rectangle(light_small, (2, 2), (sw - 3, sh - 3), border_col, 5)

        glow_small = cv2.GaussianBlur(light_small, (0, 0), sigmaX=7.5)
        glow_full = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

        result = cv2.add(blended, glow_full)
        result = cv2.add(result, sharp_layer)
        return result
