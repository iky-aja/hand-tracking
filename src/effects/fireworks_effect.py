"""Professional New Year's Eve Fireworks show with 3D physics, curved trails, and sub-bursts."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.effects.base import BaseEffect

_FIREWORK_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (60, 50, 255),    # Vivid Red
    (255, 145, 35),   # Electric Blue
    (245, 70, 220),   # Neon Purple
    (60, 245, 255),   # Bright Yellow
    (85, 255, 110),   # Neon Green
    (55, 200, 255),   # Radiant Gold
    (255, 235, 65),   # Electric Cyan
    (175, 75, 255),   # Hot Magenta
)


@dataclass
class _FireworkRocket:
    x: float
    y: float
    vx: float
    vy: float
    target_y: float
    color_bgr: tuple[int, int, int]
    style: int
    wobble_phase: float
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=8))


@dataclass
class _FireworkParticle:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    lifetime: float
    size: float
    color_bgr: tuple[int, int, int]
    is_ember: bool
    twinkle_phase: float
    drag: float
    gravity: float
    can_split: bool = False
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=7))


@dataclass
class _SkyGlow:
    x: float
    y: float
    age: float
    max_age: float
    max_radius: float
    color_bgr: tuple[int, int, int]


class FireworksEffect(BaseEffect):
    """Realistic New Year fireworks with 3D shell projection, curved ribbon trails, and crackle."""

    def __init__(
        self,
        max_particles: int = 560,
        fade_in_speed: float = 4.8,
        fade_out_speed: float = 3.2,
    ) -> None:
        super().__init__(fade_in_speed=fade_in_speed, fade_out_speed=fade_out_speed)
        self.max_particles = max_particles
        self._rng = np.random.default_rng(2026)
        self._rockets: list[_FireworkRocket] = []
        self._particles: list[_FireworkParticle] = []
        self._sky_glows: list[_SkyGlow] = []
        self._burst_timer: float = 0.0
        self._rocket_timer: float = 0.0
        self._was_active: bool = False

    @property
    def is_visible(self) -> bool:
        """Stay visible until overlay, rockets, sky glows, and all sparks finish naturally."""
        return (
            self.intensity > 0.01
            or bool(self._particles)
            or bool(self._sky_glows)
            or bool(self._rockets)
        )

    def _add_particle(self, p: _FireworkParticle) -> None:
        if len(self._particles) < self.max_particles:
            p.trail.append((p.x, p.y))
            self._particles.append(p)

    def _spawn_burst(self, cx: float, cy: float, style: int | None = None) -> None:
        available = self.max_particles - len(self._particles)
        if available < 18:
            return

        if style is None:
            style = int(self._rng.integers(0, 4))

        c1_idx = int(self._rng.integers(0, len(_FIREWORK_COLORS_BGR)))
        c2_idx = (c1_idx + int(self._rng.integers(1, len(_FIREWORK_COLORS_BGR)))) % len(
            _FIREWORK_COLORS_BGR
        )
        c3_idx = (c2_idx + int(self._rng.integers(1, len(_FIREWORK_COLORS_BGR)))) % len(
            _FIREWORK_COLORS_BGR
        )
        c1, c2, c3 = (
            _FIREWORK_COLORS_BGR[c1_idx],
            _FIREWORK_COLORS_BGR[c2_idx],
            _FIREWORK_COLORS_BGR[c3_idx],
        )

        # Luminous atmospheric burst halo
        self._sky_glows.append(
            _SkyGlow(
                x=cx,
                y=cy,
                age=0.0,
                max_age=0.55,
                max_radius=float(self._rng.uniform(85.0, 145.0)),
                color_bgr=c1,
            )
        )

        if style == 0:
            # 1. 3D Chrysanthemum Sphere (Fibonacci-like 3D directions projected to 2D)
            n = min(46, max(16, int(available * 0.62)))
            for i in range(n):
                u = float(self._rng.uniform(-1.0, 1.0))
                theta = float(self._rng.uniform(0.0, 2.0 * math.pi))
                r_xy = math.sqrt(max(0.0, 1.0 - u * u))
                dx = r_xy * math.cos(theta)
                dy = u
                dz = r_xy * math.sin(theta)

                # Project 3D shell velocity onto 2D screen with depth foreshortening
                spd = float(self._rng.uniform(240.0, 430.0))
                vx = dx * spd
                vy = (dy * 0.92 + dz * 0.22) * spd - 30.0
                col = (c1, c2, c3)[i % 3]
                self._add_particle(
                    _FireworkParticle(
                        x=cx, y=cy, vx=vx, vy=vy,
                        age=0.0,
                        lifetime=float(self._rng.uniform(0.95, 1.55)),
                        size=float(self._rng.uniform(2.2, 3.8)),
                        color_bgr=col,
                        is_ember=False,
                        twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                        drag=2.25,
                        gravity=195.0,
                        can_split=(i % 7 == 0),
                    )
                )

        elif style == 1:
            # 2. Tilted 3D Saturn Ring + Glowing Core
            tilt = float(self._rng.uniform(-0.55, 0.55))
            ring_n = min(32, max(14, int(available * 0.45)))
            core_n = min(18, max(8, int(available * 0.25)))
            for i, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, ring_n, endpoint=False)):
                spd = float(self._rng.uniform(310.0, 360.0))
                rx = math.cos(float(ang)) * spd
                ry = math.sin(float(ang)) * spd * 0.48
                vx = rx * math.cos(tilt) - ry * math.sin(tilt)
                vy = rx * math.sin(tilt) + ry * math.cos(tilt) - 20.0
                self._add_particle(
                    _FireworkParticle(
                        x=cx, y=cy, vx=vx, vy=vy,
                        age=0.0,
                        lifetime=float(self._rng.uniform(0.95, 1.35)),
                        size=3.2,
                        color_bgr=c1 if i % 2 == 0 else c3,
                        is_ember=False,
                        twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                        drag=2.3,
                        gravity=175.0,
                    )
                )
            for _ in range(core_n):
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                spd = float(self._rng.uniform(95.0, 195.0))
                self._add_particle(
                    _FireworkParticle(
                        x=cx, y=cy,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd - 20.0,
                        age=0.0,
                        lifetime=float(self._rng.uniform(0.85, 1.25)),
                        size=2.6,
                        color_bgr=c2,
                        is_ember=False,
                        twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                        drag=2.4,
                        gravity=180.0,
                    )
                )

        elif style == 2:
            # 3. Golden Brocade Willow (long drooping golden arcs)
            gold_palette = ((55, 200, 255), (85, 235, 255), (175, 240, 255))
            n = min(40, max(14, int(available * 0.60)))
            for i in range(n):
                u = float(self._rng.uniform(-0.9, 0.9))
                theta = float(self._rng.uniform(0.0, 2.0 * math.pi))
                r_xy = math.sqrt(max(0.0, 1.0 - u * u))
                spd = float(self._rng.uniform(180.0, 355.0))
                vx = r_xy * math.cos(theta) * spd
                vy = (u * 0.85 + r_xy * math.sin(theta) * 0.25) * spd - 50.0
                self._add_particle(
                    _FireworkParticle(
                        x=cx, y=cy, vx=vx, vy=vy,
                        age=0.0,
                        lifetime=float(self._rng.uniform(1.30, 1.95)),
                        size=3.0,
                        color_bgr=gold_palette[i % len(gold_palette)],
                        is_ember=False,
                        twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                        drag=1.45,
                        gravity=255.0,
                    )
                )

        else:
            # 4. Crossette / Crackle Bouquet (multi-color stars that split mid-air)
            n = min(28, max(12, int(available * 0.48)))
            for i in range(n):
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                spd = float(self._rng.uniform(180.0, 370.0))
                col = _FIREWORK_COLORS_BGR[i % len(_FIREWORK_COLORS_BGR)]
                self._add_particle(
                    _FireworkParticle(
                        x=cx, y=cy,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd - 30.0,
                        age=0.0,
                        lifetime=float(self._rng.uniform(0.65, 1.05)),
                        size=3.2,
                        color_bgr=col,
                        is_ember=False,
                        twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                        drag=1.9,
                        gravity=195.0,
                        can_split=True,
                    )
                )

        # Fine glittering fallout embers
        ember_count = min(16, max(0, self.max_particles - len(self._particles)))
        for _ in range(ember_count):
            ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
            spd = float(self._rng.uniform(50.0, 165.0))
            col = _FIREWORK_COLORS_BGR[int(self._rng.integers(0, len(_FIREWORK_COLORS_BGR)))]
            self._add_particle(
                _FireworkParticle(
                    x=cx, y=cy,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    age=0.0,
                    lifetime=float(self._rng.uniform(1.10, 1.80)),
                    size=float(self._rng.uniform(1.5, 2.5)),
                    color_bgr=col,
                    is_ember=True,
                    twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                    drag=1.7,
                    gravity=250.0,
                )
            )

    def _spawn_rocket(self, h: int, w: int) -> None:
        if len(self._rockets) >= 5:
            return
        sx = float(self._rng.uniform(w * 0.14, w * 0.86))
        sy = float(h + 10.0)
        target_y = float(self._rng.uniform(h * 0.15, h * 0.44))
        col = _FIREWORK_COLORS_BGR[int(self._rng.integers(0, len(_FIREWORK_COLORS_BGR)))]
        rk = _FireworkRocket(
            x=sx,
            y=sy,
            vx=float(self._rng.uniform(-75.0, 75.0)),
            vy=float(self._rng.uniform(-740.0, -560.0)),
            target_y=target_y,
            color_bgr=col,
            style=int(self._rng.integers(0, 4)),
            wobble_phase=float(self._rng.uniform(0.0, 6.28)),
        )
        rk.trail.append((sx, sy))
        self._rockets.append(rk)

    def _pick_burst_position(
        self,
        h: int,
        w: int,
        anchor_px: tuple[int, int] | None,
    ) -> tuple[float, float]:
        if anchor_px is not None and self._rng.random() < 0.20:
            ax, ay = anchor_px
            bx = float(np.clip(ax + self._rng.uniform(-160.0, 160.0), w * 0.12, w * 0.88))
            by = float(np.clip(ay - self._rng.uniform(90.0, 210.0), h * 0.14, h * 0.54))
            return bx, by
        return (
            float(self._rng.uniform(w * 0.10, w * 0.90)),
            float(self._rng.uniform(h * 0.14, h * 0.52)),
        )

    def _step(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        anchor_px: tuple[int, int] | None,
        active: bool,
    ) -> None:
        h, w = frame_shape

        if active and not self._was_active:
            self._burst_timer = 0.0
            self._rocket_timer = 0.0
        self._was_active = active

        if active:
            self._burst_timer -= dt
            if self._burst_timer <= 0.0:
                bx, by = self._pick_burst_position(h, w, anchor_px)
                self._spawn_burst(bx, by)
                if self._rng.random() < 0.52:
                    bx2, by2 = self._pick_burst_position(h, w, None)
                    self._spawn_burst(bx2, by2)
                self._burst_timer = float(self._rng.uniform(0.24, 0.44))

            self._rocket_timer -= dt
            if self._rocket_timer <= 0.0:
                self._spawn_rocket(h, w)
                self._rocket_timer = float(self._rng.uniform(0.30, 0.58))

        alive_rockets: list[_FireworkRocket] = []
        for rk in self._rockets:
            wobble = 65.0 * math.sin(self._elapsed * 22.0 + rk.wobble_phase)
            rk.x += (rk.vx + wobble) * dt
            rk.y += rk.vy * dt
            rk.vy += 220.0 * dt
            rk.trail.append((rk.x, rk.y))
            if rk.y <= rk.target_y or rk.vy >= -60.0:
                self._spawn_burst(rk.x, max(h * 0.12, rk.y), style=rk.style)
            else:
                alive_rockets.append(rk)
        self._rockets = alive_rockets

        alive_particles: list[_FireworkParticle] = []
        sub_sparks: list[_FireworkParticle] = []
        for p in self._particles:
            p.age += dt
            if p.age >= p.lifetime:
                if p.can_split and len(self._particles) + len(sub_sparks) < self.max_particles:
                    for k in range(4):
                        ang = (2.0 * math.pi * k / 4.0) + float(self._rng.uniform(-0.3, 0.3))
                        spd = float(self._rng.uniform(70.0, 145.0))
                        sp = _FireworkParticle(
                            x=p.x, y=p.y,
                            vx=p.vx * 0.3 + math.cos(ang) * spd,
                            vy=p.vy * 0.3 + math.sin(ang) * spd,
                            age=0.0,
                            lifetime=float(self._rng.uniform(0.35, 0.65)),
                            size=1.8,
                            color_bgr=p.color_bgr,
                            is_ember=True,
                            twinkle_phase=float(self._rng.uniform(0.0, 6.28)),
                            drag=2.4,
                            gravity=240.0,
                            can_split=False,
                        )
                        sp.trail.append((sp.x, sp.y))
                        sub_sparks.append(sp)
                continue

            drag = math.exp(-p.drag * dt)
            p.vx *= drag
            p.vy = p.vy * drag + p.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.trail.append((p.x, p.y))
            if -35.0 <= p.x <= w + 35.0 and -35.0 <= p.y <= h + 35.0:
                alive_particles.append(p)

        self._particles = (alive_particles + sub_sparks)[: self.max_particles]

        alive_glows: list[_SkyGlow] = []
        for g in self._sky_glows:
            g.age += dt
            if g.age < g.max_age:
                alive_glows.append(g)
        self._sky_glows = alive_glows

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_visible:
            return frame

        h, w = frame.shape[:2]
        alpha = self.intensity

        if alpha > 0.01:
            tint_strength = min(0.28, 0.22 * alpha)
            sky_tint = np.empty_like(frame)
            sky_tint[:, :] = (26, 12, 20)
            base = cv2.addWeighted(frame, 1.0 - tint_strength, sky_tint, tint_strength, 0)
        else:
            base = frame.copy()

        sw, sh = max(1, w // 2), max(1, h // 2)
        glow_small = np.zeros((sh, sw, 3), dtype=np.uint8)
        sharp_layer = np.zeros_like(frame)

        # Luminous burst illumination halos in the sky
        for g in self._sky_glows:
            t = g.age / g.max_age
            fade = ((1.0 - t) ** 1.8) * 0.45
            rad = max(6, int(g.max_radius * (0.35 + 0.65 * t)))
            col = (
                int(g.color_bgr[0] * fade),
                int(g.color_bgr[1] * fade),
                int(g.color_bgr[2] * fade),
            )
            cv2.circle(
                glow_small,
                (int(g.x * 0.5), int(g.y * 0.5)),
                max(4, rad // 2),
                col,
                -1,
                cv2.LINE_AA,
            )

        # Curved rocket launch trails
        for rk in self._rockets:
            pts = list(rk.trail)
            for idx in range(1, len(pts)):
                seg_fade = idx / len(pts)
                col = (
                    int(rk.color_bgr[0] * seg_fade),
                    int(rk.color_bgr[1] * seg_fade),
                    int(rk.color_bgr[2] * seg_fade),
                )
                p1 = (int(pts[idx - 1][0]), int(pts[idx - 1][1]))
                p2 = (int(pts[idx][0]), int(pts[idx][1]))
                cv2.line(sharp_layer, p1, p2, col, 2, cv2.LINE_AA)
                cv2.line(glow_small, (p1[0] // 2, p1[1] // 2), (p2[0] // 2, p2[1] // 2), col, 2, cv2.LINE_AA)
            cv2.circle(sharp_layer, (int(rk.x), int(rk.y)), 3, (235, 245, 255), -1, cv2.LINE_AA)

        # Multi-point curved glowing ribbon trails for every firework star
        for p in self._particles:
            progress = p.age / p.lifetime
            fade = max(0.0, 1.0 - progress) ** 1.2
            twinkle = (
                0.35 + 0.65 * abs(math.sin(self._elapsed * 19.0 + p.twinkle_phase))
                if p.is_ember
                else 0.85 + 0.15 * math.sin(self._elapsed * 12.0 + p.twinkle_phase)
            )
            opacity = fade * twinkle
            if opacity <= 0.02:
                continue

            x, y = int(p.x), int(p.y)
            if p.is_ember:
                col = (
                    int(p.color_bgr[0] * opacity),
                    int(p.color_bgr[1] * opacity),
                    int(p.color_bgr[2] * opacity),
                )
                r = max(1, int(p.size))
                cv2.circle(sharp_layer, (x, y), r, col, -1, cv2.LINE_AA)
                cv2.circle(glow_small, (x // 2, y // 2), max(1, r), col, -1, cv2.LINE_AA)
            else:
                pts = list(p.trail)
                n_pts = len(pts)
                for idx in range(1, n_pts):
                    t_seg = (idx / max(1, n_pts - 1)) ** 1.35
                    seg_op = opacity * t_seg
                    col = (
                        int(p.color_bgr[0] * seg_op),
                        int(p.color_bgr[1] * seg_op),
                        int(p.color_bgr[2] * seg_op),
                    )
                    p1 = (int(pts[idx - 1][0]), int(pts[idx - 1][1]))
                    p2 = (int(pts[idx][0]), int(pts[idx][1]))
                    thick = 2 if idx >= n_pts - 2 else 1
                    cv2.line(sharp_layer, p1, p2, col, thick, cv2.LINE_AA)
                    if idx >= n_pts - 3:
                        cv2.line(
                            glow_small,
                            (p1[0] // 2, p1[1] // 2),
                            (p2[0] // 2, p2[1] // 2),
                            col,
                            2,
                            cv2.LINE_AA,
                        )

                # Bright white-hot star tip
                core = (
                    int(min(255, p.color_bgr[0] * opacity + 150 * fade)),
                    int(min(255, p.color_bgr[1] * opacity + 150 * fade)),
                    int(min(255, p.color_bgr[2] * opacity + 150 * fade)),
                )
                cv2.circle(sharp_layer, (x, y), max(1, int(p.size * 0.65)), core, -1, cv2.LINE_AA)

        # Animated neon "ROCK ON!" banner
        if alpha > 0.03:
            text = "ROCK ON!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            pulse = 1.0 + 0.06 * math.sin(self._elapsed * 8.5)
            scale = (0.98 if w >= 900 else 0.72) * pulse
            (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
            tx = (w - tw) // 2
            ty = min(132, int(h * 0.21))

            phase = (self._elapsed * 2.8) % 3.0
            if phase < 1.0:
                neon_col = (55, 210, 255)
            elif phase < 2.0:
                neon_col = (245, 75, 235)
            else:
                neon_col = (255, 225, 60)

            halo_col = (
                int(neon_col[0] * alpha),
                int(neon_col[1] * alpha),
                int(neon_col[2] * alpha),
            )
            core_col = (int(255 * alpha), int(250 * alpha), int(240 * alpha))
            cv2.putText(
                glow_small,
                text,
                (tx // 2, ty // 2),
                font,
                scale * 0.5,
                halo_col,
                3,
                cv2.LINE_AA,
            )
            cv2.putText(sharp_layer, text, (tx, ty), font, scale, halo_col, 3, cv2.LINE_AA)
            cv2.putText(sharp_layer, text, (tx, ty), font, scale, core_col, 1, cv2.LINE_AA)

        glow_blurred = cv2.GaussianBlur(glow_small, (0, 0), sigmaX=5.5)
        glow_full = cv2.resize(glow_blurred, (w, h), interpolation=cv2.INTER_LINEAR)

        result = cv2.add(base, glow_full)
        result = cv2.add(result, sharp_layer)
        return result
