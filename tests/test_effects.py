"""Unit and rendering tests for Rain, Heart, Disco, and EffectManager."""

from __future__ import annotations

import numpy as np

from src.config import GestureType
from src.effects.disco_effect import DiscoEffect
from src.effects.fireworks_effect import FireworksEffect
from src.effects.heart_effect import HeartEffect
from src.effects.manager import EffectManager
from src.effects.rain_effect import RainEffect


def test_individual_effects_fade_and_render() -> None:
    frame = np.full((480, 640, 3), 60, dtype=np.uint8)

    for effect in (
        RainEffect(num_drops=60),
        HeartEffect(max_particles=30),
        DiscoEffect(num_orbs=16),
        FireworksEffect(max_particles=120),
    ):
        assert not effect.is_visible
        for _ in range(10):
            effect.update(dt=0.05, frame_shape=(480, 640), anchor_px=(320, 220), active=True)
        assert effect.intensity > 0.8
        out = effect.render(frame.copy())
        assert out.shape == frame.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, frame)

        for _ in range(40):
            effect.update(dt=0.05, frame_shape=(480, 640), anchor_px=None, active=False)
        assert effect.intensity == 0.0
        assert not effect.is_visible


def test_fireworks_particles_finish_naturally_and_retrigger() -> None:
    fw = FireworksEffect(max_particles=150)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # First activation spawns burst immediately
    fw.update(dt=0.033, frame_shape=(480, 640), anchor_px=(320, 300), active=True)
    assert len(fw._particles) > 0
    assert len(fw._particles) <= 150

    # Release gesture immediately: particles stay alive and finish naturally
    fw.update(dt=0.05, frame_shape=(480, 640), anchor_px=None, active=False)
    assert fw.is_visible
    assert len(fw._particles) > 0

    # Advance enough time so both the initial burst and launched rocket sparks finish naturally
    for _ in range(70):
        fw.update(dt=0.05, frame_shape=(480, 640), anchor_px=None, active=False)
    assert len(fw._particles) == 0
    assert len(fw._rockets) == 0
    assert not fw.is_visible

    # Re-detecting Metal gesture triggers a fresh burst right away
    fw.update(dt=0.033, frame_shape=(480, 640), anchor_px=(320, 300), active=True)
    assert len(fw._particles) > 0
    out = fw.render(frame.copy())
    assert out.sum() > 0


def test_effect_manager_smooth_crossfade() -> None:
    mgr = EffectManager()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    for _ in range(6):
        mgr.update(0.05, (360, 640), GestureType.TWO_FINGERS, (200, 180))
    assert mgr.effects[GestureType.TWO_FINGERS].intensity > 0.5

    # Transition to Two-Hand Heart: Rain fades while Heart rises simultaneously
    mgr.update(0.05, (360, 640), GestureType.HEART_HANDS, (320, 190))
    assert mgr.effects[GestureType.TWO_FINGERS].is_visible
    assert mgr.effects[GestureType.HEART_HANDS].is_visible

    out = mgr.render(frame.copy())
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_rain_spawns_lightning_and_heart_fills_edges() -> None:
    rain = RainEffect(num_drops=80)
    heart = HeartEffect(max_particles=120)
    frame = np.full((480, 640, 3), 20, dtype=np.uint8)

    saw_lightning = False
    for _ in range(25):
        rain.update(0.05, (480, 640), (320, 240), active=True)
        if rain._flash_alpha > 0.0 or len(rain._bolts) > 0:
            saw_lightning = True
            rain_out = rain.render(frame.copy())
            assert rain_out.shape == frame.shape
    assert saw_lightning

    for _ in range(18):
        heart.update(0.05, (480, 640), (320, 240), active=True)
    assert len(heart._particles) > 40
    # Verify particles span beyond just the center region toward screen edges
    xs = [p.x for p in heart._particles]
    assert min(xs) < 180.0 or max(xs) > 460.0
    heart_out = heart.render(frame.copy())
    assert heart_out.shape == frame.shape
