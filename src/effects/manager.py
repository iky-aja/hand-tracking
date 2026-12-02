"""Effect orchestrator managing smooth transitions across all gesture effects."""

from __future__ import annotations

import numpy as np

from src.config import GestureType
from src.effects.base import BaseEffect
from src.effects.disco_effect import DiscoEffect
from src.effects.fireworks_effect import FireworksEffect
from src.effects.heart_effect import HeartEffect
from src.effects.rain_effect import RainEffect


class EffectManager:
    """Coordinates Rain, Heart, Disco, and Fireworks effects with smooth cross-fading."""

    def __init__(self, fade_in_speed: float = 4.2, fade_out_speed: float = 3.2) -> None:
        self.effects: dict[GestureType, BaseEffect] = {
            GestureType.TWO_FINGERS: RainEffect(
                fade_in_speed=fade_in_speed,
                fade_out_speed=fade_out_speed,
            ),
            GestureType.HEART_HANDS: HeartEffect(
                fade_in_speed=fade_in_speed,
                fade_out_speed=fade_out_speed,
            ),
            GestureType.FIST: DiscoEffect(
                fade_in_speed=fade_in_speed,
                fade_out_speed=fade_out_speed,
            ),
            GestureType.METAL: FireworksEffect(
                fade_in_speed=fade_in_speed,
                fade_out_speed=fade_out_speed,
            ),
        }

    def update(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        active_gesture: GestureType,
        anchor_px: tuple[int, int] | None,
    ) -> None:
        """Update every effect's intensity and particle simulation."""
        for gesture_key, effect in self.effects.items():
            effect.update(
                dt=dt,
                frame_shape=frame_shape,
                anchor_px=anchor_px,
                active=(gesture_key == active_gesture),
            )

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Render all currently visible effects onto the BGR frame."""
        output = frame
        for effect in self.effects.values():
            if effect.is_visible:
                output = effect.render(output)
        return output
