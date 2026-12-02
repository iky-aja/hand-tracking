"""Base class for interactive visual effects with smooth fade transitions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEffect(ABC):
    """Abstract base class managing smooth fade-in / fade-out intensity."""

    def __init__(self, fade_in_speed: float = 4.2, fade_out_speed: float = 3.2) -> None:
        self.intensity: float = 0.0
        self.fade_in_speed = fade_in_speed
        self.fade_out_speed = fade_out_speed
        self._elapsed: float = 0.0

    @property
    def is_visible(self) -> bool:
        """Return True while the effect still has non-negligible opacity."""
        return self.intensity > 0.01

    def update(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        anchor_px: tuple[int, int] | None,
        active: bool,
    ) -> None:
        """Advance fade intensity and internal particle simulation."""
        dt = max(0.0, min(dt, 0.1))
        self._elapsed += dt

        if active:
            self.intensity = min(1.0, self.intensity + self.fade_in_speed * dt)
        else:
            self.intensity = max(0.0, self.intensity - self.fade_out_speed * dt)

        if self.is_visible or active:
            self._step(dt, frame_shape, anchor_px, active)

    @abstractmethod
    def _step(
        self,
        dt: float,
        frame_shape: tuple[int, int],
        anchor_px: tuple[int, int] | None,
        active: bool,
    ) -> None:
        """Advance effect-specific simulation state."""

    @abstractmethod
    def render(self, frame: np.ndarray) -> np.ndarray:
        """Composite the effect onto the BGR frame and return the result."""
