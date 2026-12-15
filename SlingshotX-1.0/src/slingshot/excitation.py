# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Prescribed base excitation (frame accelerations).

The host structure is assumed unaffected by the harvester, so the base enters
only through inertial forces in the frame: a horizontal acceleration ``a_h(t)``
(positive along +x, from the receiver towards the striker) and a vertical
acceleration ``a_v(t)`` (positive upwards, which increases apparent gravity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class BaseExcitation(Protocol):
    def horizontal(self, t: float) -> float: ...

    def vertical(self, t: float) -> float: ...

    @property
    def period(self) -> float | None: ...


@dataclass(frozen=True)
class NoExcitation:
    def horizontal(self, t: float) -> float:
        return 0.0

    def vertical(self, t: float) -> float:
        return 0.0

    @property
    def period(self) -> float | None:
        return None


@dataclass(frozen=True)
class HarmonicExcitation:
    """a_h = A cos(Omega t + phase),  a_v = A_v cos(Omega t + phase_v)."""

    amplitude: float  # horizontal acceleration amplitude [m s^-2]
    frequency: float  # [Hz]
    phase: float = 0.0
    vertical_amplitude: float = 0.0
    vertical_phase: float = 0.0

    def __post_init__(self) -> None:
        if self.frequency <= 0.0:
            raise ValueError("frequency must be positive")

    @property
    def omega(self) -> float:
        return 2.0 * math.pi * self.frequency

    @property
    def period(self) -> float:
        return 1.0 / self.frequency

    def horizontal(self, t: float) -> float:
        return self.amplitude * math.cos(self.omega * t + self.phase)

    def vertical(self, t: float) -> float:
        if self.vertical_amplitude == 0.0:
            return 0.0
        return self.vertical_amplitude * math.cos(self.omega * t + self.vertical_phase)
