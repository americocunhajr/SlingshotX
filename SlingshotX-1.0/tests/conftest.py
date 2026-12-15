# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import pytest

from slingshot import Bimorph, Device, design_baseline


@dataclass(frozen=True)
class ConstantExcitation:
    """Frozen base accelerations, used to compare instantaneous equations."""

    a_h: float
    a_v: float

    def horizontal(self, t: float) -> float:
        return self.a_h

    def vertical(self, t: float) -> float:
        return self.a_v

    @property
    def period(self) -> None:
        return None


@pytest.fixture(scope="session")
def device() -> Device:
    return design_baseline()


def undamped_uncoupled(device: Device) -> Device:
    """Same geometry with zero damping and zero piezoelectric coupling."""
    beam = Bimorph(**{**asdict(device.beam), "d31": 0.0})
    return replace(device, beam=beam, zeta_beam=0.0, zeta_striker=0.0, zeta_internal=0.0)


def conservative(device: Device) -> Device:
    """Zero mechanical damping and an (almost) open circuit: energy is conserved."""
    return replace(device, zeta_beam=0.0, zeta_striker=0.0, zeta_internal=0.0, load=1e30)
