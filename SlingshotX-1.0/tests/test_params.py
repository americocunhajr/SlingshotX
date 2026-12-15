# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import asdict, replace

import pytest
from scipy.integrate import quad

from slingshot import Bimorph, Pendulum, design_baseline
from slingshot import params as P


def psi(xi):
    return xi**2 * (3 - xi) / 2


def dpsi(xi):
    return 3 * xi - 1.5 * xi**2


def ddpsi(xi):
    return 3 - 3 * xi


@pytest.mark.parametrize(
    "integrand, expected",
    [
        (lambda s: psi(s) ** 2, P.SHAPE_MODAL_MASS),
        (psi, P.SHAPE_FORCING),
        (lambda s: ddpsi(s) ** 2, P.SHAPE_STIFFNESS),
        (lambda s: dpsi(s) ** 2, P.SHAPE_SHORTENING),
        (lambda s: (1 - s) * dpsi(s) ** 2, P.SHAPE_SELFWEIGHT),
    ],
)
def test_shape_integrals(integrand, expected):
    value, _ = quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    assert value == pytest.approx(expected, rel=1e-11)


def test_shape_point_values():
    assert dpsi(1.0) == P.SHAPE_TIP_SLOPE
    assert ddpsi(0.0) == P.SHAPE_ROOT_CURVATURE
    assert psi(1.0) == 1.0


def test_homogeneous_limit_of_bending_stiffness():
    # Shim with the same modulus as the PZT: EI must equal E b h^3 / 12.
    b = Bimorph(length=0.05, E_sub=1 / 16.4e-12)
    h = b.t_sub + 2 * b.t_pzt
    assert b.EI == pytest.approx(b.E_pzt * b.width * h**3 / 12, rel=1e-12)


def test_series_parallel_relations():
    s = Bimorph(length=0.05, connection="series")
    p = Bimorph(length=0.05, connection="parallel")
    assert p.coupling == pytest.approx(2 * s.coupling, rel=1e-14)
    assert p.capacitance == pytest.approx(4 * s.capacitance, rel=1e-14)
    # The electromechanical coupling factor does not depend on the wiring.
    assert p.coupling**2 / p.capacitance == pytest.approx(s.coupling**2 / s.capacitance)


def test_parallel_axis_bound_is_enforced():
    with pytest.raises(ValueError):
        Pendulum(mass=1.0, l_cm=1.0, inertia=0.5)


def test_baseline_hits_design_targets(device):
    assert device.mu1 == pytest.approx(1.5, rel=1e-12)
    assert device.mu2 == pytest.approx(2.0, rel=1e-12)
    assert device.lambda_g(0.0) == pytest.approx(0.5, rel=1e-9)
    assert device.alpha_e(0.0) == pytest.approx(1.0, rel=1e-12)
    assert device.tip_mass > 0


def test_matched_angle_is_consistent(device):
    phi = device.matched_angle
    assert phi is not None
    assert device.receiver_impact_mass(phi) == pytest.approx(device.striker.impact_mass,
                                                             rel=1e-12)


def test_tilt_scales_gravity_terms(device):
    alpha = 0.6
    assert device.k_geometric(alpha) == pytest.approx(device.k_geometric(0) * math.cos(alpha))
    assert device.omega_striker(alpha) == pytest.approx(
        device.omega_striker(0) * math.sqrt(math.cos(alpha)))
    assert device.k_short(alpha) > device.k_short(0)


def test_buckled_design_is_rejected(device):
    with pytest.raises(ValueError):
        replace(device, tip_mass=10 * device.tip_mass)


def test_unreachable_matching_returns_none():
    d = design_baseline(mu1=4.0)  # mu1 > 1 + mu2 rho2: never matched
    assert d.matched_angle is None


def test_device_round_trip_dict(device):
    data = device.to_dict()
    assert data["beam"]["length"] == device.beam.length
    assert asdict(device.striker)["contact_arm"] == device.striker.contact_arm
