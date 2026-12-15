# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Closed-form linear theory against the full model."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from slingshot import HarmonicExcitation, Model, NoExcitation, simulate
from slingshot.linear import (
    best_valid_orbit,
    capture_bound,
    delivered_fraction,
    impact_compliance_loaded,
    impact_compliance_undamped,
    linearize,
    loaded_modes,
    optimal_receiver_velocity_ratio,
    period_one_orbits,
    periodic_orbit,
    undamped_modes,
)

from .conftest import undamped_uncoupled


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
def test_linear_matrix_is_the_jacobian(device, internal):
    model = Model(device, NoExcitation(), internal=internal)
    lin = linearize(model)
    n, y0, h = lin.n, model.state(), 1e-7
    scale = model.scales()[:n]
    J = np.zeros((n, n))
    for j in range(n):
        dy = np.zeros(model.n_state)
        dy[j] = h * scale[j]
        J[:, j] = (model.rhs_free(0, y0 + dy)[:n] - model.rhs_free(0, y0 - dy)[:n]) / (2 * dy[j])
    np.testing.assert_allclose(J, lin.A, rtol=1e-6, atol=1e-9 * np.max(np.abs(lin.A)))


@pytest.mark.parametrize("e", [0.3, 0.8, 1.0])
@pytest.mark.parametrize("mu", [0.2, 1.0, 3.0])
def test_capture_bound_is_the_maximum(e, mu):
    res = minimize_scalar(lambda r: -delivered_fraction(r, mu, e), bounds=(-10, 0.999),
                          method="bounded", options={"xatol": 1e-12})
    assert -res.fun == pytest.approx(capture_bound(mu, e), rel=1e-9)
    assert res.x == pytest.approx(optimal_receiver_velocity_ratio(mu, e), abs=1e-6)
    # Receiver at rest recovers the classical (1+e)^2 mu / (1+mu)^2.
    assert delivered_fraction(0.0, mu, e) == pytest.approx((1 + e) ** 2 * mu / (1 + mu) ** 2)


def test_period_one_orbit_satisfies_its_conditions(device):
    lin = linearize(Model(device, NoExcitation(), internal="frozen"))
    for o in period_one_orbits(lin, 0.1, 2 * math.pi * 2.4):
        assert lin.c_pos @ o.z_minus == pytest.approx(lin.gap, rel=1e-10)
        assert lin.c_vel @ o.z_plus == pytest.approx(-lin.restitution * (lin.c_vel @ o.z_minus),
                                                     rel=1e-10)
        assert o.approach_speed > 0


def test_undamped_admittances_have_closed_form(device):
    # Uncoupled transducer: the modes are those of the mechanical system alone.
    dev = undamped_uncoupled(device)
    lin = linearize(Model(dev, NoExcitation(), internal="frozen"))
    w, p = undamped_modes(lin)
    assert np.sum(p) == pytest.approx(1.0 / lin.m_eff, rel=1e-12)
    # tiny damping regularises the sums; compare with the cot formula
    lin_d = linearize(Model(replace(dev, zeta_striker=1e-7, zeta_beam=1e-7), NoExcitation(),
                            internal="frozen"))
    omega = 2 * math.pi * 2.3
    orb = period_one_orbits(lin_d, 0.1, omega)
    assert orb, "expected an orbit"
    assert orb[0].admittance_H == pytest.approx(-0.5 / lin.m_eff, rel=1e-4)
    assert orb[0].admittance_G == pytest.approx(impact_compliance_undamped(lin, omega), rel=1e-4)


@pytest.mark.parametrize("internal, f", [("frozen", 2.4), ("free", 2.2), ("none", 2.5)])
def test_closed_form_orbit_matches_full_model(device, internal, f):
    A = 0.1
    model = Model(device, HarmonicExcitation(A, f), internal=internal)
    orbit = best_valid_orbit(linearize(model), A, 2 * math.pi * f)
    assert orbit is not None
    T = 1.0 / f
    res = simulate(model, 150 * T)
    imp = res.impacts_after(100 * T)
    assert imp["t"].size == 50  # one impact per period
    phase = imp["t"] % T
    assert np.std(phase) < 1e-6 * T
    assert np.mean(phase) == pytest.approx(orbit.t_impact, abs=2e-3 * T)
    assert np.mean(imp["impulse"]) == pytest.approx(orbit.impulse, rel=1e-2)
    assert res.mean_power(100 * T) == pytest.approx(orbit.power_load, rel=2e-2)


def test_periodic_orbit_reduces_to_period_one(device):
    lin = linearize(Model(device, NoExcitation(), internal="frozen"))
    omega = 2 * math.pi * 2.4
    p1 = best_valid_orbit(lin, 0.1, omega)
    o = periodic_orbit(lin, 0.1, omega, 1, np.array([p1.t_impact + 0.003]))
    assert o.converged and o.valid
    assert o.times[0] == pytest.approx(p1.t_impact, abs=1e-9)
    assert o.impulses[0] == pytest.approx(p1.impulse, rel=1e-9)
    assert o.power_load == pytest.approx(p1.power_load, rel=1e-4)


def test_two_impact_orbit_matches_full_model(device):
    f, A = 1.6, 0.1
    model = Model(device, HarmonicExcitation(A, f), internal="free")
    lin = linearize(model)
    # the period-one orbit is inadmissible here (a second impact is unavoidable)
    assert not any(o.admissible for o in period_one_orbits(lin, A, 2 * math.pi * f))
    T = 1.0 / f
    res = simulate(model, 200 * T)
    imp = res.impacts_after(150 * T)
    assert imp["t"].size == 100  # two impacts per period
    ph = np.sort(imp["t"] % T)
    seed = np.array([np.median(c) for c in np.array_split(ph, 2)])
    o = periodic_orbit(lin, A, 2 * math.pi * f, 1, seed)
    assert o.valid and o.n == 2
    np.testing.assert_allclose(np.sort(o.times), seed, atol=2e-3 * T)
    assert res.mean_power(150 * T) == pytest.approx(o.power_load, rel=2e-2)


def test_loaded_modes_reduce_to_short_circuit_without_coupling(device):
    model = Model(undamped_uncoupled(device), NoExcitation(), internal="free")
    lin = linearize(model)
    w_sc, p_sc = undamped_modes(lin)
    w_l, p_l = loaded_modes(lin, model)
    np.testing.assert_allclose(w_l, w_sc, rtol=1e-10)
    np.testing.assert_allclose(p_l, p_sc, rtol=1e-8)


def test_large_amplitude_impulse_peak_sits_at_loaded_impact_resonance(device):
    from scipy.optimize import brentq
    model = Model(device, NoExcitation(), internal="frozen")
    lin = linearize(model)
    f0 = brentq(lambda f: impact_compliance_loaded(lin, model, 2 * math.pi * f), 2.05, 2.2)
    fs = np.arange(2.05, 2.2, 0.001)
    J = [max(o.impulse for o in period_one_orbits(lin, 3.0, 2 * math.pi * f, n_check=20))
         for f in fs]
    assert fs[int(np.argmax(J))] == pytest.approx(f0, rel=2e-3)
