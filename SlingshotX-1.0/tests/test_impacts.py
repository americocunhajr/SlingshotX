# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Impact law, numerical convergence and persistent-contact handling."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from slingshot import HarmonicExcitation, Model, NoExcitation, SolverOptions, simulate
from slingshot.diagnostics import (
    delivery_theory,
    receiver_delivery,
    striker_extraction,
    striker_loss_theory,
)


def state_at_contact(model, rng):
    th = rng.uniform(-0.2, 0.2)
    x = model.d1 * np.sin(th) + model.gap0  # delta = 0
    kw = dict(theta=th, x=x, thetad=rng.normal(0, 3.0), xd=rng.normal(0, 0.1))
    if model.ndof == 3:
        kw.update(phi=rng.uniform(-1.2, 1.2), phid=rng.normal(0, 3.0))
    y = model.state(**kw)
    # Make sure the bodies approach.
    if model.gap_rate(y) <= 0:
        y[model.ndof] *= -1.0
        y[model.ndof + 1] *= -1.0
    return y


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
@pytest.mark.parametrize("e", [0.0, 0.5, 0.8, 1.0])
def test_newton_impact_properties(device, internal, e):
    rng = np.random.default_rng(7)
    model = Model(device, NoExcitation(), internal=internal)
    nd = model.ndof
    for _ in range(50):
        y = state_at_contact(model, rng)
        dd = model.gap_rate(y)
        assert dd > 0
        y1, info = model.apply_impact(y, e)
        assert model.gap_rate(y1) == pytest.approx(-e * dd, rel=1e-12, abs=1e-15)
        # Energy loss formula and kinetic-energy bookkeeping agree.
        ke0 = info.ke_striker_minus + info.ke_receiver_minus
        ke1 = info.ke_striker_plus + info.ke_receiver_plus
        assert ke0 - ke1 == pytest.approx(info.energy_loss, rel=1e-10, abs=1e-18)
        # The generalised impulse M dqdot is along grad(delta) = (-d1 cos th, 1, 0).
        dp = model.mass_matrix(y) @ (y1[nd:2 * nd] - y[nd:2 * nd])
        grad = np.array([-model.d1 * np.cos(y[0]), 1.0, 0.0])[:nd]
        np.testing.assert_allclose(dp, -info.impulse * grad, rtol=1e-10, atol=1e-16)
        # Positions and voltage are continuous.
        np.testing.assert_array_equal(y1[:nd], y[:nd])
        assert y1[model.i_v] == y[model.i_v]


def test_effective_masses_reduce_to_closed_form(device):
    model = Model(device, NoExcitation(), internal="free")
    for phi in np.linspace(-1.4, 1.4, 9):
        y = model.state(theta=0.0, x=0.0, phi=phi)
        _, _, M1, M2 = model._normal_response(y)
        assert M1 == pytest.approx(device.striker.impact_mass, rel=1e-12)
        assert M2 == pytest.approx(device.receiver_impact_mass(phi), rel=1e-12)


def test_extraction_matches_theory_for_receiver_at_rest(device):
    model = Model(device, NoExcitation(), internal="free")
    e = device.restitution
    for phi in np.linspace(-1.2, 1.2, 7):
        y = model.state(theta=0.0, x=device.gap, phi=phi, thetad=-2.0)  # striker moves to -x
        y1, info = model.apply_impact(y, e)
        mu = info.striker_mass / info.receiver_mass
        imp = {k: np.array([getattr(info, k)]) for k in
               ("ke_striker_minus", "ke_striker_plus", "ke_receiver_minus", "ke_receiver_plus")}
        # Striker loss: 1 - (v1+/v1-)^2 with v1+ = v1-(mu - e)/(1 + mu).
        assert striker_extraction(imp)[0] == pytest.approx(
            float(striker_loss_theory(mu, e)), rel=1e-9)
        # Energy delivered to the receiver, as a fraction of the striker's energy.
        assert receiver_delivery(imp)[0] == pytest.approx(float(delivery_theory(mu, e)),
                                                         rel=1e-9)
        # The difference is exactly the impact loss.
        assert (info.ke_striker_minus - info.ke_striker_plus) - info.ke_receiver_plus == \
            pytest.approx(info.energy_loss, rel=1e-9)


def test_tolerance_convergence(device):
    exc = HarmonicExcitation(amplitude=0.3, frequency=2.4)
    model = Model(device, exc)
    t_end = 4 * exc.period
    finals, impacts = [], []
    for tol in (1e-7, 1e-9, 1e-11):
        r = simulate(model, t_end, options=SolverOptions(rtol=tol, atol_factor=tol))
        finals.append(r.y_final[: 2 * model.ndof + 1] / model.scales()[: 2 * model.ndof + 1])
        impacts.append(r.impacts["t"])
    assert len(impacts[0]) == len(impacts[1]) == len(impacts[2]) > 0
    err_coarse = np.max(np.abs(finals[0] - finals[2]))
    err_mid = np.max(np.abs(finals[1] - finals[2]))
    assert err_mid < 1e-7
    assert err_mid < err_coarse
    assert np.max(np.abs(impacts[1] - impacts[2])) < 1e-8


def test_chattering_resolves_into_persistent_contact(device):
    # Preloaded pad: the striker's equilibrium lies inside the pad, so a released
    # striker bounces with a geometrically shrinking sequence (bouncing ball) and
    # must settle into persistent contact.
    dev = replace(device, gap=-0.5e-3)
    model = Model(dev, NoExcitation())
    y0 = model.state(theta=0.05)
    assert model.gap(y0) < 0
    res = simulate(model, 6.0, y0=y0)
    assert res.contact_intervals.shape[0] >= 1
    assert res.contact_intervals[-1, 1] == pytest.approx(6.0)
    # The bounce sequence is resolved impact by impact until it becomes plastic.
    assert np.sum(res.impacts["plastic"]) >= 1
    assert res.impacts["gap_rate_minus"][-1] <= 1e-6 * model.d1 * dev.omega_striker(0.0)
    # Constraint satisfied and compressive during contact.
    t_c = res.contact_intervals[-1, 0]
    mask = res.t > t_c + 0.05
    gaps = np.array([model.gap(res.y[:, k]) for k in np.flatnonzero(mask)])
    forces = np.array([model.contact_force_free(res.t[k], res.y[:, k])
                       for k in np.flatnonzero(mask)])
    assert np.max(np.abs(gaps)) < 1e-9
    assert np.all(forces > 0)
    # Long Baumgarte-stabilised contact phase: looser than the free-flight ledger test.
    residual, scale = res.energy_residual()
    assert np.max(np.abs(residual)) / scale < 1e-7
    assert abs(res.ledger("W_contact")[-1]) < 1e-9 * scale
