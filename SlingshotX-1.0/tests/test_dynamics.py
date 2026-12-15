# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Verification of the smooth dynamics: linear spectrum, energy conservation, ledger."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from slingshot import HarmonicExcitation, Model, NoExcitation, SolverOptions, simulate

from .conftest import conservative, undamped_uncoupled


def numerical_jacobian(model, y, h=1e-7):
    n = 2 * model.ndof + 1
    J = np.zeros((n, n))
    scale = model.scales()[:n]
    for j in range(n):
        dy = np.zeros(model.n_state)
        dy[j] = h * scale[j]
        J[:, j] = (model.rhs_free(0.0, y + dy)[:n] - model.rhs_free(0.0, y - dy)[:n]) / (2 * dy[j])
    return J


@pytest.mark.parametrize("tilt", [0.0, 0.7])
def test_linear_frequencies(device, tilt):
    dev = undamped_uncoupled(device)
    model = Model(dev, NoExcitation(), tilt=tilt)
    lam = np.linalg.eigvals(numerical_jacobian(model, model.state()))
    freqs = np.sort(np.abs(lam.imag[lam.imag > 1e-6]))

    g = dev.g_eff(tilt)
    m2, l2, J2 = dev.internal.mass, dev.internal.l_cm, dev.internal.inertia
    Mm = np.array([[dev.receiver_mass + m2, m2 * l2], [m2 * l2, J2]])
    K = np.diag([dev.k_short(tilt), m2 * g * l2])
    w_rec = np.sqrt(np.sort(np.linalg.eigvals(np.linalg.solve(Mm, K)).real))
    expected = np.sort(np.concatenate([[dev.omega_striker(tilt)], w_rec]))
    np.testing.assert_allclose(freqs, expected, rtol=1e-6)
    assert model.omega_max() == pytest.approx(expected.max(), rel=1e-9)


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
def test_energy_conservation(device, internal):
    dev = replace(conservative(device), gap=1.0)  # no impacts
    model = Model(dev, NoExcitation(), internal=internal)
    kw = dict(theta=0.4, x=3e-3, thetad=-1.0, xd=0.05, v=2.0)
    if internal == "free":
        kw.update(phi=0.5, phid=2.0)
    y0 = model.state(**kw)
    res = simulate(model, 8.0, y0=y0, options=SolverOptions(rtol=1e-12, atol_factor=1e-12))
    E = res.energy()
    assert np.max(np.abs(E - E[0])) / E[0] < 1e-9


def test_ledger_closes_with_forcing_damping_and_impacts(device):
    exc = HarmonicExcitation(amplitude=0.3, frequency=2.4, vertical_amplitude=0.5,
                             vertical_phase=0.3)
    model = Model(device, exc, tilt=0.2)
    res = simulate(model, 10 * exc.period)
    assert res.impacts["t"].size > 5
    residual, scale = res.energy_residual()
    assert np.max(np.abs(residual)) / scale < 1e-9
    # Harvested energy is positive and bounded by the input work.
    assert 0 < res.ledger("D_elec")[-1] < res.ledger("W_in")[-1]
    # Each subsystem balances separately once impact jumps are accounted for.
    res_s, res_r, scale_s = res.subsystem_residuals()
    assert np.max(np.abs(res_s)) / scale_s < 1e-9
    assert np.max(np.abs(res_r)) / scale_s < 1e-9


def test_zero_excitation_rest_is_equilibrium(device):
    model = Model(device, NoExcitation())
    rhs = model.rhs_free(0.0, model.state())
    assert np.all(rhs == 0.0)


def test_gravity_softening_matches_k_short(device):
    model = Model(device, NoExcitation(), tilt=0.3)
    assert model.k_short == pytest.approx(device.k_short(0.3), rel=1e-14)
    assert model.g_eff == pytest.approx(device.g * math.cos(0.3))


def test_dimensional_consistency_under_time_scaling(device):
    """g, moduli, d31, R, forcing rescaled so that the response is the same in time s t."""
    from dataclasses import asdict

    from slingshot import Bimorph

    s = 1.7
    b = device.beam
    beam_s = Bimorph(**{**asdict(b), "E_sub": b.E_sub * s**2, "s11E": b.s11E / s**2,
                        "d31": b.d31 / s})
    dev_s = replace(device, beam=beam_s, g=device.g * s**2, load=device.load / s)
    f, A = 2.4, 0.3
    T = 1.0 / f
    t_eval = T / 64 * np.arange(64 * 12 + 1)
    r1 = simulate(Model(device, HarmonicExcitation(A, f)), 12 * T, t_eval=t_eval)
    r2 = simulate(Model(dev_s, HarmonicExcitation(A * s**2, f * s)), 12 * T / s,
                  t_eval=t_eval / s)
    np.testing.assert_allclose(r2.y[0], r1.y[0], rtol=1e-6, atol=1e-8)  # theta
    np.testing.assert_allclose(r2.y[1], r1.y[1], rtol=1e-6, atol=1e-11)  # x
    np.testing.assert_allclose(r2.impacts["t"] * s, r1.impacts["t"], rtol=1e-8, atol=1e-10)
    assert r2.mean_power(6 * T / s) == pytest.approx(s**3 * r1.mean_power(6 * T), rel=1e-6)
