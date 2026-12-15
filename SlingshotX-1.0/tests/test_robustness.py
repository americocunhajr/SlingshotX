# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Checks of the robustness extensions: FE receiver, compliant contact, pivot friction."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from slingshot import HarmonicExcitation, Model, NoExcitation, design_baseline, simulate
from slingshot.compliant import ContactLaw, simulate_compliant
from slingshot.fe import beam_matrices, fe_linear_system
from slingshot.linear import linearize, period_one_orbits, undamped_modes


@pytest.fixture(scope="module")
def dev():
    return design_baseline()


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
def test_fe_low_modes_match_ritz(dev, internal):
    """Gravity-softened FE receiver: striker and low receiver modes within 0.5 % of
    the single-mode Ritz model (undamped, short circuit)."""
    n = 3 if internal == "free" else 2
    w_ritz, _ = undamped_modes(linearize(Model(dev, NoExcitation(), internal=internal)))
    w_fe, _ = undamped_modes(fe_linear_system(dev, internal, 16)[0])
    assert np.allclose(np.sort(w_fe)[:n], np.sort(w_ritz)[:n], rtol=5e-3)


def test_fe_mode_truncation_with_all_modes_is_exact(dev):
    full, _ = fe_linear_system(dev, "free", 8)
    nb = beam_matrices(dev, "free", 8)[0].shape[0]
    trunc, _ = fe_linear_system(dev, "free", 8, n_modes=nb)
    assert trunc.m_eff == pytest.approx(full.m_eff, rel=1e-10)
    om = 2 * math.pi * 2.3
    pf = [o.power_load for o in period_one_orbits(full, 0.3, om, 400)]
    pt = [o.power_load for o in period_one_orbits(trunc, 0.3, om, 400)]
    assert np.allclose(sorted(pf), sorted(pt), rtol=1e-8)


def test_fe_rayleigh_default_reproduces_equal_ratios(dev):
    a, ia = fe_linear_system(dev, "frozen", 8)
    b, ib = fe_linear_system(dev, "frozen", 8, zeta_2=dev.zeta_beam)
    assert ia["rayleigh"] == pytest.approx(ib["rayleigh"])
    assert np.allclose(a.A, b.A)
    c, _ = fe_linear_system(dev, "frozen", 8, zeta_2=0.05)
    assert not np.allclose(a.A, c.A)


def test_fe_converges_with_mesh(dev):
    """Impact mass converges at first order in the element size (point contact)."""
    m = [fe_linear_system(dev, "none", n)[0].m_eff for n in (8, 16, 32)]
    ratio = abs(m[2] - m[1]) / abs(m[1] - m[0])
    assert 0.3 < ratio < 0.7
    assert abs(m[2] - m[1]) / m[2] < 1e-3


def test_hertz_contact_recovers_newton_power_in_period_one_regime(dev):
    """Away from resonance, a stiff Hertz contact changes the power by < 0.5 %."""
    exc = HarmonicExcitation(0.1, 2.4)
    model = Model(dev, exc, internal="frozen")
    T = exc.period
    p_newton = simulate(model, 120 * T).mean_power(80 * T)
    radius = (3 * dev.striker.mass / (4 * math.pi * 7850)) ** (1 / 3)
    law = ContactLaw.hertz_sphere_on_flat(radius, 200e9, 0.3, 200e9, 0.3, dev.restitution)
    res = simulate_compliant(model, law, 120 * T)
    assert res.result.mean_power(80 * T) == pytest.approx(p_newton, rel=5e-3)
    r, scale = res.result.energy_residual()
    assert abs(r[-1]) / scale < 1e-7
    c = res.contacts
    assert np.all(c[:, 1] - c[:, 0] < 1e-3)  # sub-millisecond contacts


def test_friction_ledger_closes(dev):
    d = replace(dev, coulomb_striker=2e-6, coulomb_internal=3e-6)
    exc = HarmonicExcitation(0.1, 2.2)
    res = simulate(Model(d, exc, internal="free"), 40 * exc.period)
    r, scale = res.energy_residual()
    assert abs(r[-1]) / scale < 1e-7
