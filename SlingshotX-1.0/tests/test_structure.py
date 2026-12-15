# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Impulse structure, restitution elasticity, energy and power identities, poles."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from slingshot import Model, NoExcitation, design_baseline
from slingshot.linear import (
    conversion_factor,
    energy_decomposition,
    impulse_power_coefficient,
    impulse_structure,
    linearize,
    memory,
    period_one_orbits,
    power_decomposition,
    primary_resonance_impulse,
    receiver_impact_mass,
    resonance_factor,
    restitution_elasticity,
)


def lin_of(internal, **kw):
    return linearize(Model(replace(design_baseline(), **kw), NoExcitation(), internal=internal))


@pytest.mark.parametrize("K,r", [(0.0, 0.3), (-0.4, 0.4), (2.0, 0.5), (-2.0, 1.4), (-5.0, 0.9)])
def test_branches_lie_on_unit_circle(K, r):
    for sgn in (1, -1):
        j = resonance_factor(K, r, sgn)
        assert (r + K * j) ** 2 + j ** 2 == pytest.approx(1.0, abs=1e-12)


def test_saturation_fold_and_grazing():
    r = 0.6
    assert resonance_factor(-r, r, 1) == pytest.approx(1.0, abs=1e-14)  # saturation
    Ks = np.linspace(-20, 20, 2001)
    assert max(resonance_factor(k, r, 1) for k in Ks) <= 1.0 + 1e-12  # J <= J_env
    r = 1.4
    Kf = -math.sqrt(r * r - 1)
    ju, jl = resonance_factor(Kf, r, 1), resonance_factor(Kf, r, -1)
    assert ju == pytest.approx(jl, abs=1e-12)  # fold: branches merge
    assert ju == pytest.approx(abs(Kf) / r, abs=1e-12) and ju > 0  # nonzero impulse
    assert math.isnan(resonance_factor(-0.5, r, 1))  # no root inside the fold
    # grazing at r = 1
    assert resonance_factor(-0.3, 1.0, -1) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("internal,f,A,e", [("none", 3.22, 0.1, 0.8), ("none", 3.30, 0.1, 0.9),
                                            ("frozen", 2.1, 0.1, 0.5), ("free", 2.04, 0.1, 0.8)])
def test_elasticity_against_finite_differences(internal, f, A, e):
    om = 2 * math.pi * f
    s = impulse_structure(lin_of(internal, restitution=e), A, om)
    h = 1e-6
    sp = impulse_structure(lin_of(internal, restitution=e + h), A, om)
    sm = impulse_structure(lin_of(internal, restitution=e - h), A, om)
    for br, jj in ((1, "j_upper"), (-1, "j_lower")):
        if not getattr(s, jj) > 0:
            continue
        fd = (math.log(sp.J_env * getattr(sp, jj)) - math.log(sm.J_env * getattr(sm, jj))) / (2 * h)
        formula = restitution_elasticity(s.K, s.r, br) / ((1 + e) ** 2 * s.b)
        assert fd == pytest.approx(formula, rel=1e-6)


def test_solver_orbits_match_branches():
    lin = lin_of("none")
    om = 2 * math.pi * 3.22
    s = impulse_structure(lin, 0.1, om)
    assert s.regime == "two"
    js = sorted(o.impulse / s.J_env for o in period_one_orbits(lin, 0.1, om))
    assert js == pytest.approx(sorted([s.j_lower, s.j_upper]), rel=1e-10)


@pytest.mark.parametrize("internal,f", [("frozen", 2.1), ("frozen", 2.6), ("none", 3.22),
                                        ("free", 2.3)])
def test_energy_and_power_identities(internal, f):
    lin = lin_of(internal)
    for o in period_one_orbits(lin, 0.1, 2 * math.pi * f, n_check=1000):
        ed = energy_decomposition(lin, o)
        assert ed["dE_r"] == pytest.approx(ed["dE_r_direct"], rel=1e-9, abs=1e-15)
        assert ed["Lambda_r"] >= 0.0
        pdx = power_decomposition(lin, o, n=1000)
        assert pdx["P"] == pytest.approx(pdx["P_direct"], rel=1e-9)
        assert pdx["C"] > 0.0


def test_lambda_split_and_passivity():
    for internal in ("free", "frozen", "none"):
        lin = lin_of(internal)
        nd = lin.ndof
        M2 = receiver_impact_mass(lin)
        M1 = lin.mass[0, 0] / lin.c_pos[0] ** 2
        for f in (1.3, 2.1, 3.3):
            _, w, _, H = memory(lin, 2 * math.pi * f)
            H2 = float(w[nd + 1])
            H1 = H - H2
            lam, lam1, lam2 = 0.5 + lin.m_eff * H, 0.5 + M1 * H1, 0.5 + M2 * H2
            assert lam == pytest.approx(lin.m_eff / M1 * lam1 + lin.m_eff / M2 * lam2, rel=1e-12)
            assert min(lam, lam1, lam2) >= 0.0


def test_primary_resonance_limit():
    lin = lin_of("frozen", zeta_beam=1e-3, zeta_striker=1e-3, zeta_internal=1e-3, load=1e-3)
    wj, Jres = primary_resonance_impulse(lin, 1.0)
    for w, J in zip(wj, Jres, strict=True):
        fs = np.linspace(w * 0.995, w * 1.005, 801)
        om = fs[int(np.argmax([impulse_structure(lin, 1.0, x).D for x in fs]))]
        assert impulse_structure(lin, 1.0, om).J_env == pytest.approx(J, rel=5e-3)


def test_damped_memory_at_conservative_pole():
    lin = lin_of("frozen", load=1e-3)  # short circuit: modes decouple
    lam = np.linalg.eigvals(lin.A)
    lam = lam[np.imag(lam) > 0]
    k = int(np.argmin(np.abs(lam)))  # receiver mode
    zeta = -lam[k].real / abs(lam[k])
    om = lam[k].imag  # n = 1 pole of the damped mode
    _, _, _, H = memory(lin, om)
    Lam = 0.5 + lin.m_eff * H
    from slingshot.linear import undamped_modes
    w, p = undamped_modes(lin)
    j = int(np.argmin(np.abs(w - abs(lam[k]))))
    assert Lam == pytest.approx(lin.m_eff * p[j] / (2 * math.pi * zeta), rel=0.02)


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
def test_conversion_factor_bound(internal):
    """0 <= eta_imp <= 1 over the band; C agrees with the power decomposition."""
    lin = lin_of(internal)
    for f in np.linspace(1.0, 4.2, 33):
        c = conversion_factor(lin, 2 * math.pi * f)
        assert c["Lambda_r"] >= 0.0
        assert -1e-12 <= c["eta_imp"] <= 1.0 + 1e-9
    om = 2 * math.pi * 2.2
    orb = period_one_orbits(lin, 0.1, om)
    if orb:
        pd = power_decomposition(lin, orb[0])
        assert math.isclose(pd["C"], impulse_power_coefficient(lin, om), rel_tol=1e-9)


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
def test_conversion_factor_lossless_receiver(internal):
    """Without mechanical damping in the receiver, all absorbed energy reaches the load."""
    dev = replace(design_baseline(), zeta_beam=0.0, zeta_internal=0.0)
    lin = linearize(Model(dev, NoExcitation(), internal=internal))
    for f in (1.3, 2.1, 3.3):
        assert math.isclose(conversion_factor(lin, 2 * math.pi * f)["eta_imp"], 1.0, rel_tol=1e-6)
