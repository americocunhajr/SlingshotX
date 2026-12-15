# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Independent derivation of the equations of motion from body kinematics.

The Lagrangian is built here from the positions of each body (tip point masses,
the rigid internal pendulum, the striker and the Ritz beam), using only
primitive device quantities.  Lagrange's equations are derived symbolically
and compared with ``Model.accelerations`` at random states.
"""

from __future__ import annotations

import numpy as np
import pytest

from slingshot import Model

from .conftest import ConstantExcitation

sp = pytest.importorskip("sympy")


def symbolic_accelerations(device, internal: str, tilt: float):
    t = sp.symbols("t")
    a_h, a_v, P, v = sp.symbols("a_h a_v P v")
    th = sp.Function("th")(t)
    x = sp.Function("x")(t)
    ph = sp.Function("ph")(t) if internal == "free" else sp.Integer(0)

    b = device.beam
    g_t = device.g_eff(tilt) + a_v
    m, Mb, Gb = device.tip_mass, b.modal_mass, b.forcing_mass
    zeta, kb, sw = b.shortening, b.k_bending, b.selfweight_coeff
    J1 = device.striker.inertia
    m1l1 = device.striker.mass * device.striker.l_cm
    d1 = device.striker.contact_arm
    if internal == "none":
        m2 = l2 = J2c = 0
    else:
        m2, l2 = device.internal.mass, device.internal.l_cm
        J2c = device.internal.inertia - m2 * l2**2

    X, Y = x, -zeta * x**2 / 2  # tip path
    Xc, Yc = X + l2 * sp.sin(ph), Y - l2 * sp.cos(ph)  # CoM of m2

    def sq(expr):
        return sp.diff(expr, t) ** 2

    T = (sp.Rational(1, 2) * Mb * sp.diff(x, t) ** 2
         + sp.Rational(1, 2) * m * (sq(X) + sq(Y))
         + sp.Rational(1, 2) * m2 * (sq(Xc) + sq(Yc))
         + sp.Rational(1, 2) * J2c * sp.diff(ph, t) ** 2
         + sp.Rational(1, 2) * J1 * sp.diff(th, t) ** 2)
    V = (sp.Rational(1, 2) * kb * x**2
         + g_t * (m * Y + m2 * Yc - m1l1 * sp.cos(th) - sp.Rational(1, 2) * sw * x**2)
         + a_h * (Gb * x + m * X + m2 * Xc + m1l1 * sp.sin(th)))
    L = T - V

    coords = [th, x] + ([ph] if internal == "free" else [])
    Q = {th: -device.c_striker * sp.diff(th, t) + d1 * sp.cos(th) * P,
         x: -device.c_beam * sp.diff(x, t) + b.coupling * v - P}
    if internal == "free":
        Q[ph] = -device.c_internal * sp.diff(ph, t)

    eqs = [sp.diff(sp.diff(L, sp.diff(q, t)), t) - sp.diff(L, q) - Q[q] for q in coords]
    acc = [sp.diff(q, t, 2) for q in coords]
    sol = sp.solve(eqs, acc, dict=True)[0]

    # Replace derivatives by plain symbols for lambdification.
    qs = sp.symbols(f"q0:{len(coords)}")
    qds = sp.symbols(f"qd0:{len(coords)}")
    subs = {}
    for q, qs_, qd_ in zip(coords, qs, qds, strict=True):
        subs[sp.diff(q, t)] = qd_
        subs[q] = qs_
    exprs = [sp.simplify(sol[a].subs(subs)) for a in acc]
    return sp.lambdify((qs, qds, v, P, a_h, a_v), exprs, "numpy")


@pytest.mark.parametrize("internal", ["free", "frozen", "none"])
@pytest.mark.parametrize("tilt", [0.0, 0.4])
def test_accelerations_match_lagrangian(device, internal, tilt):
    rng = np.random.default_rng(12345)
    f = symbolic_accelerations(device, internal, tilt)
    nd = 3 if internal == "free" else 2
    for _ in range(25):
        a_h, a_v = rng.normal(0, 2.0, size=2)
        model = Model(device, ConstantExcitation(a_h, a_v), tilt=tilt, internal=internal)
        q = rng.normal(0, [0.5, 5e-3, 0.8][:nd])
        qd = rng.normal(0, [3.0, 0.1, 4.0][:nd])
        v, P = rng.normal(0, 5.0), abs(rng.normal(0, 0.5))
        y = np.concatenate([q, qd, [v], np.zeros(4)])
        got = np.array(model.accelerations(0.0, y, P))[:nd]
        want = np.array(f(tuple(q), tuple(qd), v, P, a_h, a_v), dtype=float)
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12 * np.max(np.abs(want)))
