# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Finite-element receiver for checking the single-mode beam reduction.

Euler-Bernoulli beam (Hermite elements, consistent mass) clamped at the base,
standing upright and compressed by the tip load (m + m2) g and its self weight
(element-wise constant axial force in the geometric stiffness).  The tip
carries the lumped mass m, the pendulum m2 (free, frozen or absent) and the
contact point; the striker is the first coordinate.  Piezoelectric coupling
acts through the tip slope (full-length electrodes): theta . q = theta_0 w'(L).
Rayleigh damping reproduces zeta_b on the first two beam modes.
The output is a :class:`~slingshot.linear.LinearSystem`, so the closed-form
periodic-orbit theory applies unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .linear import LinearSystem, assemble_linear
from .model import InternalDOF
from .params import SHAPE_TIP_SLOPE, Device


def _element(EI: float, mb: float, N: float, le: float):
    """Hermite beam element: stiffness, consistent mass, geometric stiffness (N > 0 tension)."""
    L1, L2 = le, le * le
    k = EI / le**3 * np.array([[12, 6 * L1, -12, 6 * L1],
                               [6 * L1, 4 * L2, -6 * L1, 2 * L2],
                               [-12, -6 * L1, 12, -6 * L1],
                               [6 * L1, 2 * L2, -6 * L1, 4 * L2]])
    m = mb * le / 420 * np.array([[156, 22 * L1, 54, -13 * L1],
                                  [22 * L1, 4 * L2, 13 * L1, -3 * L2],
                                  [54, 13 * L1, 156, -22 * L1],
                                  [-13 * L1, -3 * L2, -22 * L1, 4 * L2]])
    kg = N / (30 * le) * np.array([[36, 3 * L1, -36, 3 * L1],
                                   [3 * L1, 4 * L2, -3 * L1, -L2],
                                   [-36, -3 * L1, 36, -3 * L1],
                                   [3 * L1, -L2, -3 * L1, 4 * L2]])
    return k, m, kg


def beam_matrices(device: Device, internal: InternalDOF, n_el: int, tilt: float = 0.0):
    """Clamped-free beam matrices (DOFs w_1, w'_1, ..., w_n, w'_n) incl. geometric stiffness."""
    b = device.beam
    L, EI, mb = b.length, b.EI, b.mass_per_length
    g = device.g_eff(tilt)
    tip_load = (device.tip_mass + (device.internal.mass if internal != "none" else 0.0)) * g
    le = L / n_el
    ndof = 2 * (n_el + 1)
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    for e in range(n_el):
        s_mid = (e + 0.5) * le
        N = -(tip_load + mb * g * (L - s_mid))  # compression
        ke, me, kge = _element(EI, mb, N, le)
        idx = slice(2 * e, 2 * e + 4)
        K[idx, idx] += ke + kge
        M[idx, idx] += me
    return K[2:, 2:], M[2:, 2:], le  # clamp the base node


def fe_linear_system(device: Device, internal: InternalDOF = "free", n_el: int = 16,
                     tilt: float = 0.0, n_modes: int | None = None,
                     zeta_2: float | None = None) -> tuple[LinearSystem, dict]:
    """FE receiver as a :class:`LinearSystem`.

    ``n_modes`` projects the beam DOFs on the first ``n_modes`` modes of the beam with
    its tip mass (Galerkin truncation); ``None`` keeps all DOFs.  ``n_modes=1``
    isolates the effect of the mode shape from that of the higher modes.
    ``zeta_2`` sets the damping ratio of the second beam mode (default: zeta_beam).
    """
    Kb, Mb, le = beam_matrices(device, internal, n_el, tilt)
    nb = Kb.shape[0]
    w_tip, s_tip = nb - 2, nb - 1
    # beam + tip mass (+ frozen m2) modes for Rayleigh damping
    Mt = Mb.copy()
    Mt[w_tip, w_tip] += device.tip_mass + (device.internal.mass if internal != "none" else 0.0)
    w2, V = eigh(Kb, Mt)
    w1b, w2b = np.sqrt(w2[:2])
    z1 = device.zeta_beam
    z2 = z1 if zeta_2 is None else zeta_2
    den = w2b**2 - w1b**2
    alpha = 2 * w1b * w2b * (z1 * w2b - z2 * w1b) / den
    beta = 2 * (z2 * w2b - z1 * w1b) / den
    Cb = alpha * Mt + beta * Kb
    # assemble: q = [theta, beam DOFs, (phi)]
    has_phi = internal == "free"
    nd = 1 + nb + (1 if has_phi else 0)
    M = np.zeros((nd, nd))
    K = np.zeros((nd, nd))
    C = np.zeros((nd, nd))
    st, ge = device.striker, device.g_eff(tilt)
    M[0, 0], K[0, 0], C[0, 0] = st.inertia, st.mass * ge * st.l_cm, device.c_striker
    sb = slice(1, 1 + nb)
    M[sb, sb], K[sb, sb], C[sb, sb] = Mt, Kb, Cb
    iw, isl = 1 + w_tip, 1 + s_tip
    s_h = np.zeros(nd)
    s_h[0] = st.mass * st.l_cm
    rigid = np.zeros(nb)
    rigid[0::2] = 1.0  # unit translation of every node
    s_h[sb] = Mt @ rigid
    if has_phi:
        ip = nd - 1
        m2, l2, J2 = device.internal.mass, device.internal.l_cm, device.internal.inertia
        M[iw, ip] = M[ip, iw] = m2 * l2
        M[ip, ip] = J2
        K[ip, ip] = m2 * l2 * ge
        C[ip, ip] = device.c_internal
        s_h[ip] = m2 * l2
    g = np.zeros(nd)
    g[0], g[iw] = -st.contact_arm, 1.0
    theta_vec = np.zeros(nd)
    theta_vec[isl] = device.beam.coupling / (SHAPE_TIP_SLOPE / device.beam.length)
    if n_modes is not None:
        T = np.zeros((nd, nd - nb + n_modes))
        T[0, 0] = 1.0
        T[sb, 1:1 + n_modes] = V[:, :n_modes]
        if has_phi:
            T[nd - 1, -1] = 1.0
        M, K, C = T.T @ M @ T, T.T @ K @ T, T.T @ C @ T
        s_h, g, theta_vec = T.T @ s_h, T.T @ g, T.T @ theta_vec
    lin = assemble_linear(M, K, C, s_h, g, theta_vec, device.beam.capacitance, device.load,
                          device.gap, device.restitution)
    info = {"beam_mode_f": (np.sqrt(w2[:3]) / (2 * np.pi)).tolist(),
            "tip_participation": [float(V[w_tip, j] ** 2 / (V[:, j] @ Mt @ V[:, j]))
                                  for j in range(3)],
            "rayleigh": (alpha, beta), "n_el": n_el}
    return lin, info
