# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Linearised dynamics and closed-form period-one impacting orbits.

Between impacts, and for small angles and tip deflections, the model reduces to
a linear time-invariant system driven harmonically by the base::

    zdot = A z + B_f a_h(t),     z = [q, qdot, v],   a_h = A_h cos(Omega t).

An impact with normal impulse J changes the state by ``z+ = z- - J b`` with
``b = [0, M^{-1} g, 0]`` and ``g = grad(delta) = (-d1, 1, 0)`` at rest, so the
relative velocity drops by ``J / m_eff`` with ``1/m_eff = g^T M^{-1} g``.

Period-one impacting orbit (one impact per forcing period T = 2 pi / Omega)
------------------------------------------------------------------------------
Write the state just before an impact at time t_i as the harmonic response
plus the memory of all earlier impulses::

    z- = Re[Z e^{i Omega t_i}] - J w,    w = (I - Phi)^{-1} Phi b,   Phi = e^{A T}.

The receiver/striker "impact admittances" are the projections of that memory on
the relative displacement and velocity, ``G = c_pos . w`` and ``H = c_vel . w``.
Newton's law gives ``J = (1+e) m_eff V_h / (1 + (1+e) m_eff H)`` with
``V_h = -Omega |D| sin(vartheta)``, and closing the gap gives::

    |D| (cos vartheta + K sin vartheta) = Delta0,
    K = (1+e) m_eff Omega G / (1 + (1+e) m_eff H),

with ``D = c_pos . Z = |D| e^{i chi}`` and ``vartheta = Omega t_i + chi``.  Hence
``vartheta = beta +- arccos(Delta0 / (|D| sqrt(1+K^2)))``, ``beta = atan2(K, 1)``.
A root is an orbit when ``J > 0`` (approach), it is admissible when the gap
stays open between impacts, and it is stable when the eigenvalues of the
monodromy ``S Phi`` (S: saltation matrix of the impact) lie inside the unit
circle.  Real roots require ``|D| sqrt(1 + K^2) >= |Delta0|``.  With
``j = J / J_env`` and ``r = Delta0 / |D|`` the two conditions combine into
``(r + K j)^2 + j^2 = 1``: the impulse is the height at which the line through
``(r, 0)`` with inverse slope ``K`` meets the unit circle.  For ``r < 1`` exactly
one root has ``J > 0``.  For ``r > 1`` two roots have ``J > 0`` when
``K <= -sqrt(r^2 - 1)``; they merge at ``1 + K^2 = r^2``, an algebraic fold
(saddle-node of the two branches, at which ``J = J_env |K| / r > 0``).
Grazing (``J = 0``) occurs only at ``r = 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

from .model import Model


@dataclass(frozen=True)
class LinearSystem:
    """Linearisation of a :class:`Model` about rest (upright, no excitation)."""

    A: np.ndarray
    B_f: np.ndarray  # forcing vector per unit horizontal base acceleration
    b: np.ndarray  # state jump per unit impulse (z+ = z- - J b)
    c_pos: np.ndarray  # delta + Delta0 = c_pos . z
    c_vel: np.ndarray  # deltadot = c_vel . z
    c_volt: np.ndarray  # v = c_volt . z
    mass: np.ndarray  # generalised mass matrix at rest
    m_eff: float
    gap: float
    restitution: float
    load: float
    s_h: np.ndarray  # grad S_h at rest (horizontal mass moments)
    ndof: int

    @property
    def n(self) -> int:
        return self.A.shape[0]


def assemble_linear(M: np.ndarray, K: np.ndarray, C: np.ndarray, s_h: np.ndarray,
                    g: np.ndarray, theta_vec: np.ndarray, Cp: float, R: float, gap: float,
                    restitution: float) -> LinearSystem:
    """State-space form of M qdd + C qd + K q - theta_vec v = -s_h a_h,
    C_p vd + v / R + theta_vec . qd = 0, with contact gradient g.

    The striker angle must be the first coordinate (used for striker energetics).
    """
    nd = M.shape[0]
    Minv = np.linalg.inv(M)
    n = 2 * nd + 1
    A = np.zeros((n, n))
    A[:nd, nd:2 * nd] = np.eye(nd)
    A[nd:2 * nd, :nd] = -Minv @ K
    A[nd:2 * nd, nd:2 * nd] = -Minv @ C
    A[nd:2 * nd, 2 * nd] = Minv @ theta_vec
    A[2 * nd, nd:2 * nd] = -theta_vec / Cp
    A[2 * nd, 2 * nd] = -1.0 / (R * Cp)
    B_f = np.zeros(n)
    B_f[nd:2 * nd] = -Minv @ s_h
    b = np.zeros(n)
    b[nd:2 * nd] = Minv @ g
    c_pos = np.zeros(n)
    c_pos[:nd] = g
    c_vel = np.zeros(n)
    c_vel[nd:2 * nd] = g
    c_volt = np.zeros(n)
    c_volt[2 * nd] = 1.0
    m_eff = 1.0 / float(g @ Minv @ g)
    return LinearSystem(A=A, B_f=B_f, b=b, c_pos=c_pos, c_vel=c_vel, c_volt=c_volt, mass=M,
                        m_eff=m_eff, gap=gap, restitution=restitution, load=R, s_h=s_h, ndof=nd)


def linearize(model: Model) -> LinearSystem:
    """Linearisation of the single-mode model about rest."""
    nd = model.ndof
    g_eff = model.g_eff
    if nd == 3:
        M = np.array([[model.J1, 0.0, 0.0],
                      [0.0, model.Mxx0, model.m2l2],
                      [0.0, model.m2l2, model.J2]])
        K = np.diag([model.m1l1 * g_eff, model.k_short, model.m2l2 * g_eff])
        C = np.diag([model.c1, model.cb, model.c2])
        s_h = np.array([model.m1l1, model.Gx, model.m2l2])
        g = np.array([-model.d1, 1.0, 0.0])
    else:
        M = np.diag([model.J1, model.Mxx0])
        K = np.diag([model.m1l1 * g_eff, model.k_short])
        C = np.diag([model.c1, model.cb])
        s_h = np.array([model.m1l1, model.Gx])
        g = np.array([-model.d1, 1.0])
    theta_vec = np.zeros(nd)
    theta_vec[1] = model.theta_p
    return assemble_linear(M, K, C, s_h, g, theta_vec, model.Cp, model.R, model.gap0,
                           model.restitution)


@dataclass
class PeriodOneOrbit:
    """Closed-form period-one impacting orbit of the linearised system."""

    omega: float
    amplitude: float
    t_impact: float  # impact time within [0, T)
    impulse: float
    approach_speed: float  # deltadot^- > 0
    z_minus: np.ndarray
    z_plus: np.ndarray
    admissible: bool  # gap open between impacts
    multipliers: np.ndarray  # Floquet multipliers of the impact map
    power_load: float  # mean power in R [W]
    power_input_striker: float
    power_input_receiver: float
    delivered: float  # receiver kinetic-energy gain per impact
    striker_loss: float  # striker kinetic-energy loss per impact
    impact_loss: float
    striker_ke_minus: float
    admittance_G: float
    admittance_H: float
    max_gap: float = field(default=float("nan"))  # max of delta between impacts

    @property
    def stable(self) -> bool:
        return bool(np.max(np.abs(self.multipliers)) < 1.0)

    @property
    def period(self) -> float:
        return 2.0 * math.pi / self.omega

    @property
    def valid(self) -> bool:
        return self.admissible and self.stable


def harmonic_response(lin: LinearSystem, amplitude: float, omega: float) -> np.ndarray:
    """Complex amplitude Z of the steady response to a_h = amplitude cos(omega t)."""
    n = lin.n
    return np.linalg.solve(1j * omega * np.eye(n) - lin.A, lin.B_f * amplitude)


def period_one_orbits(lin: LinearSystem, amplitude: float, omega: float,
                      n_check: int = 4000) -> list[PeriodOneOrbit]:
    """All period-one impacting orbits (0, 1 or 2) at the given forcing.

    Orbits are returned in the order of the sign in ``vartheta = beta +- acos``;
    use :func:`impulse_structure` to label the upper (``j+``) and lower (``j-``)
    branches.  Admissibility is decided on a uniform grid of ``n_check`` points
    and, near every grid maximum of the gap, by bounded maximisation of the
    analytical gap function (see :func:`_refine_gap_max`).
    """
    T = 2.0 * math.pi / omega
    n = lin.n
    Phi = expm(lin.A * T)
    w = np.linalg.solve(np.eye(n) - Phi, Phi @ lin.b)
    G = float(lin.c_pos @ w)
    H = float(lin.c_vel @ w)
    Z = harmonic_response(lin, amplitude, omega)
    Dc = complex(lin.c_pos @ Z)
    absD, chi = abs(Dc), math.atan2(Dc.imag, Dc.real)
    e, me = lin.restitution, lin.m_eff
    denom = 1.0 + (1.0 + e) * me * H
    K = (1.0 + e) * me * omega * G / denom
    beta = math.atan2(K, 1.0)
    amp = absD * math.sqrt(1.0 + K * K)
    if amp < abs(lin.gap) or amp == 0.0:
        return []
    rho = lin.gap / amp
    orbits = []
    E_dt = expm(lin.A * (T / n_check))
    R_jump = np.eye(n) - (1.0 + e) * me * np.outer(lin.b, lin.c_vel)
    for sgn in (1.0, -1.0):
        vartheta = beta + sgn * math.acos(max(-1.0, min(1.0, rho)))
        Vh = -omega * absD * math.sin(vartheta)
        J = (1.0 + e) * me * Vh / denom
        if J <= 0.0:
            continue
        t_i = ((vartheta - chi) / omega) % T
        z_h_i = np.real(Z * np.exp(1j * omega * t_i))
        z_minus = z_h_i - J * w
        z_plus = z_minus - J * lin.b
        # trajectory over one period, starting just after the impact
        z_free = z_plus - z_h_i
        taus = np.arange(n_check + 1) * (T / n_check)
        zs = np.empty((n_check + 1, n))
        for k in range(n_check + 1):
            zs[k] = np.real(Z * np.exp(1j * omega * (t_i + taus[k]))) + z_free
            z_free = E_dt @ z_free
        gaps = zs @ lin.c_pos - lin.gap
        interior = gaps[1:-1]
        tol = 1e-9 * max(absD, abs(lin.gap), 1e-12)
        gmax_refined = _refine_gap_max(lin, Z, omega, t_i, z_plus - z_h_i, taus, gaps)
        admissible = bool(np.all(interior <= tol)) and gmax_refined <= tol
        # stability: monodromy = saltation(at impact) @ Phi
        a_i = amplitude * math.cos(omega * t_i)
        f_minus = lin.A @ z_minus + lin.B_f * a_i
        f_plus = lin.A @ z_plus + lin.B_f * a_i
        nf = float(lin.c_pos @ f_minus)
        S = R_jump + np.outer(f_plus - R_jump @ f_minus, lin.c_pos) / nf
        mult = np.linalg.eigvals(S @ Phi)
        # energetics over the period
        nd = lin.ndof
        a_t = amplitude * np.cos(omega * (t_i + taus))
        v = zs[:, 2 * nd]
        qd = zs[:, nd:2 * nd]
        p_s = -a_t * lin.s_h[0] * qd[:, 0]
        p_r = -a_t * (qd[:, 1:] @ lin.s_h[1:])
        mean = _periodic_mean
        Mm = lin.mass
        qd_m, qd_p = z_minus[nd:2 * nd], z_plus[nd:2 * nd]
        ke_s_m = 0.5 * Mm[0, 0] * qd_m[0] ** 2
        ke_s_p = 0.5 * Mm[0, 0] * qd_p[0] ** 2
        ke_r_m = 0.5 * float(qd_m @ Mm @ qd_m) - ke_s_m
        ke_r_p = 0.5 * float(qd_p @ Mm @ qd_p) - ke_s_p
        dd = float(lin.c_vel @ z_minus)
        orbits.append(PeriodOneOrbit(
            omega=omega, amplitude=amplitude, t_impact=t_i, impulse=J, approach_speed=dd,
            z_minus=z_minus, z_plus=z_plus, admissible=admissible, multipliers=mult,
            power_load=mean(v * v) / lin.load, power_input_striker=mean(p_s),
            power_input_receiver=mean(p_r), delivered=ke_r_p - ke_r_m,
            striker_loss=ke_s_m - ke_s_p, impact_loss=0.5 * (1 - e * e) * me * dd * dd,
            striker_ke_minus=ke_s_m, admittance_G=G, admittance_H=H,
            max_gap=max(float(np.max(interior)), gmax_refined) if interior.size
            else float("nan"),
        ))
    return orbits


def _refine_gap_max(lin: LinearSystem, Z: np.ndarray, omega: float, t_i: float,
                    z_free0: np.ndarray, taus: np.ndarray, gaps: np.ndarray) -> float:
    """Largest interior value of the analytical gap function between impacts.

    The gap ``c_pos . z(t_i + tau) - Delta0`` is a sum of a harmonic and damped
    exponentials.  Every interior local maximum of its grid samples (and the
    samples next to the end points, where a narrow excursion could hide) is
    refined by bounded scalar maximisation of the exact expression.
    """
    from scipy.optimize import minimize_scalar

    def gap(tau: float) -> float:
        z = np.real(Z * np.exp(1j * omega * (t_i + tau))) + expm(lin.A * tau) @ z_free0
        return float(lin.c_pos @ z - lin.gap)

    n = taus.size
    cand = [k for k in range(1, n - 1) if gaps[k] >= gaps[k - 1] and gaps[k] >= gaps[k + 1]]
    cand += [1, n - 2]
    best = -np.inf
    for k in sorted(set(cand)):
        lo, hi = taus[max(k - 1, 0)], taus[min(k + 1, n - 1)]
        lo = max(lo, 1e-9 * taus[-1])
        hi = min(hi, taus[-1] * (1.0 - 1e-9))
        if hi <= lo:
            continue
        res = minimize_scalar(lambda t: -gap(t), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-12 * taus[-1]})
        best = max(best, -float(res.fun), gaps[k])
    return float(best)


def _periodic_mean(values: np.ndarray) -> float:
    """Trapezoidal mean over a closed period sampled at n+1 equispaced points."""
    return float((0.5 * values[0] + values[1:-1].sum() + 0.5 * values[-1]) / (values.size - 1))


def best_valid_orbit(lin: LinearSystem, amplitude: float, omega: float) -> PeriodOneOrbit | None:
    """The admissible, stable period-one orbit, if exactly one exists; else the first valid."""
    valid = [o for o in period_one_orbits(lin, amplitude, omega) if o.valid]
    return valid[0] if valid else None


# --------------------------------------------------------------------------- #
# Single-impact results (exact, any receiver velocity)
# --------------------------------------------------------------------------- #
def capture_bound(mu: float, restitution: float) -> float:
    """Largest fraction of striker kinetic energy delivered in one impact.

    eta_max = (1 + e) / (2 + (1 - e) mu), mu = M1 / M2, maximised over the
    receiver's pre-impact velocity.  Equal to 1 for e = 1, whatever mu.
    """
    return (1.0 + restitution) / (2.0 + (1.0 - restitution) * mu)


def optimal_receiver_velocity_ratio(mu: float, restitution: float) -> float:
    """w*/u: receiver pre-impact velocity (in units of the striker's) that attains the bound."""
    c = (1.0 + restitution) * mu / (1.0 + mu)
    return (c - 1.0) / (c - 2.0)


def delivered_fraction(w_over_u: float, mu: float, restitution: float) -> float:
    """Delivered fraction for a given receiver/striker velocity ratio (u is the striker's)."""
    c = (1.0 + restitution) * mu / (1.0 + mu)  # (1+e) m_eff / M2
    r = w_over_u
    # Delta KE_R / (M1 u^2 / 2) = (2 / mu) [ c^2 (r - 1)^2 / 2 - c (r - 1) r ]
    return (2.0 / mu) * (0.5 * c * c * (r - 1.0) ** 2 - c * (r - 1.0) * r)


# --------------------------------------------------------------------------- #
# Undamped asymptotics: modal participation and impact resonances
# --------------------------------------------------------------------------- #
def undamped_modes(lin: LinearSystem) -> tuple[np.ndarray, np.ndarray]:
    """Natural frequencies omega_j and contact participations p_j of the undamped,
    short-circuit mechanical system; p_j = (g . phi_j)^2 / (phi_j^T M phi_j),
    so that sum_j p_j = 1 / m_eff.  With a finite load the piezo adds a
    frequency-dependent stiffness (between short and open circuit), which the
    exact damped theory includes and this asymptotic form does not."""
    from scipy.linalg import eigh

    nd = lin.ndof
    M = lin.mass
    K = -M @ lin.A[nd:2 * nd, :nd]
    K = 0.5 * (K + K.T)
    w2, V = eigh(K, M)
    g = lin.c_pos[:nd]
    p = np.array([(g @ V[:, j]) ** 2 / (V[:, j] @ M @ V[:, j]) for j in range(nd)])
    return np.sqrt(w2), p


def impact_compliance_undamped(lin: LinearSystem, omega: float) -> float:
    """G0(Omega) = sum_j p_j cot(pi omega_j / Omega) / (2 omega_j).

    Relative displacement at an impact produced by the memory of a periodic
    train of unit impulses (period 2 pi / Omega) in the undamped system.  In
    that limit H = -1/(2 m_eff) exactly, so the denominator of the impulse is
    (1 - e)/2 and K = (1+e)/(1-e) * 2 m_eff Omega G0.
    """
    w, p = undamped_modes(lin)
    return float(np.sum(p / (2.0 * w) / np.tan(math.pi * w / omega)))


def impact_resonances(lin: LinearSystem, f_min: float, f_max: float, n: int = 20001
                      ) -> np.ndarray:
    """Forcing frequencies [Hz] where G0 vanishes (zeros between its poles)."""
    from scipy.optimize import brentq

    fs = np.linspace(f_min, f_max, n)
    vals = np.array([impact_compliance_undamped(lin, 2 * math.pi * f) for f in fs])
    w, _ = undamped_modes(lin)
    roots = []
    for i in range(n - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            # exclude sign changes across poles (omega_j / Omega integer)
            pole = any(abs(wj / (2 * math.pi * fs[i]) - round(wj / (2 * math.pi * fs[i]))) < 1e-3
                       or np.floor(wj / (2 * math.pi * fs[i]))
                       != np.floor(wj / (2 * math.pi * fs[i + 1])) for wj in w)
            if not pole:
                roots.append(brentq(lambda f: impact_compliance_undamped(lin, 2 * math.pi * f),
                                    fs[i], fs[i + 1], xtol=1e-12))
    return np.array(roots)


# --------------------------------------------------------------------------- #
# General periodic impacting orbits: n impacts per period m T
# --------------------------------------------------------------------------- #
@dataclass
class PeriodicOrbit:
    """Semi-analytical periodic orbit with n impacts in a period m T."""

    omega: float
    amplitude: float
    m: int
    times: np.ndarray  # impact times in [0, m T)
    impulses: np.ndarray
    converged: bool
    admissible: bool
    multipliers: np.ndarray
    power_load: float
    residual: float
    max_gap: float

    @property
    def n(self) -> int:
        return self.times.size

    @property
    def stable(self) -> bool:
        return bool(np.max(np.abs(self.multipliers)) < 1.0)

    @property
    def valid(self) -> bool:
        positive = bool(np.all(self.impulses > 0))
        return self.converged and self.admissible and self.stable and positive


def _memory_vectors(lin: LinearSystem, times: np.ndarray, P: float, inv_IE: np.ndarray):
    """w_kl = sum over earlier impulses of type l of e^{A tau} b, for every pair (k, l)."""
    n = times.size
    W = np.empty((n, n, lin.n))
    for k in range(n):
        for j in range(n):
            tau0 = times[k] - times[j]
            if tau0 <= 0.0:
                tau0 += P
            W[k, j] = expm(lin.A * tau0) @ (inv_IE @ lin.b)
    return W


def periodic_orbit(lin: LinearSystem, amplitude: float, omega: float, m: int,
                   t_guess: np.ndarray, n_check: int = 400) -> PeriodicOrbit:
    """Periodic orbit with impacts at unknown times (seeded by ``t_guess``) in period m T.

    For given times the impulses follow linearly from Newton's law, including
    the memory of every impulse of the orbit; the gap-closure conditions are
    then solved for the times by Powell's hybrid method.
    """
    from scipy.optimize import root

    T = 2.0 * math.pi / omega
    P = m * T
    n_st = lin.n
    E_P = expm(lin.A * P)
    inv_IE = np.linalg.inv(np.eye(n_st) - E_P)
    Z = harmonic_response(lin, amplitude, omega)
    e, me = lin.restitution, lin.m_eff
    cp, cv = lin.c_pos, lin.c_vel

    def solve_impulses(times):
        W = _memory_vectors(lin, times, P, inv_IE)
        H = W @ cv
        G = W @ cp
        ph = np.exp(1j * omega * times)
        V = np.real((cv @ Z) * ph)
        D = np.real((cp @ Z) * ph)
        J = np.linalg.solve(np.eye(times.size) / ((1 + e) * me) + H, V)
        return J, G, D, W

    def residual(times):
        times = np.sort(np.mod(times, P))
        J, G, D, _ = solve_impulses(times)
        return D - G @ J - lin.gap

    sol = root(residual, np.sort(np.mod(np.asarray(t_guess, float), P)), method="hybr",
               options={"xtol": 1e-13})
    times = np.sort(np.mod(sol.x, P))
    J, G, D, W = solve_impulses(times)
    res = float(np.max(np.abs(D - G @ J - lin.gap)))
    n = times.size
    z_minus = [np.real(Z * np.exp(1j * omega * times[k])) - W[k].T @ J for k in range(n)]
    z_plus = [z_minus[k] - J[k] * lin.b for k in range(n)]
    # trajectory, admissibility, power, monodromy
    R = np.eye(n_st) - (1 + e) * me * np.outer(lin.b, cv)
    Mono = np.eye(n_st)
    gaps_max, v2_int = -np.inf, 0.0
    for k in range(n):
        t0 = times[k]
        t1 = times[(k + 1) % n] + (P if k == n - 1 else 0.0)
        dt = t1 - t0
        taus = np.linspace(0.0, dt, n_check + 1)
        E = expm(lin.A * (dt / n_check))
        zf = z_plus[k] - np.real(Z * np.exp(1j * omega * t0))
        vals = np.empty(n_check + 1)
        gap_vals = np.empty(n_check + 1)
        for i, tau in enumerate(taus):
            z = np.real(Z * np.exp(1j * omega * (t0 + tau))) + zf
            vals[i] = (lin.c_volt @ z) ** 2
            gap_vals[i] = cp @ z - lin.gap
            zf = E @ zf
        gaps_max = max(gaps_max, float(np.max(gap_vals[1:-1])))
        v2_int += _periodic_mean(vals) * dt
        # saltation at the impact ending this interval
        kk = (k + 1) % n
        a_i = amplitude * math.cos(omega * times[kk])
        f_m = lin.A @ z_minus[kk] + lin.B_f * a_i
        f_p = lin.A @ z_plus[kk] + lin.B_f * a_i
        S = R + np.outer(f_p - R @ f_m, cp) / float(cp @ f_m)
        Mono = S @ expm(lin.A * dt) @ Mono
    tol = 1e-9 * max(abs(lin.gap), 1e-6)
    return PeriodicOrbit(omega=omega, amplitude=amplitude, m=m, times=times, impulses=J,
                         converged=bool(sol.success and res < 1e-10), admissible=gaps_max <= tol,
                         multipliers=np.linalg.eigvals(Mono), power_load=v2_int / P / lin.load,
                         residual=res, max_gap=gaps_max)


def loaded_modes(lin: LinearSystem, model: Model, iterations: int = 50
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Modes with the resistive load's frequency-dependent stiffness on the x DOF.

    At frequency w the piezo-RC branch adds Delta k(w) = (theta^2/C_p)(w R C_p)^2 /
    (1 + (w R C_p)^2) to the beam stiffness (its real part; the imaginary part is
    the electrical damping).  Each mode is found self-consistently, starting
    from the short-circuit mode of the same index.
    """
    from scipy.linalg import eigh

    nd = lin.ndof
    M = lin.mass
    K0 = -M @ lin.A[nd:2 * nd, :nd]
    K0 = 0.5 * (K0 + K0.T)
    g = lin.c_pos[:nd]
    tau = model.R * model.Cp
    k_oc = model.theta_p ** 2 / model.Cp
    w0, _ = undamped_modes(lin)
    ws, ps = [], []
    for j in range(nd):
        w = w0[j]
        for _ in range(iterations):
            K = K0.copy()
            K[1, 1] += k_oc * (w * tau) ** 2 / (1.0 + (w * tau) ** 2)
            w2, V = eigh(K, M)
            w_new = float(np.sqrt(w2[j]))
            if abs(w_new - w) < 1e-12 * w:
                w = w_new
                break
            w = w_new
        ws.append(w)
        ps.append((g @ V[:, j]) ** 2 / (V[:, j] @ M @ V[:, j]))
    return np.array(ws), np.array(ps)


def impact_compliance_loaded(lin: LinearSystem, model: Model, omega: float) -> float:
    w, p = loaded_modes(lin, model)
    return float(np.sum(p / (2.0 * w) / np.tan(math.pi * w / omega)))


# --------------------------------------------------------------------------- #
# Structure of the period-one impulse: branches, folds, restitution elasticity
# --------------------------------------------------------------------------- #
def memory(lin: LinearSystem, omega: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """One-period transition matrix, memory vector and the scalars G, H.

    ``w = (I - Phi)^{-1} Phi b`` is the state that a T-periodic train of unit
    impulses leaves just before the next impulse; ``G = c_pos . w`` and
    ``H = c_vel . w`` are its contact displacement and velocity.
    """
    T = 2.0 * math.pi / omega
    Phi = expm(lin.A * T)
    w = np.linalg.solve(np.eye(lin.n) - Phi, Phi @ lin.b)
    return Phi, w, float(lin.c_pos @ w), float(lin.c_vel @ w)


def restitution_factor(Lam: float, restitution: float) -> float:
    """b(e) = Lambda + (1 - e) / (2 (1 + e)); J_env and K are both proportional to 1/b."""
    return Lam + 0.5 * (1.0 - restitution) / (1.0 + restitution)


def resonance_factor(K: float, r: float, branch: int = 1) -> float:
    """Phi_pm(K; r) = (-K r +- sqrt(1 + K^2 - r^2)) / (1 + K^2); NaN if no real root."""
    disc = 1.0 + K * K - r * r
    if disc < 0.0:
        return float("nan")
    return (-K * r + branch * math.sqrt(disc)) / (1.0 + K * K)


def restitution_elasticity(K: float, r: float, branch: int = 1) -> float:
    """d ln J / d ln(1/b) = +-Phi_pm / sqrt(1 + K^2 - r^2) for the branch J_pm.

    Since J depends on e only through b(e), and db/de = -1/(1+e)^2,
    ``d ln J / de = elasticity / ((1 + e)^2 b)``.  Equal to 1 at K = 0 and at the
    saturation point K = -r, of order (1 -+ r)/K^2 for |K| >> 1, and singular at
    the fold 1 + K^2 = r^2 (upper branch: +inf, lower branch: -inf).
    """
    disc = 1.0 + K * K - r * r
    if disc <= 0.0:
        return float("nan")
    return branch * resonance_factor(K, r, branch) / math.sqrt(disc)


@dataclass
class ImpulseStructure:
    """Dimensionless description of the period-one impulse at one frequency."""

    omega: float
    G: float
    H: float
    Lam: float
    b: float
    K: float
    D: float  # |D|, forced contact amplitude
    r: float  # Delta0 / |D|
    J_env: float
    j_upper: float  # Phi_+ (NaN if no real root)
    j_lower: float  # Phi_- (NaN if no real root)
    regime: str  # 'unique' (r<1), 'two' (r>1, both J>0), 'none', 'grazing' (r=1)

    @property
    def fold_distance(self) -> float:
        """1 + K^2 - r^2: the discriminant; zero at an algebraic fold."""
        return 1.0 + self.K ** 2 - self.r ** 2


def impulse_structure(lin: LinearSystem, amplitude: float, omega: float) -> ImpulseStructure:
    """K, r, Lambda, J_env and both algebraic impulse branches j_pm = J_pm / J_env."""
    _, _, G, H = memory(lin, omega)
    e, me = lin.restitution, lin.m_eff
    Lam = 0.5 + me * H
    b = restitution_factor(Lam, e)
    K = me * omega * G / b
    D = abs(complex(lin.c_pos @ harmonic_response(lin, amplitude, omega)))
    r = abs(lin.gap) / D if D > 0 else float("inf")
    J_env = me * omega * D / b
    ju, jl = resonance_factor(K, r, 1), resonance_factor(K, r, -1)
    if abs(r - 1.0) < 1e-12:
        regime = "grazing"
    elif r < 1.0:
        regime = "unique"
    elif not math.isnan(jl) and jl > 0.0:
        regime = "two"
    else:
        regime = "none"
    return ImpulseStructure(omega=omega, G=G, H=H, Lam=Lam, b=b, K=K, D=D, r=r, J_env=J_env,
                            j_upper=ju, j_lower=jl, regime=regime)


def primary_resonance_impulse(lin: LinearSystem, amplitude: float) -> tuple[np.ndarray,
                                                                          np.ndarray]:
    """Limit of the impulse at a primary resonance Omega = omega_j of a lightly damped mode.

    There the forced contact amplitude and the velocity memory both diverge as
    1/zeta_j, and ``J_env -> pi |f_j| / (omega_j |g . phi_j|)`` with
    ``f_j = (phi_j . s) A`` the modal forcing: each impact removes the modal
    momentum that the resonant forcing injects in one period, independently of
    e, damping and gap.  Returns (omega_j, J_res_j) for the short-circuit modes.
    """
    from scipy.linalg import eigh

    nd = lin.ndof
    M = lin.mass
    Kmat = -M @ lin.A[nd:2 * nd, :nd]
    Kmat = 0.5 * (Kmat + Kmat.T)
    w2, V = eigh(Kmat, M)
    g = lin.c_pos[:nd]
    out = []
    for j in range(nd):
        phi = V[:, j] / math.sqrt(V[:, j] @ M @ V[:, j])
        f = (phi @ lin.s_h) * amplitude
        out.append(math.pi * abs(f) / (math.sqrt(w2[j]) * abs(g @ phi)))
    return np.sqrt(w2), np.array(out)


# --------------------------------------------------------------------------- #
# Energy transfer and harvested power along a period-one orbit
# --------------------------------------------------------------------------- #
def receiver_impact_mass(lin: LinearSystem) -> float:
    """M2 = 1 / (M_R^{-1})_xx at rest (receiver block = all coordinates but the striker)."""
    MR = lin.mass[1:, 1:]
    return 1.0 / float(np.linalg.inv(MR)[0, 0])


def energy_decomposition(lin: LinearSystem, orbit: PeriodOneOrbit) -> dict[str, float]:
    """Receiver energy gain per impact, split into forced and impulse-train parts.

    With w the receiver contact velocity (along +x), w^- = w_f(t_i) - J H_r and
    ``Delta E_r = -J w^- + J^2/(2 M2) = -J w_f(t_i) + J^2 Lambda_r / M2``,
    ``Lambda_r = 1/2 + M2 H_r >= 0`` (passivity of the receiver alone).
    """
    nd = lin.ndof
    _, w, _, _ = memory(lin, orbit.omega)
    Z = harmonic_response(lin, orbit.amplitude, orbit.omega)
    iw = nd + 1  # velocity of x
    w_f = float(np.real(Z[iw] * np.exp(1j * orbit.omega * orbit.t_impact)))
    H_r = float(w[iw])
    M2 = receiver_impact_mass(lin)
    J = orbit.impulse
    Lam_r = 0.5 + M2 * H_r
    dE = -J * w_f + J * J * Lam_r / M2
    return {"w_f": w_f, "H_r": H_r, "M2": M2, "Lambda_r": Lam_r, "dE_r": dE,
            "dE_forced": -J * w_f, "dE_train": J * J * Lam_r / M2,
            "dE_r_direct": orbit.delivered}


def power_decomposition(lin: LinearSystem, orbit: PeriodOneOrbit, n: int = 4000
                        ) -> dict[str, float]:
    """Exact split of the mean load power, P = P_f - 2 J B + J^2 C.

    v(t_i + tau) = v_f(t_i + tau) - J u(tau), u(tau) = c_volt . e^{A tau} (I - Phi)^{-1} b,
    so ``P_f = <v_f^2>/R`` (impact-free power), ``B = <v_f u>/R`` (interference of
    the forced and impact-induced voltages, which depends on the impact phase)
    and ``C = <u^2>/R >= 0`` (power of a unit periodic impulse train).
    """
    T = 2.0 * math.pi / orbit.omega
    Phi = expm(lin.A * T)
    u0 = np.linalg.solve(np.eye(lin.n) - Phi, lin.b)
    E_dt = expm(lin.A * (T / n))
    Z = harmonic_response(lin, orbit.amplitude, orbit.omega)
    taus = np.arange(n + 1) * (T / n)
    vf = np.real(Z[-1] * np.exp(1j * orbit.omega * (orbit.t_impact + taus)))
    u = np.empty(n + 1)
    z = u0.copy()
    for k in range(n + 1):
        u[k] = z[-1]
        z = E_dt @ z
    R = lin.load
    Pf = _periodic_mean(vf * vf) / R
    B = _periodic_mean(vf * u) / R
    C = _periodic_mean(u * u) / R
    J = orbit.impulse
    return {"P_f": Pf, "B": B, "C": C, "P": Pf - 2 * J * B + J * J * C,
            "P_direct": orbit.power_load}

def impulse_power_coefficient(lin: LinearSystem, omega: float, n: int = 4000) -> float:
    """C = <u^2>/R: mean load power of a unit periodic impulse train (no base forcing).

    u(tau) = c_volt . e^{A tau} (I - Phi)^{-1} b is the load voltage, 0 < tau < T, of the
    periodic response to unit impulses along -M^{-1} g (Letter Eq. 6).
    """
    T = 2.0 * math.pi / omega
    Phi = expm(lin.A * T)
    z = np.linalg.solve(np.eye(lin.n) - Phi, lin.b)
    E_dt = expm(lin.A * (T / n))
    u = np.empty(n + 1)
    for k in range(n + 1):
        u[k] = z[-1]
        z = E_dt @ z
    return _periodic_mean(u * u) / lin.load


def conversion_factor(lin: LinearSystem, omega: float, n: int = 4000) -> dict[str, float]:
    """Electrical share of the energy that a periodic impulse train deposits in the receiver.

    Driven by impulses J alone, the receiver absorbs ``J^2 Lambda_r / M2`` per period
    (Proposition S2 applied to the receiver) and dissipates it in its mechanical damping
    and in the load, which receives ``J^2 C T``.  Hence
    ``eta_imp = M2 T C / Lambda_r`` lies in [0, 1], with eta_imp = 1 when the receiver
    has no mechanical damping.  Requires the striker and receiver to interact only
    through the contact (block-diagonal M, C, K).
    """
    nd = lin.ndof
    T = 2.0 * math.pi / omega
    _, w, _, _ = memory(lin, omega)
    M2 = receiver_impact_mass(lin)
    Lam_r = 0.5 + M2 * float(w[nd + 1])
    C = impulse_power_coefficient(lin, omega, n)
    return {"C": C, "Lambda_r": Lam_r, "M2": M2, "T": T,
            "absorbed_per_J2": Lam_r / M2, "eta_imp": M2 * T * C / Lam_r}
