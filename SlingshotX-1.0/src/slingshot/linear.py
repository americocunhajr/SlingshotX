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
circle.  Existence requires ``|D| sqrt(1 + K^2) >= |Delta0|``; equality is the
grazing boundary.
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
    """All period-one impacting orbits (0, 1 or 2) at the given forcing."""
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
        admissible = bool(np.all(interior <= tol))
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
            max_gap=float(np.max(interior)) if interior.size else float("nan"),
        ))
    return orbits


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
