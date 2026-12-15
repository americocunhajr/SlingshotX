# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Equations of motion, energy ledger and impact law.

Generalised coordinates (frame-relative)
----------------------------------------
theta : striker (hammer) angle, positive when the striker moves along +x
x     : beam tip deflection = receiver displacement, positive towards the striker
phi   : angle of the internal pendulum m2 from the downward vertical

State vector
------------
``y = [q, qdot, v, ledger]`` with ``q = (theta, x, phi)`` for the ``"free"``
variant and ``q = (theta, x)`` for ``"frozen"`` (phi locked at 0, m2 rigidly
attached) and ``"none"`` (m2 removed).  The trailing ledger holds running
integrals that close the energy balance of each subsystem exactly
(order given by ``LEDGER``):

* ``W_s, W_r``    work of the base (inertial) forces on striker / receiver,
* ``D_s, D_r``    viscous dissipation in striker / receiver (beam + m2 pivot),
* ``D_e``         energy dissipated in the load R (the harvested energy),
* ``Wc_s, Wc_r``  work of persistent-contact forces on striker / receiver (their
  sum vanishes for an ideal constraint; non-zero only through Baumgarte
  stabilisation).

Kinematics and Lagrangian
-------------------------
The upright beam is a single Ritz mode; its tip moves on ``(x, -zeta x^2 / 2)``
with ``zeta = 6 / (5 L_b)`` (axial shortening).  Point masses at the tip (pad and
m2's pivot) follow this path exactly; the beam's own vertical inertia and its
curvature nonlinearity are O((x/L_b)^2) relative corrections and are neglected.
With ``m_t = m + m2`` and rho-weighted inertia ``J2`` of m2 about its pivot::

    T = 1/2 J1 thd^2 + 1/2 Mxx xd^2 + Mxp xd phd + 1/2 J2 phd^2
    Mxx = M + m2 + m_t zeta^2 x^2,   Mxp = m2 l2 (cos phi - zeta x sin phi)
    V0  = 1/2 k_b x^2 + g_eff S_v(q),
    S_v = -m1 l1 cos theta - 1/2 (zeta m_t + 3/8 m_b) x^2 - m2 l2 cos phi
    S_h = m1 l1 sin theta + (Gamma_b + m + m2) x + m2 l2 sin phi

Base accelerations act as generalised forces ``-a_h grad S_h - a_v grad S_v``.
Keeping the exact kinetic energy of the tip masses keeps the mass matrix
positive definite for every state.  The terms ``-zeta x (N2 - m2 g)`` that this
Lagrangian produces in the x equation are the axial-load (parametric) coupling
between m2 and the beam; they are what makes the near-buckling amplification
``1 / (1 - lambda_g)`` appear.

Electrical branch: ``C_p vdot + v / R + theta_p xdot = 0`` and the piezoelectric
force ``theta_p v`` on the x equation.

Contact
-------
Gap ``delta = x - d1 sin(theta) - Delta0`` (contact when ``delta = 0``, approach
when ``deltadot > 0``).  The pad is a vertical frictionless plane; the contact
normal is horizontal.  Impacts follow Newton's law ``deltadot+ = -e deltadot-``
with the impulse along ``M^{-1} grad(delta)``, so the effective mass is
``m_eff = 1 / (grad(delta)^T M^{-1} grad(delta))``.  Persistent contact is a
unilateral constraint with Lagrange multiplier ``P >= 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .excitation import BaseExcitation
from .params import Device

InternalDOF = Literal["free", "frozen", "none"]
LEDGER = ("W_s", "W_r", "D_s", "D_r", "D_e", "Wc_s", "Wc_r")
N_LEDGER = len(LEDGER)


@dataclass(frozen=True)
class ImpactInfo:
    """Quantities evaluated at one impact (minus = before, plus = after)."""

    gap_rate_minus: float  # deltadot^- (> 0: approaching)
    impulse: float  # magnitude of the normal impulse [N s]
    effective_mass: float  # m_eff [kg]
    striker_mass: float  # M1(theta_c) = J1 / (d1 cos theta_c)^2
    receiver_mass: float  # M2(x_c, phi_c) = 1 / (M_R^{-1})_xx
    ke_striker_minus: float
    ke_striker_plus: float
    ke_receiver_minus: float
    ke_receiver_plus: float
    energy_loss: float  # 1/2 (1 - e^2) m_eff (deltadot^-)^2
    restitution: float


class Model:
    """Equations of motion of the striker / gravity-loaded piezo beam / pendulum system."""

    def __init__(self, device: Device, excitation: BaseExcitation, tilt: float = 0.0,
                 internal: InternalDOF = "free") -> None:
        if internal not in ("free", "frozen", "none"):
            raise ValueError("internal must be 'free', 'frozen' or 'none'")
        self.device = device
        self.excitation = excitation
        self.tilt = float(tilt)
        self.internal = internal
        d, b = device, device.beam

        self.g_eff = d.g_eff(tilt)
        # striker
        self.J1 = d.striker.inertia
        self.m1l1 = d.striker.mass * d.striker.l_cm
        self.d1 = d.striker.contact_arm
        self.c1 = d.c_striker
        self.tau1 = d.coulomb_striker
        self.eps_f = d.friction_velocity
        # receiver
        has_m2 = internal != "none"
        self.m2 = d.internal.mass if has_m2 else 0.0
        self.m2l2 = d.internal.mass * d.internal.l_cm if internal == "free" else 0.0
        self.J2 = d.internal.inertia if internal == "free" else 0.0
        self.c2 = d.c_internal if internal == "free" else 0.0
        self.tau2 = d.coulomb_internal if internal == "free" else 0.0
        self.M = d.receiver_mass
        self.m_t = d.tip_mass + self.m2
        self.zeta = b.shortening
        self.kb = b.k_bending
        self.sw = b.selfweight_coeff
        self.grav_coeff = self.zeta * self.m_t + self.sw  # k_g = g * grav_coeff
        self.Gx = b.forcing_mass + d.tip_mass + self.m2
        self.Mxx0 = self.M + self.m2
        self.mtz2 = self.m_t * self.zeta**2
        self.cb = d.c_beam
        # electrical
        self.theta_p = b.coupling
        self.Cp = b.capacitance
        self.R = d.load
        # contact
        self.gap0 = d.gap
        self.restitution = d.restitution

        self.ndof = 3 if internal == "free" else 2
        self.n_state = 2 * self.ndof + 1 + N_LEDGER
        self.i_v = 2 * self.ndof
        self.i_ledger = self.i_v + 1

        if self.k_short <= 0.0:
            raise ValueError("beam buckled at this tilt and internal configuration")

    # ------------------------------------------------------------------ #
    # bookkeeping
    # ------------------------------------------------------------------ #
    @property
    def k_short(self) -> float:
        return self.kb - self.g_eff * self.grav_coeff

    def state(self, theta: float = 0.0, x: float = 0.0, phi: float = 0.0, thetad: float = 0.0,
              xd: float = 0.0, phid: float = 0.0, v: float = 0.0) -> np.ndarray:
        """Assemble a state vector (ledger entries start at zero)."""
        if self.ndof == 3:
            core = [theta, x, phi, thetad, xd, phid, v]
        else:
            if phi != 0.0 or phid != 0.0:
                raise ValueError(f"phi is not a coordinate of the '{self.internal}' variant")
            core = [theta, x, thetad, xd, v]
        return np.array(core + [0.0] * N_LEDGER, dtype=float)

    def unpack(self, y: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
        """Return (theta, x, phi, thetad, xd, phid, v); phi = phid = 0 without m2 freedom."""
        if self.ndof == 3:
            return y[0], y[1], y[2], y[3], y[4], y[5], y[6]
        return y[0], y[1], 0.0, y[2], y[3], 0.0, y[4]

    def scales(self) -> np.ndarray:
        """Characteristic magnitude of each state component (used for atol)."""
        d = self.device
        w1 = d.omega_striker(0.0)
        length = self.d1
        # Voltage scale theta_p d1 / C_p; 1 V if the transducer is uncoupled.
        volt = self.theta_p * length / self.Cp if self.theta_p > 0.0 else 1.0
        energy = self.m1l1 * d.g
        q_s = [1.0, length] + ([1.0] if self.ndof == 3 else [])
        qd_s = [w1, length * w1] + ([w1] if self.ndof == 3 else [])
        return np.array(q_s + qd_s + [volt] + [energy] * N_LEDGER)

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    def accelerations(self, t: float, y: np.ndarray, contact_force: float = 0.0
                      ) -> tuple[float, float, float]:
        """Generalised accelerations (thetadd, xdd, phidd) for a contact force P >= 0.

        P pushes the receiver along -x and the striker along +x.
        """
        th, x, ph, thd, xd, phd, v = self.unpack(y)
        P = contact_force
        ah = self.excitation.horizontal(t)
        gt = self.g_eff + self.excitation.vertical(t)
        sth, cth = math.sin(th), math.cos(th)

        fr1 = self.tau1 * math.tanh(thd / self.eps_f) if self.tau1 else 0.0
        thdd = (-self.c1 * thd - fr1 - self.m1l1 * (gt * sth + ah * cth)
                + self.d1 * cth * P) / self.J1

        Mxx = self.Mxx0 + self.mtz2 * x * x
        Fx = (-self.mtz2 * x * xd * xd
              - (self.kb - gt * self.grav_coeff) * x
              - self.cb * xd + self.theta_p * v - ah * self.Gx - P)
        if self.ndof == 2:
            return thdd, Fx / Mxx, 0.0

        sph, cph = math.sin(ph), math.cos(ph)
        zx = self.zeta * x
        Mxp = self.m2l2 * (cph - zx * sph)
        Fx += self.m2l2 * (sph + zx * cph) * phd * phd
        fr2 = self.tau2 * math.tanh(phd / self.eps_f) if self.tau2 else 0.0
        Fp = (self.m2l2 * self.zeta * sph * xd * xd
              - self.m2l2 * (gt * sph + ah * cph) - self.c2 * phd - fr2)
        det = Mxx * self.J2 - Mxp * Mxp
        xdd = (self.J2 * Fx - Mxp * Fp) / det
        phdd = (Mxx * Fp - Mxp * Fx) / det
        return thdd, xdd, phdd

    def _rhs(self, t: float, y: np.ndarray, P: float) -> np.ndarray:
        th, x, ph, thd, xd, phd, v = self.unpack(y)
        thdd, xdd, phdd = self.accelerations(t, y, P)
        vd = -(v / self.R + self.theta_p * xd) / self.Cp
        ah = self.excitation.horizontal(t)
        av = self.excitation.vertical(t)
        sth, cth = math.sin(th), math.cos(th)
        sph, cph = math.sin(ph), math.cos(ph)
        p_s = -self.m1l1 * thd * (ah * cth + av * sth)
        p_r = (-ah * (self.Gx * xd + self.m2l2 * cph * phd)
               - av * (-self.grav_coeff * x * xd + self.m2l2 * sph * phd))
        d_s = self.c1 * thd * thd
        d_r = self.cb * xd * xd + self.c2 * phd * phd
        if self.tau1:
            d_s += self.tau1 * math.tanh(thd / self.eps_f) * thd
        if self.tau2:
            d_r += self.tau2 * math.tanh(phd / self.eps_f) * phd
        d_e = v * v / self.R
        wc_s = P * self.d1 * cth * thd
        wc_r = -P * xd
        if self.ndof == 3:
            return np.array([thd, xd, phd, thdd, xdd, phdd, vd, p_s, p_r, d_s, d_r, d_e,
                             wc_s, wc_r])
        return np.array([thd, xd, thdd, xdd, vd, p_s, p_r, d_s, d_r, d_e, wc_s, wc_r])

    def rhs_free(self, t: float, y: np.ndarray) -> np.ndarray:
        """Right-hand side in free flight (no contact force)."""
        return self._rhs(t, y, 0.0)

    def rhs_contact(self, t: float, y: np.ndarray, omega_c: float, xi_c: float = 1.0
                    ) -> np.ndarray:
        """Right-hand side in persistent contact, Baumgarte-stabilised constraint delta = 0."""
        P = self.contact_force(t, y, omega_c, xi_c)
        return self._rhs(t, y, P)

    # ------------------------------------------------------------------ #
    # contact geometry and impulsive dynamics
    # ------------------------------------------------------------------ #
    def gap(self, y: np.ndarray) -> float:
        """delta = x - d1 sin(theta) - Delta0  (> 0 means interpenetration)."""
        return y[1] - self.d1 * math.sin(y[0]) - self.gap0

    def gap_rate(self, y: np.ndarray) -> float:
        th, _, _, thd, xd, _, _ = self.unpack(y)
        return xd - self.d1 * math.cos(th) * thd

    def _normal_response(self, y: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Return (M^{-1} grad delta, 1/m_eff, M1, M2) at the current configuration."""
        th, x, ph = y[0], y[1], (y[2] if self.ndof == 3 else 0.0)
        cth = math.cos(th)
        u_th = -self.d1 * cth / self.J1
        Mxx = self.Mxx0 + self.mtz2 * x * x
        if self.ndof == 3:
            Mxp = self.m2l2 * (math.cos(ph) - self.zeta * x * math.sin(ph))
            det = Mxx * self.J2 - Mxp * Mxp
            u_x, u_ph = self.J2 / det, -Mxp / det
            u = np.array([u_th, u_x, u_ph])
        else:
            u_x = 1.0 / Mxx
            u = np.array([u_th, u_x])
        striker_term = (self.d1 * cth) ** 2 / self.J1
        inv_meff = striker_term + u_x
        M1 = math.inf if striker_term == 0.0 else 1.0 / striker_term
        return u, inv_meff, M1, 1.0 / u_x

    def kinetic_energies(self, y: np.ndarray) -> tuple[float, float]:
        """(striker kinetic energy, receiver kinetic energy)."""
        th, x, ph, thd, xd, phd, _ = self.unpack(y)
        ke_s = 0.5 * self.J1 * thd * thd
        Mxx = self.Mxx0 + self.mtz2 * x * x
        Mxp = self.m2l2 * (math.cos(ph) - self.zeta * x * math.sin(ph))
        ke_r = 0.5 * Mxx * xd * xd + Mxp * xd * phd + 0.5 * self.J2 * phd * phd
        return ke_s, ke_r

    def apply_impact(self, y: np.ndarray, restitution: float) -> tuple[np.ndarray, ImpactInfo]:
        """Newton impact: velocities jump so that deltadot+ = -e deltadot-."""
        nd = self.ndof
        u, inv_meff, M1, M2 = self._normal_response(y)
        dd_minus = self.gap_rate(y)
        impulse = (1.0 + restitution) * dd_minus / inv_meff
        ke_s0, ke_r0 = self.kinetic_energies(y)
        y_plus = y.copy()
        y_plus[nd:2 * nd] -= impulse * u
        ke_s1, ke_r1 = self.kinetic_energies(y_plus)
        info = ImpactInfo(
            gap_rate_minus=dd_minus, impulse=impulse, effective_mass=1.0 / inv_meff,
            striker_mass=M1, receiver_mass=M2,
            ke_striker_minus=ke_s0, ke_striker_plus=ke_s1,
            ke_receiver_minus=ke_r0, ke_receiver_plus=ke_r1,
            energy_loss=0.5 * (1.0 - restitution**2) * dd_minus**2 / inv_meff,
            restitution=restitution,
        )
        return y_plus, info

    def contact_force_free(self, t: float, y: np.ndarray) -> float:
        """Multiplier P that keeps deltaddot = 0 (no stabilisation); P < 0 means release."""
        _, inv_meff, _, _ = self._normal_response(y)
        return self.gap_acceleration_free(t, y) / inv_meff

    def contact_force(self, t: float, y: np.ndarray, omega_c: float, xi_c: float = 1.0) -> float:
        """Stabilised multiplier: deltaddot = -2 xi_c omega_c deltadot - omega_c^2 delta."""
        _, inv_meff, _, _ = self._normal_response(y)
        target = 2.0 * xi_c * omega_c * self.gap_rate(y) + omega_c**2 * self.gap(y)
        return (self.gap_acceleration_free(t, y) + target) / inv_meff

    def gap_acceleration_free(self, t: float, y: np.ndarray) -> float:
        """deltaddot without contact force (> 0: the bodies are pushed together)."""
        th, thd = y[0], y[self.ndof]
        thdd, xdd, _ = self.accelerations(t, y, 0.0)
        return xdd - self.d1 * math.cos(th) * thdd + self.d1 * math.sin(th) * thd * thd

    # ------------------------------------------------------------------ #
    # energy and matrices
    # ------------------------------------------------------------------ #
    def potential_energy(self, y: np.ndarray) -> float:
        th, x, ph = y[0], y[1], (y[2] if self.ndof == 3 else 0.0)
        return (0.5 * self.kb * x * x
                + self.g_eff * (self.m1l1 * (1.0 - math.cos(th))
                                - 0.5 * self.grav_coeff * x * x
                                + self.m2l2 * (1.0 - math.cos(ph))))

    def energy(self, y: np.ndarray) -> float:
        """Stored energy T + V0 + C_p v^2 / 2 (zero at rest, upright reference)."""
        return self.striker_energy(y) + self.receiver_energy(y)

    def striker_energy(self, y: np.ndarray) -> float:
        """Kinetic + gravitational energy of the striker."""
        th, thd = y[0], y[self.ndof]
        return 0.5 * self.J1 * thd * thd + self.g_eff * self.m1l1 * (1.0 - math.cos(th))

    def receiver_energy(self, y: np.ndarray) -> float:
        """Kinetic, elastic, gravitational and electrical energy of beam, tip and m2."""
        _, ke_r = self.kinetic_energies(y)
        x, ph = y[1], (y[2] if self.ndof == 3 else 0.0)
        v = y[self.i_v]
        pot = (0.5 * self.kb * x * x
               + self.g_eff * (-0.5 * self.grav_coeff * x * x + self.m2l2 * (1.0 - math.cos(ph))))
        return ke_r + pot + 0.5 * self.Cp * v * v

    def mass_matrix(self, y: np.ndarray) -> np.ndarray:
        x, ph = y[1], (y[2] if self.ndof == 3 else 0.0)
        Mxx = self.Mxx0 + self.mtz2 * x * x
        if self.ndof == 2:
            return np.diag([self.J1, Mxx])
        Mxp = self.m2l2 * (math.cos(ph) - self.zeta * x * math.sin(ph))
        return np.array([[self.J1, 0.0, 0.0], [0.0, Mxx, Mxp], [0.0, Mxp, self.J2]])

    def omega_max(self) -> float:
        """Upper bound of the linear natural frequencies (for step and Baumgarte sizing)."""
        k = self.k_short
        w = [math.sqrt(self.m1l1 * self.g_eff / self.J1), math.sqrt(k / self.M)]
        if self.ndof == 3:
            # receiver linear modes: det(K - w^2 M) = 0 with M=[[M+m2, m2l2],[m2l2, J2]]
            K2 = self.m2l2 * self.g_eff
            a = self.Mxx0 * self.J2 - self.m2l2**2
            bq = -(k * self.J2 + K2 * self.Mxx0)
            c = k * K2
            disc = math.sqrt(bq * bq - 4 * a * c)
            w.append(math.sqrt((-bq + disc) / (2 * a)))
        return max(w)
