# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Compliant (finite-duration) contact, for robustness checks of the impulsive model.

Contact force (Flores et al. type Hunt-Crossley law, velocity-independent
effective restitution close to e):

    P = K delta^{3/2} [1 + 8 (1 - e) deltadot / (5 e deltadot^-)],   delta > 0,

clipped at zero (no adhesion); deltadot^- is the approach speed recorded at the
onset of each contact.  K follows from Hertz for a sphere of radius R on a
flat: K = 4/3 E* sqrt(R).  The integration is event-driven: onset and release
of contact are terminal events, and the step is limited inside contacts to a
fraction of the Hertz contact time.  The energy ledger records the work of the
contact force (``Wc_s + Wc_r``), so the balance closes outside contacts.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .model import Model
from .simulate import _IMPACT_FIELDS, SimulationResult, SolverOptions


@dataclass(frozen=True)
class ContactLaw:
    stiffness: float  # K [N m^-1.5]
    restitution: float
    v_floor: float = 5e-3  # floor on the reference approach speed [m/s]

    @classmethod
    def hertz_sphere_on_flat(cls, radius: float, E1: float, nu1: float, E2: float, nu2: float,
                             restitution: float) -> ContactLaw:
        e_star = 1.0 / ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)
        return cls(stiffness=4.0 / 3.0 * e_star * math.sqrt(radius), restitution=restitution)

    def force(self, delta: float, delta_dot: float, v_in: float) -> float:
        if delta <= 0.0:
            return 0.0
        e = self.restitution
        # The damping term scales with 1/v_in; below v_floor (chattering, resting
        # contact) the reference speed is frozen to keep the law finite.
        damp = 8.0 * (1.0 - e) / (5.0 * e) * delta_dot / max(v_in, self.v_floor)
        return max(0.0, self.stiffness * delta**1.5 * (1.0 + damp))

    def contact_time(self, m_eff: float, v_in: float) -> float:
        """Hertz contact duration for an elastic impact at speed v_in."""
        return 2.94 * (5.0 * m_eff / (4.0 * self.stiffness)) ** 0.4 * max(v_in, 1e-9) ** -0.2


@dataclass
class CompliantResult:
    result: SimulationResult
    contacts: np.ndarray  # rows: t_on, t_off, v_in, v_out, F_max


def simulate_compliant(model: Model, law: ContactLaw, t_end: float, *,
                       y0: np.ndarray | None = None,
                       options: SolverOptions | None = None) -> CompliantResult:
    options = SolverOptions() if options is None else options
    wall0 = time.perf_counter()
    y = model.state() if y0 is None else np.array(y0, dtype=float)
    omega_max = model.omega_max()
    t_min = 2 * math.pi / omega_max
    max_step = options.max_step_fraction * t_min
    atol = options.atol_factor * model.scales()
    period = model.excitation.period or t_min
    dt = period / options.samples_per_period
    t_eval_all = np.minimum(dt * np.arange(int(t_end / dt + 1e-9) + 1), t_end)
    state = {"v_in": None, "F_max": 0.0}

    def rhs(t, yy):
        if state["v_in"] is None:
            return model.rhs_free(t, yy)
        P = law.force(model.gap(yy), model.gap_rate(yy), state["v_in"])
        state["F_max"] = max(state["F_max"], P)
        return model._rhs(t, yy, P)

    def ev_on(t, yy):
        return model.gap(yy)

    ev_on.terminal, ev_on.direction = True, 1.0  # type: ignore[attr-defined]

    def ev_off(t, yy):
        return model.gap(yy)

    ev_off.terminal, ev_off.direction = True, -1.0  # type: ignore[attr-defined]

    ts, ys, contacts = [], [], []
    t, nfev, t_on = 0.0, 0, 0.0
    ts.append(np.array([0.0]))
    ys.append(y[:, None].copy())
    while t < t_end:
        in_contact = state["v_in"] is not None
        method = options.method
        if in_contact:
            _, inv_meff, _, _ = model._normal_response(y)
            tc = law.contact_time(1.0 / inv_meff, max(state["v_in"], law.v_floor))
            step, first = tc / 40.0, tc / 400.0
            if t - t_on > 5.0 * tc:  # persistent contact: stiff, use an implicit method
                method, step, first = "LSODA", 20.0 * tc, None
        else:
            step, first = max_step, None
        lo = np.searchsorted(t_eval_all, t, side="right")
        seg = t_eval_all[lo:]
        appended = not (seg.size and seg[-1] == t_end)
        if appended:
            seg = np.append(seg, t_end)
        t_stop = min(t_end, t + 5.0 * tc) if (in_contact and method != "LSODA") else t_end
        seg = seg[seg <= t_stop]
        appended = not (seg.size and seg[-1] == t_stop)
        if appended:
            seg = np.append(seg, t_stop)
        sol = solve_ivp(rhs, (t, t_stop), y, method=method, t_eval=seg,
                        events=ev_off if in_contact else ev_on, rtol=options.rtol, atol=atol,
                        max_step=step, first_step=first)
        if not sol.success:
            raise RuntimeError(sol.message)
        nfev += sol.nfev
        st = np.asarray(sol.t, float)
        sy = np.asarray(sol.y, float).reshape(model.n_state, st.size)
        reached = sol.status != 1 or sol.t_events[0].size == 0
        keep = st.size - (1 if (reached and appended) else 0)
        if keep > 0:
            ts.append(st[:keep])
            ys.append(sy[:, :keep])
        if reached:
            y, t = sy[:, -1], t_stop
            if t >= t_end:
                break
            continue
        t = float(sol.t_events[0][0])
        y = sol.y_events[0][0].copy()
        if in_contact:
            contacts.append((t_on, t, state["v_in"], -model.gap_rate(y), state["F_max"]))
            state["v_in"], state["F_max"] = None, 0.0
        else:
            v = model.gap_rate(y)
            if v > 1e-9:
                state["v_in"], t_on = v, t
    res = SimulationResult(
        model=model, t=np.concatenate(ts), y=np.concatenate(ys, axis=1),
        impacts={k: np.array([]) for k in _IMPACT_FIELDS},
        contact_intervals=np.empty((0, 2)), options=options, t_start=0.0, t_end=t_end,
        nfev=nfev, wall_time=time.perf_counter() - wall0, y_final=y)
    return CompliantResult(result=res, contacts=np.array(contacts).reshape(-1, 5))
