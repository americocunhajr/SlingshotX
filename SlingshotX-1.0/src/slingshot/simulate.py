# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Event-driven integration of the non-smooth dynamics.

Algorithm
---------
The trajectory alternates between two smooth modes:

* **free flight**: integrated with an explicit embedded Runge-Kutta method
  (DOP853 by default) and a terminal event on ``delta = 0`` crossed upwards;
* **persistent contact**: the unilateral constraint ``delta = 0`` is enforced
  with a Lagrange multiplier P (Baumgarte-stabilised against drift), with a
  terminal event when the unstabilised multiplier crosses zero downwards.

At a free-flight event, Newton's law with the configuration-dependent
effective mass is applied.  Chattering (an accumulating impact sequence, the
"Zeno" phenomenon of the bouncing ball) is resolved in the standard way: when
the approach speed falls below ``stick_velocity`` (relative to d1 omega1), or
when ``zeno_impacts`` impacts accumulate within a short window, the impact is
made plastic and, if the multiplier is compressive, the system switches to
persistent contact.  The time lost by truncating the geometric impact sequence
is O(v_stick / (1 - e)) and is negligible for the default tolerance.

Events are located by root finding on the dense output, so impact instants are
accurate to near machine precision for the chosen ``rtol``.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field, fields

import numpy as np
from scipy.integrate import solve_ivp

from .model import LEDGER, ImpactInfo, Model

log = logging.getLogger(__name__)

FREE, CONTACT = "free", "contact"


class ZenoError(RuntimeError):
    """Raised when an impact sequence cannot be resolved into persistent contact."""


@dataclass(frozen=True)
class SolverOptions:
    method: str = "DOP853"
    rtol: float = 1e-10
    atol_factor: float = 1e-10  # atol_i = atol_factor * characteristic scale_i
    max_step_fraction: float = 0.1  # max_step = fraction * shortest natural period
    stick_velocity: float = 1e-6  # relative to d1 * omega_1
    zeno_impacts: int = 64
    zeno_window_fraction: float = 1e-3  # of the shortest natural period
    baumgarte_factor: float = 20.0  # omega_c = factor * omega_max
    samples_per_period: int = 64
    max_events: int = 2_000_000


_IMPACT_FIELDS = ["t", "theta", "x", "phi", "thetad", "xd", "phid", "plastic"] + [
    f.name for f in fields(ImpactInfo)
]


@dataclass
class SimulationResult:
    model: Model
    t: np.ndarray  # sample times
    y: np.ndarray  # states at sample times, shape (n_state, n_samples)
    impacts: dict[str, np.ndarray]
    contact_intervals: np.ndarray  # (k, 2) start/end of persistent-contact phases
    options: SolverOptions
    t_start: float
    t_end: float
    nfev: int
    wall_time: float
    y_final: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    # ---- energy ledger ------------------------------------------------------
    def ledger(self, name: str) -> np.ndarray:
        """Running integral by name (see ``model.LEDGER``) or a derived total:
        ``W_in = W_s + W_r``, ``D_mech = D_s + D_r``, ``D_elec = D_e``,
        ``W_contact = Wc_s + Wc_r``."""
        derived = {"W_in": ("W_s", "W_r"), "D_mech": ("D_s", "D_r"), "D_elec": ("D_e",),
                   "W_contact": ("Wc_s", "Wc_r")}
        parts = derived.get(name, (name,))
        base = self.model.i_ledger
        return sum(self.y[base + LEDGER.index(p)] for p in parts)

    def impact_loss_cumulative(self, t: np.ndarray | None = None) -> np.ndarray:
        t = self.t if t is None else np.asarray(t)
        if self.impacts["t"].size == 0:
            return np.zeros_like(t, dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(self.impacts["energy_loss"])])
        return cum[np.searchsorted(self.impacts["t"], t, side="right")]

    def energy(self) -> np.ndarray:
        return np.array([self.model.energy(self.y[:, k]) for k in range(self.t.size)])

    def energy_residual(self) -> tuple[np.ndarray, float]:
        """Ledger residual E - E0 - (W_in - D_mech - D_elec + W_contact) + impact losses.

        Returns the residual time series and the scale used to normalise it
        (the largest of the cumulative input work, the dissipated energy and the
        stored energy).
        """
        E = self.energy()
        W = self.ledger("W_in") - self.ledger("W_in")[0]
        D = (self.ledger("D_mech") + self.ledger("D_elec")
             - self.ledger("D_mech")[0] - self.ledger("D_elec")[0])
        Wc = self.ledger("W_contact") - self.ledger("W_contact")[0]
        loss = self.impact_loss_cumulative()
        res = (E - E[0]) - (W - D + Wc) + loss
        scale = max(np.max(np.abs(W)), np.max(D + loss), np.max(np.abs(E)), 1e-300)
        return res, scale

    def impact_sum_cumulative(self, field: str, t: np.ndarray | None = None) -> np.ndarray:
        """Cumulative sum of an impact quantity (e.g. striker KE change) up to each time."""
        t = self.t if t is None else np.asarray(t)
        if self.impacts["t"].size == 0:
            return np.zeros_like(t, dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(self.impacts[field])])
        return cum[np.searchsorted(self.impacts["t"], t, side="right")]

    def subsystem_residuals(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Energy-balance residuals of striker and receiver separately.

        Striker:  dE_s = W_s - D_s + Wc_s + sum(KE_s+ - KE_s-)
        Receiver: dE_r = W_r - D_r - D_e + Wc_r + sum(KE_r+ - KE_r-)
        """
        m = self.model
        Es = np.array([m.striker_energy(self.y[:, k]) for k in range(self.t.size)])
        Er = np.array([m.receiver_energy(self.y[:, k]) for k in range(self.t.size)])

        def led(name):
            arr = self.ledger(name)
            return arr - arr[0]

        jump_s = (self.impact_sum_cumulative("ke_striker_plus")
                  - self.impact_sum_cumulative("ke_striker_minus"))
        jump_r = (self.impact_sum_cumulative("ke_receiver_plus")
                  - self.impact_sum_cumulative("ke_receiver_minus"))
        res_s = (Es - Es[0]) - (led("W_s") - led("D_s") + led("Wc_s") + jump_s)
        res_r = (Er - Er[0]) - (led("W_r") - led("D_r") - led("D_e") + led("Wc_r") + jump_r)
        scale = max(np.max(np.abs(led("W_in"))), np.max(np.abs(Es)), np.max(np.abs(Er)),
                    1e-300)
        return res_s, res_r, scale

    # ---- performance measures ---------------------------------------------------
    def mean_power(self, t_from: float) -> float:
        """Average power dissipated in the load over [t_from, t_end] [W]."""
        De = self.ledger("D_elec")
        k0 = np.searchsorted(self.t, t_from)
        if k0 >= self.t.size - 1:
            raise ValueError("t_from too close to the end of the record")
        return (De[-1] - De[k0]) / (self.t[-1] - self.t[k0])

    def mean_input_power(self, t_from: float) -> float:
        W = self.ledger("W_in")
        k0 = np.searchsorted(self.t, t_from)
        return (W[-1] - W[k0]) / (self.t[-1] - self.t[k0])

    def impacts_after(self, t_from: float) -> dict[str, np.ndarray]:
        mask = self.impacts["t"] >= t_from
        return {k: v[mask] for k, v in self.impacts.items()}


def simulate(model: Model, t_end: float, *, y0: np.ndarray | None = None, t0: float = 0.0,
             t_eval: np.ndarray | None = None,
             options: SolverOptions | None = None) -> SimulationResult:
    """Integrate ``model`` from ``t0`` to ``t_end``.

    ``y0`` defaults to rest.  ``t_eval`` defaults to a uniform grid with
    ``options.samples_per_period`` samples per forcing period (or per shortest
    natural period without periodic forcing).
    """
    wall0 = time.perf_counter()
    options = SolverOptions() if options is None else options
    y = model.state() if y0 is None else np.array(y0, dtype=float)
    if y.shape != (model.n_state,):
        raise ValueError(f"y0 must have shape ({model.n_state},)")
    length_scale = model.d1
    if model.gap(y) > 1e-9 * length_scale:
        raise ValueError("initial state interpenetrates the pad (delta > 0)")

    omega_max = model.omega_max()
    t_min = 2.0 * math.pi / omega_max
    max_step = options.max_step_fraction * t_min
    omega_c = options.baumgarte_factor * omega_max
    atol = options.atol_factor * model.scales()
    v_stick = options.stick_velocity * model.d1 * model.device.omega_striker(0.0)
    zeno_window = options.zeno_window_fraction * t_min

    if t_eval is None:
        period = model.excitation.period or t_min
        dt = period / options.samples_per_period
        n_samples = int(math.floor((t_end - t0) / dt + 1e-9)) + 1
        t_eval = np.minimum(t0 + dt * np.arange(n_samples), t_end)
        t_eval = t_eval[np.concatenate([[True], np.diff(t_eval) > 0])]
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval.size and (t_eval[0] < t0 or t_eval[-1] > t_end or np.any(np.diff(t_eval) <= 0)):
        raise ValueError("t_eval must be increasing and lie within [t0, t_end]")

    def ev_contact(t: float, yy: np.ndarray) -> float:
        return model.gap(yy)

    ev_contact.terminal = True  # type: ignore[attr-defined]
    ev_contact.direction = 1.0  # type: ignore[attr-defined]

    def ev_release(t: float, yy: np.ndarray) -> float:
        return model.contact_force_free(t, yy)

    ev_release.terminal = True  # type: ignore[attr-defined]
    ev_release.direction = -1.0  # type: ignore[attr-defined]

    def rhs_contact(t: float, yy: np.ndarray) -> np.ndarray:
        return model.rhs_contact(t, yy, omega_c)

    mode = FREE
    if abs(model.gap(y)) <= 1e-9 * length_scale and model.gap_rate(y) <= v_stick \
            and model.contact_force_free(t0, y) > 0.0:
        mode = CONTACT
    contact_start = t0 if mode == CONTACT else None

    ts: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    if t_eval.size and t_eval[0] == t0:
        ts.append(np.array([t0]))
        ys.append(y[:, None].copy())
    impacts: list[tuple] = []
    contacts: list[tuple[float, float]] = []
    recent: deque[float] = deque(maxlen=options.zeno_impacts)
    nfev = 0
    n_events = 0
    t = t0

    # Integration window for the next segment.  After an impact that leaves the
    # bodies pressed together (short bounce), the next segment is restricted to a
    # window of twice the predicted bounce time with matching step sizes, so that
    # the next contact cannot be stepped over.
    window_end, first_step, seg_max_step = t_end, None, max_step
    stalls = 0

    while t < t_end:
        t_stop = window_end
        lo = np.searchsorted(t_eval, t, side="right")
        hi = np.searchsorted(t_eval, t_stop, side="right")
        seg_eval = t_eval[lo:hi]
        # Always request t_stop so the state there is available; it is dropped
        # from the record if it is not part of the user's grid.
        appended = not (seg_eval.size and seg_eval[-1] == t_stop)
        if appended:
            seg_eval = np.append(seg_eval, t_stop)
        rhs, event = (model.rhs_free, ev_contact) if mode == FREE else (rhs_contact, ev_release)
        sol = solve_ivp(rhs, (t, t_stop), y, method=options.method, t_eval=seg_eval,
                        events=event, rtol=options.rtol, atol=atol, max_step=seg_max_step,
                        first_step=first_step)
        if not sol.success:
            raise RuntimeError(f"integration failed at t={t:.6g}: {sol.message}")
        nfev += sol.nfev
        # solve_ivp returns empty lists (not arrays) when no t_eval point was reached.
        sol_t = np.asarray(sol.t, dtype=float)
        sol_y = np.asarray(sol.y, dtype=float).reshape(model.n_state, sol_t.size)
        reached_stop = sol.status != 1 or sol.t_events[0].size == 0
        keep = sol_t.size - (1 if (reached_stop and appended) else 0)
        if keep > 0:
            ts.append(sol_t[:keep])
            ys.append(sol_y[:, :keep])
        window_end, first_step, seg_max_step = t_end, None, max_step

        if reached_stop:
            t, y = t_stop, sol_y[:, -1]
            continue

        n_events += 1
        if n_events > options.max_events:
            raise ZenoError(f"more than {options.max_events} events; aborting at t={t:.6g}")
        te = float(sol.t_events[0][0])
        ye = sol.y_events[0][0].copy()
        stalls = stalls + 1 if te <= t else 0
        if stalls > 3:
            raise RuntimeError(f"event detection stalled at t={te:.15g}")

        if mode == CONTACT:
            contacts.append((contact_start, te))
            contact_start = None
            mode = FREE
            t, y = te, ye
            continue

        # ---- impact ---------------------------------------------------------------
        recent.append(te)
        dd = model.gap_rate(ye)
        zeno = (len(recent) == recent.maxlen and recent[-1] - recent[0] < zeno_window)
        if dd <= v_stick or zeno:
            if dd > 0.0:
                y_plus, info = model.apply_impact(ye, 0.0)
                impacts.append(_impact_row(model, te, ye, info, plastic=True))
            else:
                # Numerical graze: the bodies touch with no approach speed.
                y_plus = ye
            if model.contact_force_free(te, y_plus) > 0.0:
                mode, contact_start = CONTACT, te
                recent.clear()
            elif zeno:
                raise ZenoError(f"accumulating impacts without compressive contact at t={te:.6g}")
            else:
                first_step = 1e-6 * max_step  # step away from the grazing point
        else:
            y_plus, info = model.apply_impact(ye, model.restitution)
            impacts.append(_impact_row(model, te, ye, info, plastic=False))
            a_rel = model.gap_acceleration_free(te, y_plus)
            if a_rel > 0.0:
                t_bounce = -2.0 * model.gap_rate(y_plus) / a_rel
                if t_bounce < max_step:
                    window_end = min(t_end, te + 2.0 * t_bounce)
                    first_step = t_bounce / 16.0
                    seg_max_step = t_bounce / 4.0
        t, y = te, y_plus

    if mode == CONTACT and contact_start is not None:
        contacts.append((contact_start, t_end))

    t_all = np.concatenate(ts) if ts else np.empty(0)
    y_all = np.concatenate(ys, axis=1) if ys else np.empty((model.n_state, 0))
    imp = {name: np.array([row[i] for row in impacts], dtype=float)
           for i, name in enumerate(_IMPACT_FIELDS)}
    return SimulationResult(
        model=model, t=t_all, y=y_all, impacts=imp,
        contact_intervals=np.array(contacts, dtype=float).reshape(-1, 2),
        options=options, t_start=t0, t_end=t_end, nfev=nfev,
        wall_time=time.perf_counter() - wall0, y_final=y,
    )


def _impact_row(model: Model, t: float, y: np.ndarray, info: ImpactInfo, plastic: bool) -> tuple:
    th, x, ph, thd, xd, phd, _ = model.unpack(y)
    return (t, th, x, ph, thd, xd, phd, float(plastic)) + tuple(
        getattr(info, f.name) for f in fields(ImpactInfo))
