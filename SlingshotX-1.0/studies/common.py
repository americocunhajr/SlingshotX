# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Shared helpers for the numerical studies (steady-state runs, parallel sweeps, styling)."""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from slingshot import HarmonicExcitation, Model, design_baseline, simulate
from slingshot.diagnostics import is_valid, validity_report, wrap_angle
from slingshot.linear import linearize, period_one_orbits

COLORS = {"free": "#257de0", "frozen": "#f47230", "none": "#00b894"}
LABELS = {"free": "m2 free", "frozen": "m2 frozen", "none": "m2 removed"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WORKERS = max(1, min(2, os.cpu_count() or 1))


def baseline():
    return design_baseline()


def steady_run(args: dict) -> dict:
    """Simulate to steady state and return averaged quantities (picklable dict)."""
    device = args.get("device") or baseline()
    if "restitution" in args:
        device = replace(device, restitution=args["restitution"])
    exc = HarmonicExcitation(amplitude=args["A"], frequency=args["f"])
    model = Model(device, exc, internal=args["internal"], tilt=args.get("tilt", 0.0))
    T = exc.period
    periods, transient = args.get("periods", 200), args.get("transient", 140)
    try:
        res = simulate(model, periods * T)
    except Exception as err:  # noqa: BLE001 - report failures, do not abort sweeps
        return {**_key(args), "ok": False, "error": repr(err)}
    t0 = transient * T
    rep = validity_report(res, t0)
    imp = res.impacts_after(t0)
    n_per = imp["t"].size / (periods - transient)
    phase = (imp["t"] % T) / T if imp["t"].size else np.array([])
    out = {
        **_key(args), "ok": True,
        "power": res.mean_power(t0),
        "power_in": res.mean_input_power(t0),
        "impacts_per_period": n_per,
        "valid": is_valid(rep),
        "strain": rep["max strain / limit"],
        "deflection": rep["max |x| / L_b"],
        "ledger": rep["ledger residual (relative)"],
        "contact_fraction": rep["contact time fraction"],
        "phase_spread": float(np.std(phase)) if phase.size else float("nan"),
        "theta_max": float(np.max(np.abs(res.y[0][res.t >= t0]))),
        "wall": res.wall_time,
    }
    if args.get("keep_impacts"):
        out["impacts"] = {k: v.tolist() for k, v in imp.items()}
        out["phi_c"] = wrap_angle(imp["phi"]).tolist()
    return out


def _key(args):
    return {k: args[k] for k in ("internal", "A", "f") if k in args} | (
        {"restitution": args["restitution"]} if "restitution" in args else {})


def run_parallel(jobs: list[dict]) -> list[dict]:
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(steady_run, jobs, chunksize=1))


def theory_sweep(device, internal: str, A: float, freqs: np.ndarray, restitution=None):
    """Closed-form period-one orbits over frequency; returns arrays (NaN where none)."""
    if restitution is not None:
        device = replace(device, restitution=restitution)
    from slingshot import NoExcitation
    lin = linearize(Model(device, NoExcitation(), internal=internal))
    p_valid = np.full(freqs.size, np.nan)
    p_any = np.full(freqs.size, np.nan)
    for i, f in enumerate(freqs):
        orbs = period_one_orbits(lin, A, 2 * math.pi * f)
        if orbs:
            p_any[i] = max(o.power_load for o in orbs)
            valid = [o.power_load for o in orbs if o.valid]
            if valid:
                p_valid[i] = max(valid)
    return p_valid, p_any


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
