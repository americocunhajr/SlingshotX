# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Baseline run of the minimal model.

Simulates the three internal-DOF variants (m2 free, m2 frozen at the same mass,
m2 removed) under the same harmonic base excitation, checks the solutions
against the model's validity limits, and writes a JSON summary, the raw records
(.npz) and figures.

Usage::

    python scripts/run_baseline.py --amplitude 0.3 --frequency 2.4 --periods 120
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import platform

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import slingshot  # noqa: E402
from slingshot import (  # noqa: E402
    HarmonicExcitation,
    Model,
    SolverOptions,
    design_baseline,
    simulate,
)
from slingshot.diagnostics import (  # noqa: E402
    delivery_theory,
    is_valid,
    receiver_delivery,
    validity_report,
    wrap_angle,
)

VARIANTS = ("free", "frozen", "none")
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
COLORS = {"free": "#257de0", "frozen": "#f47230", "none": "#00b894"}
LABELS = {"free": "m2 free", "frozen": "m2 frozen", "none": "m2 removed"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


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


def run(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = design_baseline()
    exc = HarmonicExcitation(amplitude=args.amplitude, frequency=args.frequency)
    period = exc.period
    t_end = args.periods * period
    t_from = args.transient * period
    t_mid = 0.5 * (t_from + t_end)
    options = SolverOptions(rtol=args.rtol, atol_factor=args.rtol)

    print("Physical parameters (upright):")
    for k, v in device.physical(args.tilt).items():
        print(f"  {k:30s} {v:.4g}")
    print("Dimensionless groups:")
    for k, v in device.dimensionless(args.tilt).items():
        val = ", ".join(f"{u:.3g}" for u in v) if isinstance(v, tuple) else f"{v:.4g}"
        print(f"  {k:30s} {val}")
    print(f"Excitation: A = {args.amplitude} m/s^2 ({args.amplitude / device.g:.3f} g), "
          f"f = {args.frequency} Hz, Omega/omega_1 = "
          f"{exc.omega / device.omega_striker(args.tilt):.3f}\n")

    results, metrics = {}, {}
    for internal in VARIANTS:
        model = Model(device, exc, tilt=args.tilt, internal=internal)
        res = simulate(model, t_end, options=options)
        results[internal] = res
        rep = validity_report(res, t_from)
        p1 = (res.ledger("D_elec")[np.searchsorted(res.t, t_mid)]
              - res.ledger("D_elec")[np.searchsorted(res.t, t_from)]) / (t_mid - t_from)
        p_mean = res.mean_power(t_from)
        p_in = res.mean_input_power(t_from)
        imp = res.impacts_after(t_from)
        metrics[internal] = {
            "mean harvested power [uW]": p_mean * 1e6,
            "first-half / full-window power": p1 / p_mean if p_mean else float("nan"),
            "mean input power [uW]": p_in * 1e6,
            "harvested / input": p_mean / p_in if p_in else float("nan"),
            "impacts per period": imp["t"].size / (args.periods - args.transient),
            "valid": is_valid(rep),
            **rep,
            "wall time [s]": res.wall_time,
            "rhs evaluations": res.nfev,
        }
        np.savez_compressed(out / f"baseline_{internal}.npz", t=res.t, y=res.y,
                            **{f"impact_{k}": v for k, v in res.impacts.items()},
                            contact_intervals=res.contact_intervals)
        print(f"[{internal}]")
        for k, v in metrics[internal].items():
            print(f"  {k:36s} {v:.4g}" if isinstance(v, float) else f"  {k:36s} {v}")

    summary = {
        "package": slingshot.__version__, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "device": device.to_dict(), "tilt": args.tilt,
        "excitation": {"amplitude": args.amplitude, "frequency": args.frequency},
        "periods": args.periods, "transient_periods": args.transient,
        "solver": options.__dict__, "metrics": metrics,
    }
    (out / "baseline_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot_timeseries(results["free"], period, out)
    plot_gating(results["free"], device, t_from, out)
    plot_power(metrics, out)
    print(f"\nWrote results and figures to {out.resolve()}")


def plot_timeseries(res, period, out):
    m = res.model
    mask = res.t >= res.t_end - 5 * period
    t = res.t[mask] - res.t[mask][0]
    rows = [(np.degrees(res.y[0][mask]), "striker angle θ [deg]"),
            (res.y[1][mask] * 1e3, "tip deflection x [mm]"),
            (np.degrees(res.y[2][mask]), "internal angle φ [deg]"),
            (res.y[m.i_v][mask], "voltage v [V]")]
    fig, axes = plt.subplots(4, 1, figsize=(6.5, 6.4), sharex=True)
    imp_t = res.impacts["t"]
    imp_t = imp_t[imp_t >= res.t[mask][0]] - res.t[mask][0]
    for ax, (val, label) in zip(axes, rows, strict=True):
        ax.plot(t, val, color=COLORS["free"], linewidth=1.6)
        for ti in imp_t:
            ax.axvline(ti, color=INK2, linewidth=0.5, linestyle=":")
        ax.set_ylabel(label, fontsize=9)
        style_axes(ax)
    axes[-1].set_xlabel("time over the last five forcing periods [s]")
    axes[0].set_title("m2 free; dotted lines mark impacts", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "timeseries_free.png", dpi=200)
    fig.savefig(out / "timeseries_free.pdf")
    plt.close(fig)


def plot_gating(res, device, t_from, out):
    imp = res.impacts_after(t_from)
    phi_c = wrap_angle(imp["phi"])
    phi = np.linspace(-math.pi / 2, math.pi / 2, 400)
    M = device.receiver_mass
    M2_curve = np.array([device.receiver_impact_mass(p) for p in phi]) / M
    mu1 = device.mu1
    e = device.restitution
    eta_ref = delivery_theory(mu1 / M2_curve, e)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    ax = axes[0]
    ax.plot(np.degrees(phi), M2_curve, color=INK, linewidth=1.4, label="M2(φ)/M, small x")
    ax.axhline(mu1, color=INK2, linewidth=1.0, linestyle="--", label="striker M1/M")
    ax.scatter(np.degrees(phi_c), imp["receiver_mass"] / M, s=18, color=COLORS["free"],
               edgecolor="white", linewidth=0.6, zorder=3, label="impacts")
    ax.set_xlabel("internal angle at impact φc [deg]")
    ax.set_ylabel("impulsive mass / M")
    ax.legend(fontsize=8, loc="upper center", frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0)
    style_axes(ax)

    ax = axes[1]
    ax.plot(np.degrees(phi), eta_ref, color=INK, linewidth=1.4,
            label="receiver at rest (reference)")
    ax.scatter(np.degrees(phi_c), receiver_delivery(imp), s=18, color=COLORS["free"],
               edgecolor="white", linewidth=0.6, zorder=3, label="impacts")
    phi_star = device.matched_angle
    if phi_star is not None:
        for sgn in (-1, 1):
            ax.axvline(sgn * math.degrees(phi_star), color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xlabel("internal angle at impact φc [deg]")
    ax.set_ylabel("energy delivered / striker KE")
    ax.legend(fontsize=8, loc="center", frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0)
    style_axes(ax)

    ax = axes[2]
    edges = np.linspace(-90, 90, 37)
    ax.hist(np.degrees(phi_c), bins=edges, color=COLORS["free"], edgecolor="white",
            linewidth=1.0)
    ax.set_xlabel("internal angle at impact φc [deg]")
    ax.set_ylabel("impacts")
    style_axes(ax)
    for a, letter in zip(axes, "abc", strict=True):
        a.set_title(f"({letter})", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "impact_gating.png", dpi=200)
    fig.savefig(out / "impact_gating.pdf")
    plt.close(fig)


def plot_power(metrics, out):
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    names = list(VARIANTS)
    vals = [metrics[n]["mean harvested power [uW]"] for n in names]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.6, color=[COLORS[n] for n in names], edgecolor="white",
            linewidth=2.0)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v, yi, f"  {v:.1f} µW", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y, [LABELS[n] for n in names])
    ax.set_xlabel("mean power in the load [µW]")
    ax.set_xlim(0, max(vals) * 1.25)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "variants_power.png", dpi=200)
    fig.savefig(out / "variants_power.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--amplitude", type=float, default=0.3, help="base acceleration [m/s^2]")
    p.add_argument("--frequency", type=float, default=2.4, help="forcing frequency [Hz]")
    p.add_argument("--tilt", type=float, default=0.0, help="out-of-plane tilt [rad]")
    p.add_argument("--periods", type=int, default=120)
    p.add_argument("--transient", type=int, default=60, help="periods discarded")
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
