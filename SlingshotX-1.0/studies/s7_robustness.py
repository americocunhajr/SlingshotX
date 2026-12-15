# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S7: robustness of the conclusions to modelling choices.

4a compliant (Hunt-Crossley/Flores) contact vs Newton's law, full model;
4b finite-element beam (higher modes) vs single-mode beam, closed-form theory;
4c Coulomb pivot friction, full model.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import replace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import COLORS, INK, INK2, LABELS, baseline, style_axes  # noqa: E402

from slingshot import HarmonicExcitation, Model, NoExcitation, simulate  # noqa: E402
from slingshot.compliant import ContactLaw, simulate_compliant  # noqa: E402
from slingshot.diagnostics import is_valid, validity_report  # noqa: E402
from slingshot.fe import fe_linear_system  # noqa: E402
from slingshot.linear import linearize, period_one_orbits  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
A = 0.1
F_FULL = (1.6, 1.9, 2.1, 2.2, 2.4, 2.6, 3.0, 3.2)
F_THEORY = np.arange(1.2, 4.0, 0.01)
VARIANTS = ("free", "frozen", "none")


def steady(model, runner, T, periods=160, transient=110):
    res = runner(model, periods * T)
    t0 = transient * T
    rep = validity_report(res, t0)
    return res.mean_power(t0), is_valid(rep)


def contact_study(dev):
    radius = (3 * dev.striker.mass / (4 * math.pi * 7850)) ** (1 / 3)
    laws = {"PEEK pad": ContactLaw.hertz_sphere_on_flat(radius, 200e9, 0.3, 3.6e9, 0.38,
                                                         dev.restitution),
            "steel pad": ContactLaw.hertz_sphere_on_flat(radius, 200e9, 0.3, 200e9, 0.3,
                                                          dev.restitution)}
    rows = []
    for internal in VARIANTS:
        for f in F_FULL:
            exc = HarmonicExcitation(A, f)
            model = Model(dev, exc, internal=internal)
            T = exc.period
            p_n, v_n = steady(model, simulate, T)
            row = {"variant": internal, "f": f, "newton": p_n, "valid": v_n}
            for name, law in laws.items():
                cres = simulate_compliant(model, law, 160 * T)
                c = cres.contacts[cres.contacts[:, 0] > 110 * T]
                row[name] = cres.result.mean_power(110 * T)
                row[name + " duration"] = float(np.mean(c[:, 1] - c[:, 0])) if c.size else 0.0
                row[name + " e_eff"] = float(np.mean(c[:, 3] / c[:, 2])) if c.size else 0.0
            rows.append(row)
            print(f"contact {internal} {f}: done", flush=True)
    return rows


def fe_study(dev):
    out = {}
    for internal in VARIANTS:
        lin1 = linearize(Model(dev, NoExcitation(), internal=internal))
        linF, info = fe_linear_system(dev, internal, n_el=16)
        p1, pF = [], []
        for f in F_THEORY:
            om = 2 * math.pi * f
            o1 = [o.power_load for o in period_one_orbits(lin1, A, om, 1000) if o.valid]
            oF = [o.power_load for o in period_one_orbits(linF, A, om, 1000) if o.valid]
            p1.append(o1[0] if o1 else np.nan)
            pF.append(oF[0] if oF else np.nan)
        out[internal] = {"ritz": p1, "fe": pF, "info": info}
        print(f"fe {internal}: done", flush=True)
    return out


def friction_study(dev):
    tau_s = 0.0015 * dev.striker.mass * dev.g * 1.5e-3
    tau_i = 0.0015 * dev.internal.mass * dev.g * 1.5e-3
    rows = []
    for factor in (0.0, 1.0, 5.0):
        d = replace(dev, coulomb_striker=factor * tau_s, coulomb_internal=factor * tau_i)
        for internal in ("free", "frozen"):
            for f in F_FULL:
                exc = HarmonicExcitation(A, f)
                p, v = steady(Model(d, exc, internal=internal), simulate, exc.period)
                rows.append({"factor": factor, "variant": internal, "f": f, "power": p,
                             "valid": v})
                print(f"friction x{factor:g} {internal} {f}: done", flush=True)
    return rows, (tau_s, tau_i)


def main():
    OUT.mkdir(exist_ok=True)
    dev = baseline()
    contact = contact_study(dev)
    fe = fe_study(dev)
    friction, taus = friction_study(dev)
    data = {"contact": contact, "fe": fe, "friction": friction, "taus": taus,
            "f_theory": F_THEORY.tolist()}
    (OUT / "s7_robustness.json").write_text(json.dumps(data, default=float))
    report(data)
    plot(data)


def report(data):
    for name in ("PEEK pad", "steel pad"):
        rel = [abs(r[name] - r["newton"]) / r["newton"] for r in data["contact"] if r["valid"]]
        dur = [r[name + " duration"] for r in data["contact"]]
        print(f"4a {name}: max |dP|/P over valid runs {max(rel):.3%}, median {np.median(rel):.3%};"
              f" contact time {min(dur) * 1e3:.3f}-{max(dur) * 1e3:.3f} ms")
    for internal, d in data["fe"].items():
        r, f = np.array(d["ritz"]), np.array(d["fe"])
        both = np.isfinite(r) & np.isfinite(f)
        rel = np.abs(f[both] - r[both]) / r[both]
        print(f"4b {internal}: beam modes {np.round(d['info']['beam_mode_f'], 2)} Hz; "
              f"max |dP|/P {np.max(rel):.3%}, median {np.median(rel):.3%} on {both.sum()} freqs;"
              f" valid-region mismatch {(np.isfinite(r) ^ np.isfinite(f)).sum()} freqs")
    base = {(r["variant"], r["f"]): r["power"] for r in data["friction"] if r["factor"] == 0}
    for factor in (1.0, 5.0):
        rel = [abs(r["power"] - base[(r["variant"], r["f"])]) / base[(r["variant"], r["f"])]
               for r in data["friction"] if r["factor"] == factor and r["valid"]]
        print(f"4c friction x{factor:g}: max |dP|/P {max(rel):.3%}, median {np.median(rel):.3%}")


def plot(data):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    ft = np.array(data["f_theory"])
    for ax, internal in zip(axes, VARIANTS, strict=True):
        d = data["fe"][internal]
        ax.semilogy(ft, np.array(d["ritz"]) * 1e6, color=INK, linewidth=1.6)
        ax.semilogy(ft, np.array(d["fe"]) * 1e6, color=COLORS[internal], linewidth=1.0,
                    linestyle="--")
        for r in data["contact"]:
            if r["variant"] == internal:
                ax.semilogy(r["f"], r["newton"] * 1e6, "o", color=INK2, markersize=5)
                ax.semilogy(r["f"], r["PEEK pad"] * 1e6, "x", color=COLORS[internal],
                            markersize=6)
        ax.set_title(LABELS[internal], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("forcing frequency [Hz]")
        style_axes(ax)
    axes[0].set_ylabel("power [µW], A = 0.1 m/s²")
    axes[1].plot([], [], color=INK, linewidth=1.6, label="single-mode beam (theory)")
    axes[1].plot([], [], color=INK2, linewidth=1.0, linestyle="--",
                 label="16-element beam (theory)")
    axes[1].plot([], [], "o", color=INK2, label="full model, Newton impact")
    axes[1].plot([], [], "x", color=INK2, label="full model, Hertz contact (PEEK)")
    fig.legend(*axes[1].get_legend_handles_labels(), fontsize=8, frameon=False,
               loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "s7_robustness.png", dpi=200)
    fig.savefig(OUT / "s7_robustness.pdf")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(json.loads((OUT / "s7_robustness.json").read_text()))
    else:
        main()
