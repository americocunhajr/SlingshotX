# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Figures for the Letter (Figs. 1-3) and the Supplemental Material (Fig. S4).

Fig. 1 is the TikZ/pgfplots source ``fig1_device.tex``; this script writes the
period-one orbit it plots (``data/fig1_orbit.dat``), after which
``pdflatex fig1_device.tex`` builds it.

Reads the saved study outputs in ``studies/out`` (no re-simulation) plus a few
closed-form evaluations, and writes vector PDFs next to this script.
Run from the repository root:  python paper/figures/make_figures.py
"""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from slingshot import Model, NoExcitation, design_baseline  # noqa: E402
from slingshot.linear import (  # noqa: E402
    impact_compliance_undamped,
    impulse_structure,
    linearize,
    memory,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "studies" / "out"
OUT = pathlib.Path(__file__).resolve().parent

DATA_HEADER = (
    "# SlingshotX: data of Fig. 1(c), written by figures/make_figures.py\n"
    "# Author: Americo Cunha Jr <americo@lncc.br>, LNCC and UERJ, Brazil (MIT License)\n"
)
COL = {"free": "#257de0", "frozen": "#f47230", "none": "#00b894"}
NAME = {"free": r"$m_2$ free", "frozen": r"$m_2$ frozen", "none": r"$m_2$ removed"}
INK, GREY, LIGHT = "#1f1f1f", "#6b6b6b", "#c8c8c8"
W1, W2 = 3.375, 7.0  # PRE column widths [in]

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.1,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def panel_label(ax, text, x=0.02, y=0.96):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=8)


# --------------------------------------------------------------------------- #
# Fig. 1(c): closed-form period-one orbit of the frozen variant (data for TikZ)
# --------------------------------------------------------------------------- #
def fig1_data(A=0.1, f=2.10, n=400):
    from scipy.linalg import expm

    from slingshot.linear import harmonic_response, period_one_orbits

    lin = linearize(Model(design_baseline(), NoExcitation(), internal="frozen"))
    om, T = 2 * math.pi * f, 1.0 / f
    o = [o for o in period_one_orbits(lin, A, om) if o.valid][0]
    Z = harmonic_response(lin, A, om)
    E = expm(lin.A * (T / n))
    zf0 = o.z_plus - np.real(Z * np.exp(1j * om * o.t_impact))
    rows = []
    for per in range(3):
        z = zf0.copy()
        for k in range(n + 1):
            t = o.t_impact + per * T + k * T / n
            zz = np.real(Z * np.exp(1j * om * t)) + z
            forced = np.real((lin.c_pos @ Z) * np.exp(1j * om * t)) - lin.gap
            delta = (lin.c_pos @ zz - lin.gap) / lin.gap
            rows.append(((t - o.t_impact) / T, delta, forced / lin.gap))
            z = E @ z
    pre = [(k / n, (np.real((lin.c_pos @ Z) * np.exp(1j * om * (o.t_impact + k * T / n))) - lin.gap)
            / lin.gap) for k in range(-60, 1)]
    (OUT / "data").mkdir(exist_ok=True)
    np.savetxt(OUT / "data" / "fig1_orbit.dat", np.array(rows),
               header=DATA_HEADER + "tau delta forced", comments="")
    np.savetxt(OUT / "data" / "fig1_forced_pre.dat", np.array(pre),
               header=DATA_HEADER + "tau forced", comments="")


# --------------------------------------------------------------------------- #
# Fig. 2: impact compliance, impulse and power
# --------------------------------------------------------------------------- #
def _best(row, key, valid=True):
    vals = [o[key] for o in row["orbits"] if (o["valid"] or not valid)]
    return max(vals) if vals else np.nan


def fig2():
    s1 = load("s1_frequency_sweep")
    s9 = load("s9_energy_power")
    dev = design_baseline()
    fg = np.linspace(1.15, 4.25, 6000)
    fig, axes = plt.subplots(3, 3, figsize=(W2, 4.75), sharex=True,
                             gridspec_kw={"height_ratios": [0.85, 1.0, 1.35], "hspace": 0.07,
                                          "wspace": 0.08})
    for c, v in enumerate(("free", "frozen", "none")):
        meta = s1["meta"][v]
        lin = linearize(Model(dev, NoExcitation(), internal=v))
        g0 = np.array([2 * lin.m_eff * 2 * math.pi * f
                       * impact_compliance_undamped(lin, 2 * math.pi * f) for f in fg])
        g0[np.r_[False, np.abs(np.diff(g0)) > 6]] = np.nan  # break at the poles
        fd = np.linspace(1.15, 4.25, 1500)
        gd = np.array([2 * lin.m_eff * 2 * math.pi * f * memory(lin, 2 * math.pi * f)[2]
                       for f in fd])
        poles = sorted({fm / k for fm in meta["mode_f"] for k in range(1, 60)
                        if fg[0] < fm / k < fg[-1]})
        zeros = [z for z in meta["resonances"] if fg[0] < z < fg[-1]]
        # ---- row 1: impact compliance, conservative and damped
        ax = axes[0, c]
        for pl in poles:
            ax.axvline(pl, color=LIGHT, linewidth=0.5, linestyle=(0, (2, 2)), zorder=0)
        ax.axhline(0, color=GREY, linewidth=0.5)
        ax.plot(fd, gd, color=GREY, linewidth=0.7, zorder=2)
        ax.plot(fg, g0, color=COL[v], linewidth=1.0, zorder=3)
        ax.plot(zeros, np.zeros(len(zeros)), "o", color=COL[v], markersize=3.2,
                markeredgecolor="white", markeredgewidth=0.5, zorder=5)
        ax.set_ylim(-4.2, 4.2)
        ax.set_yticks([-4, 0, 4])
        ax.set_title(NAME[v], loc="left", pad=3)
        if c == 0:
            ax.set_ylabel(r"$2m_*\Omega G$")
        else:
            ax.tick_params(labelleft=False)
        # ---- row 2: impulse and its envelope
        rows = s9["data"][f"{v}_0.1"]["rows"]
        f9 = np.array([r["f"] for r in rows])
        jenv = np.array([r["J_env"] for r in rows]) * 1e3
        jv = np.array([_best(r, "J") for r in rows]) * 1e3
        ja = np.array([_best(r, "J", valid=False) for r in rows]) * 1e3
        ax = axes[1, c]
        for z in zeros:
            ax.axvline(z, color=COL[v], linewidth=0.6, linestyle=(0, (4, 2)), alpha=0.55, zorder=0)
        ax.semilogy(f9, jenv, color=COL[v], linewidth=0.8, linestyle=(0, (3, 1.5)), alpha=0.9)
        ax.semilogy(f9, ja, color=GREY, linewidth=0.6, linestyle=(0, (1, 1.2)))
        ax.semilogy(f9, jv, color=INK, linewidth=1.2)
        sat = np.array([abs(r["K"] + r["r"]) for r in rows])
        for i in range(1, f9.size - 1):
            if (np.isfinite(jv[i]) and sat[i] <= sat[i - 1] and sat[i] < sat[i + 1]
                    and sat[i] < 0.02):
                ax.semilogy(f9[i], jv[i], "D", color=INK, markersize=3.0, markerfacecolor="white",
                            markeredgewidth=0.7, zorder=6)
        sims = [cmp for cmp in s9["sim_comparison"] if cmp["internal"] == v and cmp["A"] == 0.1]
        for cmp in sims:
            ax.semilogy(cmp["f"], cmp["J_sim"] * 1e3, "o", color=COL[v], markersize=2.8,
                        markeredgewidth=0.0, zorder=5)
        ax.set_ylim(4e-3, 5)
        if c == 0:
            ax.set_ylabel(r"impulse $J$ [mN\,s]")
        else:
            ax.tick_params(labelleft=False)
        # ---- row 3: power in the load, impact-free power, energy delivered by impacts
        ax = axes[2, c]
        for z in zeros:
            ax.axvline(z, color=COL[v], linewidth=0.6, linestyle=(0, (4, 2)), alpha=0.55, zorder=0)
        pv = np.array([_best(r, "P") for r in rows]) * 1e6
        pa = np.array([_best(r, "P", valid=False) for r in rows]) * 1e6
        pf = np.array([max([o["P_f"] for o in r["orbits"]], default=np.nan) for r in rows]) * 1e6
        de = np.array([_best(r, "dE_r") for r in rows]) * f9 * 1e6
        ax.semilogy(f9, pa, color=GREY, linewidth=0.6, linestyle=(0, (1, 1.2)))
        ax.semilogy(f9, pf, color=GREY, linewidth=0.8, linestyle=(0, (4, 1.5)))
        ax.semilogy(f9, np.where(de > 0, de, np.nan), color=COL[v], linewidth=0.9, alpha=0.55)
        neg = np.isfinite(pv) & (de <= 0)
        if np.any(neg):
            ax.fill_between(f9, 1.05e-2, 1.6e-2, where=neg, color=COL[v], alpha=0.35,
                            linewidth=0)
        ax.semilogy(f9, pv, color=INK, linewidth=1.2)
        allsims = [x for x in s1["sims"] if x["internal"] == v and x["A"] == 0.1 and x.get("ok")]
        for x in allsims:
            p1 = abs(x["impacts_per_period"] - 1) < 1e-6 and x["phase_spread"] < 1e-4
            kw = dict(markersize=2.8, markeredgewidth=0.6, zorder=4)
            if p1:
                ax.semilogy(x["f"], x["power"] * 1e6, "o", color=COL[v], **kw)
            else:
                ax.semilogy(x["f"], x["power"] * 1e6, "s", markerfacecolor="white",
                            markeredgecolor=COL[v], **kw)
        if v == "free":
            two = load("s5_bifurcation")["two"]
            f2 = np.array([r["f"] for r in two])
            p2 = np.array([r["power"] if r["valid"] else np.nan for r in two]) * 1e6
            ax.semilogy(f2, p2, color=INK, linewidth=1.6, linestyle=(0, (5, 1.5, 1, 1.5)), zorder=5)
            ax.semilogy(1.82, 168.6, "*", color=INK, markersize=6, zorder=6)
        for fm in meta["mode_f"]:
            if fg[0] < fm < fg[-1]:
                ax.plot(fm, 2.2e-2, "^", color=INK, markersize=4, zorder=5)
        ax.set_ylim(1e-2, 4e2)
        ax.set_xlim(fg[0], fg[-1])
        ax.set_xlabel(r"forcing frequency $\Omega/2\pi$ [Hz]")
        if c == 0:
            ax.set_ylabel(r"power [$\mu$W]")
        else:
            ax.tick_params(labelleft=False)
    h = [plt.Line2D([], [], color=GREY, linewidth=0.7),
         plt.Line2D([], [], color=GREY, linewidth=0.6, linestyle=(0, (4, 2))),
         plt.Line2D([], [], color=GREY, linewidth=0.8, linestyle=(0, (3, 1.5))),
         plt.Line2D([], [], marker="D", color=INK, markerfacecolor="white", linestyle="none",
                    markersize=3),
         plt.Line2D([], [], color=INK, linewidth=1.2),
         plt.Line2D([], [], color=GREY, linewidth=0.6, linestyle=(0, (1, 1.2))),
         plt.Line2D([], [], marker="o", color=GREY, linestyle="none", markersize=3),
         plt.Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor=GREY,
                    linestyle="none", markersize=3),
         plt.Line2D([], [], color=GREY, linewidth=0.8, linestyle=(0, (4, 1.5))),
         plt.Line2D([], [], color=GREY, linewidth=0.9, alpha=0.55),
         plt.Line2D([], [], marker="^", color=INK, linestyle="none", markersize=4),
         plt.Line2D([], [], color=INK, linewidth=1.6, linestyle=(0, (5, 1.5, 1, 1.5)))]
    lab = [r"damped $G$ (colored: undamped $G_0$)", r"zero of $G_0$",
           r"envelope $J_{\rm env}$", r"saturation $K=-r$ ($J=J_{\rm env}$)",
           "theory, stable admissible period one", "theory, unstable or inadmissible",
           "simulation, one impact per period", "simulation, other",
           r"impact-free power $P_f$", r"$\Delta E_r/T$ (impacts to receiver)",
           "natural frequency", "theory, two and six impacts"]
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, handlelength=2.0,
               columnspacing=1.2, bbox_to_anchor=(0.5, -0.075))
    fig.savefig(OUT / "fig2_spectra.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 3: geometry of the impulse, restitution elasticity, simulations
# --------------------------------------------------------------------------- #
def phi_branch(K, r, sgn):
    disc = 1 + K**2 - r**2
    out = np.full_like(K, np.nan, dtype=float)
    ok = disc >= 0
    out[ok] = (-K[ok] * r + sgn * np.sqrt(disc[ok])) / (1 + K[ok] ** 2)
    return out


def elasticity(K, r, sgn):
    disc = 1 + K**2 - r**2
    ph = phi_branch(K, r, sgn)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = sgn * ph / np.sqrt(disc)
    e[~(ph > 0)] = np.nan
    return e


def fig3():
    s2 = load("s2_restitution")
    es = np.array(s2["e"])
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.0),
                             gridspec_kw={"wspace": 0.50, "width_ratios": [1.45, 1.0, 0.95, 0.95]})
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.97)
    # ---- (a) geometry
    ax = axes[0]
    t = np.linspace(0, np.pi, 300)
    ax.fill_between(np.cos(t), 0, np.sin(t), color="#eef1f4", zorder=0)
    ax.plot(np.cos(t), np.sin(t), color=INK, linewidth=1.0, zorder=3)
    ax.axhline(0, color=GREY, linewidth=0.5)
    ax.axvline(0, color=GREY, linewidth=0.5)

    def seg(r, K, col, ls, lw=0.9):
        jj = np.linspace(0, 1.12, 60)
        cc = r + K * jj
        ok = (cc > -1.2) & (cc < 1.75)
        ax.plot(cc[ok], jj[ok], color=col, linewidth=lw, linestyle=ls, zorder=4)

    seg(0.5, 0.0, COL["frozen"], (0, (3, 1.5)))
    seg(0.5, -0.5, COL["frozen"], "-")
    seg(0.5, 1.6, COL["frozen"], (0, (1, 1)))
    seg(1.4, -2.0, COL["none"], "-")
    seg(1.4, -np.sqrt(1.4**2 - 1), COL["none"], (0, (3, 1.5)))
    for r, K, col in ((0.5, 0.0, COL["frozen"]), (0.5, -0.5, COL["frozen"]),
                      (0.5, 1.6, COL["frozen"]), (1.4, -2.0, COL["none"]),
                      (1.4, -np.sqrt(1.4**2 - 1), COL["none"])):
        for sg in (1, -1):
            ph = phi_branch(np.array([K]), r, sg)[0]
            if np.isfinite(ph) and ph > 0:
                ax.plot(r + K * ph, ph, "o", color=col, markersize=3.4, markeredgecolor="white",
                        markeredgewidth=0.4, zorder=6)
    ax.plot([0.5, 1.4], [0, 0], "o", color=INK, markersize=2.6, zorder=6)
    ax.plot(1, 0, "x", color=INK, markersize=4.5, markeredgewidth=0.9, zorder=6)
    ax.text(0.04, 1.10, r"$j=1$", fontsize=6.3, color=COL["frozen"], ha="left")
    ax.text(-0.47, 1.0, r"$j_+$", fontsize=6.3, color=COL["none"], ha="right")
    ax.text(1.10, 0.36, r"$j_-$", fontsize=6.3, color=COL["none"], ha="left")
    ax.text(0.95, 0.80, "fold", fontsize=6.0, color=COL["none"], ha="left")
    ax.text(1.0, -0.08, "grazing", fontsize=5.6, color=INK, ha="center", va="top")
    ax.text(0.47, -0.08, r"$r$", fontsize=6.5, ha="right", va="top")
    ax.text(1.43, -0.08, r"$r$", fontsize=6.5, ha="left", va="top")
    ax.set_xlim(-1.15, 1.70)
    ax.set_ylim(-0.28, 1.28)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\cos\psi=r+Kj$", labelpad=1)
    ax.set_ylabel(r"$j=J/J_{\rm env}=-\sin\psi$", labelpad=1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.text(0.015, 0.985, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    # ---- (b) restitution elasticity
    ax = axes[1]
    K = np.concatenate([-np.logspace(1.6, -3, 600), np.logspace(-3, 1.6, 600)])
    styles = [(0.0, INK), (0.5, COL["frozen"]), (0.9, "#8e44ad"), (1.2, COL["none"])]
    for r, col in styles:
        ax.plot(K, elasticity(K, r, 1), color=col, linewidth=1.0, label=rf"$r={r:g}$")
        if r > 1:
            ax.plot(K, -elasticity(K, r, -1), color=col, linewidth=0.9, linestyle=(0, (3, 1.5)))
    kk = np.logspace(0.5, 1.6, 50)
    ax.plot(kk, 1 / kk**2, color=GREY, linewidth=0.6, linestyle=(0, (1, 1)))
    ax.plot(-kk, 1 / kk**2, color=GREY, linewidth=0.6, linestyle=(0, (1, 1)))
    # device cases of panel (c), at e = 0.8
    for (variant, f, A, _case), mk in zip(s2["cases"], ("o", "o", "D", "D"), strict=True):
        lin = linearize(Model(design_baseline(), NoExcitation(), internal=variant))
        st = impulse_structure(lin, A, 2 * math.pi * f)
        col = COL["frozen"] if variant == "frozen" else COL["none"]
        el = elasticity(np.array([st.K]), st.r, 1)[0]
        ax.plot(st.K, el, mk, color=col, markersize=3.6, markeredgecolor="white",
                markeredgewidth=0.5, zorder=6)
    ax.set_xscale("symlog", linthresh=0.3, linscale=0.8)
    ax.set_yscale("log")
    ax.set_xlim(-40, 40)
    ax.set_ylim(1e-3, 150)
    ax.set_xticks([-10, -1, 0, 1, 10])
    ax.set_xticklabels([r"$-10$", r"$-1$", r"$0$", r"$1$", r"$10$"], fontsize=6.0)
    ax.set_xlabel(r"$K$")
    ax.set_ylabel(r"$|\partial\ln J/\partial\ln b^{-1}|$", labelpad=1)
    ax.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.2, borderaxespad=0.1,
              labelspacing=0.15, ncol=2, columnspacing=0.6, bbox_to_anchor=(1.0, 0.90))
    panel_label(ax, "(b)", x=0.03, y=0.98)
    # ---- (c) simulations: power against restitution
    ax = axes[2]
    style = {"frozen, impact resonance": (COL["frozen"], "-", "o"),
             "frozen, off resonance": (COL["frozen"], (0, (3, 2)), "o"),
             "removed, near impact resonance": (COL["none"], "-", "D"),
             "removed, off resonance": (COL["none"], (0, (3, 2)), "D")}
    labels = {"frozen, impact resonance": r"frozen, 2.105 Hz",
              "frozen, off resonance": r"frozen, 2.6 Hz",
              "removed, near impact resonance": r"removed, 3.25 Hz",
              "removed, off resonance": r"removed, 2.6 Hz"}
    for case, (col, ls, mk) in style.items():
        th = [s2["theory"][f"{case}|{e:g}"] for e in es]
        pt = np.array([t["power"] if t and t["power"] is not None else np.nan for t in th])
        variant = "frozen" if case.startswith("frozen") else "none"
        sims = sorted([x for x in s2["sims"] if x["internal"] == variant
                       and _case_of(s2, x) == case], key=lambda x: x["restitution"])
        ref = next(t["power"] for t, e in zip(th, es, strict=True) if abs(e - 0.8) < 1e-9)
        ax.semilogy(es, pt / ref, color=col, linestyle=ls, linewidth=1.0, label=labels[case])
        for x in sims:
            p1 = abs(x["impacts_per_period"] - 1) < 1e-6
            ax.semilogy(x["restitution"], x["power"] / ref, mk, markersize=3,
                        markerfacecolor=col if p1 else "white", markeredgecolor=col,
                        markeredgewidth=0.6)
    ax.set_xlabel(r"coefficient of restitution $e$")
    ax.set_ylabel(r"$P(e)/P(0.8)$")
    ax.set_ylim(8e-3, 30)
    ax.legend(loc="upper left", frameon=False, handlelength=1.8, fontsize=5.6,
              bbox_to_anchor=(0.10, 1.0), labelspacing=0.2)
    ax.set_xticks([0.4, 0.6, 0.8])
    panel_label(ax, "(c)", x=0.03, y=0.98)
    # ---- (d) removed variant near the fold: P = P_f - 2JB + J^2 C against e
    ax = axes[3]
    s12 = load("s12_fold_and_conversion")["restitution"]["removed_fold"]
    rows = [r for r in s12["rows"] if "J" in r]
    e_d = np.array([r["e"] for r in rows])
    e_min = e_d.min()
    ax.axvspan(0.28, e_min, color="#eef1f4", zorder=0, linewidth=0)
    ax.text(0.5 * (0.28 + e_min), 0.30, "no impacting orbit", fontsize=5.0,
            rotation=90, ha="center", va="center", color=GREY, transform=ax.get_xaxis_transform())
    to_uW = 1e6
    ax.plot(e_d, np.full_like(e_d, s12["P_free"] * to_uW), color=GREY, linewidth=0.9,
            linestyle=(0, (1, 1)), label=r"$P_f$")
    ax.plot(e_d, np.array([r["interference"] for r in rows]) * to_uW, color="#8e44ad",
            linewidth=0.9, linestyle=(0, (3, 1.5)), label=r"$-2JB$")
    ax.plot(e_d, np.array([r["train"] for r in rows]) * to_uW, color=COL["none"], linewidth=1.0,
            label=r"$J^2C$")
    ax.plot(e_d, np.array([r["P"] for r in rows]) * to_uW, color=INK, linewidth=1.3, label=r"$P$")
    sims = sorted([x for x in s2["sims"] if x["internal"] == "none"
                   and _case_of(s2, x) == "removed, near impact resonance"],
                  key=lambda x: x["restitution"])
    for x in sims:
        p1 = abs(x["impacts_per_period"] - 1) < 1e-6
        ax.plot(x["restitution"], x["power"] * to_uW, "D", markersize=3,
                markerfacecolor=INK if p1 else "white", markeredgecolor=INK, markeredgewidth=0.6,
                zorder=6)
    ax.axhline(0, color=GREY, linewidth=0.4)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_ylim(-4, 90)
    ax.set_yticks([-1, 0, 1, 10])
    ax.set_yticklabels([r"$-1$", r"$0$", r"$1$", r"$10$"])
    ax.set_xlim(0.28, 0.97)
    ax.set_xticks([0.4, 0.6, 0.8])
    ax.set_xlabel(r"coefficient of restitution $e$")
    ax.set_ylabel(r"power terms ($\mu$W)", labelpad=0)
    for x_, y_, txt, col, va in ((0.70, 0.62, r"$P_f$", GREY, "bottom"),
                                 (0.62, -1.30, r"$-2JB$", "#8e44ad", "bottom"),
                                 (0.47, 5.0, r"$J^2C$", COL["none"], "bottom"),
                                 (0.66, 2.2, r"$P$", INK, "top")):
        ax.text(x_, y_, txt, color=col, fontsize=6.3, ha="center", va=va)
    panel_label(ax, "(d)", x=0.03, y=0.98)
    fig.savefig(OUT / "fig3_restitution.pdf", dpi=400)
    plt.close(fig)


def _case_of(s2, s):
    for variant, f, A, label in s2["cases"]:
        if s["internal"] == variant and abs(s["f"] - f) < 1e-9 and abs(s["A"] - A) < 1e-12:
            return label
    return None


# --------------------------------------------------------------------------- #
# Fig. 4: contact compliance as e_eff; inertia vs phase
# --------------------------------------------------------------------------- #
def fig4():
    a = load("s7b_mechanisms")["a"]
    g = [r for r in load("s3_gating") if r["valid"]]
    fig, axes = plt.subplots(1, 2, figsize=(W1 * 1.25, 1.95), gridspec_kw={"wspace": 0.6})
    ax = axes[0]
    lim = 6
    ax.plot([-lim, lim], [-lim, lim], color=LIGHT, linewidth=0.6, zorder=0)
    for r in a:
        if not np.isfinite(r["theory_change"]):
            continue
        col = COL["frozen"] if r["variant"] == "frozen" else COL[r["variant"]]
        mk = "o" if r["law"].startswith("PEEK") else "x"
        ax.plot(100 * r["theory_change"], 100 * r["sim_change"], mk, color=col, markersize=3,
                markerfacecolor="none" if mk == "o" else col, markeredgewidth=0.7)
    ax.set_xlim(-6, 1.5)
    ax.set_ylim(-6, 1.5)
    ax.set_xlabel(r"closed form with $e_{\rm eff}$ [\%]", labelpad=1)
    ax.set_ylabel(r"Hertz-contact simulation [\%]", labelpad=1)
    panel_label(ax, "(a)", x=0.05)
    ax = axes[1]
    inert = 100 * np.array([r["inertia_effect"] for r in g])
    kin = 100 * np.array([r["kinematic_effect"] for r in g])
    rng = np.random.default_rng(1)
    for k, vals in enumerate((inert, kin)):
        x = k + 0.12 * rng.standard_normal(vals.size)
        ax.semilogy(x, vals, "o", color=COL["free"], markersize=2.2, alpha=0.8,
                    markeredgewidth=0)
        ax.plot([k - 0.3, k + 0.3], [np.median(vals)] * 2, color=INK, linewidth=1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$M_2(\varphi)\to M_2(0)$", r"$w^-\to0$"], fontsize=6.5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(1e-3, 5e3)
    ax.set_ylabel(r"$|\sum\Delta E_r^{\rm cf}-\sum\Delta E_r|/|\sum\Delta E_r|$ [\%]", labelpad=1,
                  fontsize=6.5)
    panel_label(ax, "(b)", x=0.05)
    fig.savefig(OUT / "fig4_mechanisms.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig1_data()
    fig2()
    fig3()
    fig4()
    print("figures written to", OUT)
