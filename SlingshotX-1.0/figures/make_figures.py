"""Figures 2-4 of the article, from the saved study outputs.

Reads the saved study outputs in ``studies/out`` (no re-simulation) plus a few
closed-form evaluations, and writes vector PDFs next to this script.
Run from the package root (SlingshotX-1.0):  python figures/make_figures.py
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
from slingshot.linear import impact_compliance_undamped, linearize  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "studies" / "out"
OUT = pathlib.Path(__file__).resolve().parent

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
# Fig. 2: impact compliance and harvested power
# --------------------------------------------------------------------------- #
def fig2():
    s1 = load("s1_frequency_sweep")
    ft = np.array(s1["f_theory"])
    dev = design_baseline()
    fg = np.linspace(1.15, 4.25, 6000)
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.55), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.55], "hspace": 0.06,
                                          "wspace": 0.08})
    for c, v in enumerate(("free", "frozen", "none")):
        meta = s1["meta"][v]
        lin = linearize(Model(dev, NoExcitation(), internal=v))
        g0 = np.array([2 * lin.m_eff * 2 * math.pi * f
                       * impact_compliance_undamped(lin, 2 * math.pi * f) for f in fg])
        g0[np.r_[False, np.abs(np.diff(g0)) > 6]] = np.nan  # break at the poles
        poles = sorted({fm / k for fm in meta["mode_f"] for k in range(1, 60)
                        if fg[0] < fm / k < fg[-1]})
        zeros = [z for z in meta["resonances"] if fg[0] < z < fg[-1]]
        ax = axes[0, c]
        for p in poles:
            ax.axvline(p, color=LIGHT, linewidth=0.5, linestyle=(0, (2, 2)), zorder=0)
        ax.axhline(0, color=GREY, linewidth=0.5)
        ax.plot(fg, g0, color=COL[v], linewidth=1.0)
        ax.plot(zeros, np.zeros(len(zeros)), "o", color=COL[v], markersize=3.2,
                markeredgecolor="white", markeredgewidth=0.5, zorder=5)
        ax.set_ylim(-4.2, 4.2)
        ax.set_yticks([-4, 0, 4])
        ax.set_title(NAME[v], loc="left", pad=3)
        if c == 0:
            ax.set_ylabel(r"$2m_*\Omega G_0$")
        else:
            ax.tick_params(labelleft=False)
        # power
        ax = axes[1, c]
        for z in zeros:
            ax.axvline(z, color=COL[v], linewidth=0.6, linestyle=(0, (4, 2)), alpha=0.55,
                       zorder=0)
        th = s1["theory"][f"{v}_0.1"]
        p_any = np.array(th["any"], float) * 1e6
        p_val = np.array(th["valid"], float) * 1e6
        ax.semilogy(ft, p_any, color=GREY, linewidth=0.6, linestyle=(0, (1, 1.2)))
        ax.semilogy(ft, p_val, color=INK, linewidth=1.2)
        sims = [s for s in s1["sims"] if s["internal"] == v and s["A"] == 0.1 and s.get("ok")]
        for s in sims:
            p1 = abs(s["impacts_per_period"] - 1) < 1e-6 and s["phase_spread"] < 1e-4
            kw = dict(markersize=2.8, markeredgewidth=0.6, zorder=4)
            if p1:
                ax.semilogy(s["f"], s["power"] * 1e6, "o", color=COL[v], **kw)
            else:
                ax.semilogy(s["f"], s["power"] * 1e6, "s", markerfacecolor="white",
                            markeredgecolor=COL[v], **kw)
        if v == "free":  # multi-impact theory (Sec. S9): two-impact branch, period-two orbit
            two = load("s5_bifurcation")["two"]
            f2 = np.array([r["f"] for r in two])
            p2 = np.array([r["power"] if r["valid"] else np.nan for r in two]) * 1e6
            ax.semilogy(f2, p2, color=INK, linewidth=1.6, linestyle=(0, (5, 1.5, 1, 1.5)), zorder=5)
            ax.semilogy(1.82, 168.6, "*", color=INK, markersize=6, zorder=6)
        for fm in meta["mode_f"]:
            if fg[0] < fm < fg[-1]:
                ax.plot(fm, 1.6e-2, "^", color=INK, markersize=4, zorder=5)
        ax.set_ylim(1e-2, 4e2)
        ax.set_xlim(fg[0], fg[-1])
        ax.set_xlabel(r"forcing frequency $\Omega/2\pi$ [Hz]")
        if c == 0:
            ax.set_ylabel(r"power in the load [$\mu$W]")
        else:
            ax.tick_params(labelleft=False)
    h = [plt.Line2D([], [], color=INK, linewidth=1.2),
         plt.Line2D([], [], color=GREY, linewidth=0.6, linestyle=(0, (1, 1.2))),
         plt.Line2D([], [], marker="o", color=GREY, linestyle="none", markersize=3),
         plt.Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor=GREY,
                    linestyle="none", markersize=3),
         plt.Line2D([], [], marker="^", color=INK, linestyle="none", markersize=4),
         plt.Line2D([], [], color=GREY, linewidth=0.6, linestyle=(0, (4, 2))),
         plt.Line2D([], [], color=INK, linewidth=1.6, linestyle=(0, (5, 1.5, 1, 1.5))),
         plt.Line2D([], [], marker="*", color=INK, linestyle="none", markersize=6)]
    lab = ["theory, one impact per period", "theory, unstable or inadmissible",
           "simulation, one impact per period", "simulation, other",
           "natural frequency", r"impact resonance $G_0=0$",
           "theory, two impacts per period", "theory, six impacts per two periods"]
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, handlelength=2.0,
               columnspacing=1.6, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(OUT / "fig2_spectra.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 3: restitution signature and law
# --------------------------------------------------------------------------- #
def F(K, r):
    return np.abs(K) * (np.sqrt(1 + K**2 - r**2) - K * r) / (1 + K**2)


def kappa(lam, e1=0.95, e2=0.5):
    def gain(e):
        return (1 + e) / ((1 - e) / 2 + (1 + e) * lam)
    return gain(e1) / gain(e2)


def fig3():
    s2 = load("s2_restitution")
    es = np.array(s2["e"])
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.24})
    ax = axes[0]
    style = {"frozen, impact resonance": (COL["frozen"], "-", "o"),
             "frozen, off resonance": (COL["frozen"], (0, (3, 2)), "o"),
             "removed, near impact resonance": (COL["none"], "-", "D"),
             "removed, off resonance": (COL["none"], (0, (3, 2)), "D")}
    labels = {"frozen, impact resonance": r"frozen, at resonance ($|K|<0.06$)",
              "frozen, off resonance": r"frozen, off resonance ($|K|>4.6$)",
              "removed, near impact resonance": r"removed, near resonance ($|K|<1.4$)",
              "removed, off resonance": r"removed, off resonance ($|K|>3.1$)"}
    for case, (col, ls, mk) in style.items():
        th = [s2["theory"][f"{case}|{e:g}"] for e in es]
        pt = np.array([t["power"] if t and t["power"] is not None else np.nan for t in th])
        variant = "frozen" if case.startswith("frozen") else "none"
        sims = sorted([s for s in s2["sims"] if s["internal"] == variant
                       and _case_of(s2, s) == case], key=lambda s: s["restitution"])
        ref = next(t["power"] for t, e in zip(th, es, strict=True) if abs(e - 0.8) < 1e-9)
        ax.semilogy(es, pt / ref, color=col, linestyle=ls, linewidth=1.0, label=labels[case])
        for s in sims:
            p1 = abs(s["impacts_per_period"] - 1) < 1e-6
            ax.semilogy(s["restitution"], s["power"] / ref, mk, markersize=3,
                        markerfacecolor=col if p1 else "white", markeredgecolor=col,
                        markeredgewidth=0.6)
    ax.set_xlabel(r"coefficient of restitution $e$")
    ax.set_ylabel(r"$P(e)/P(0.8)$")
    ax.set_ylim(8e-3, 80)
    ax.legend(loc="upper left", bbox_to_anchor=(0.07, 1.0), frameon=False, handlelength=2.2,
              fontsize=6.5)
    panel_label(ax, "(a)")
    ax = axes[1]
    pts = np.array(load("s8b_restitution_collapse")["points"])
    ax.semilogx(np.maximum(pts[:, 0], 1e-3), pts[:, 1], ".", color=COL["free"], markersize=1.2,
                alpha=0.35, rasterized=True)
    K = np.logspace(-3, 1.5, 400)
    for lam, ls in ((0.0, "-"), (0.05, (0, (4, 2))), (0.2, (0, (1, 1.2)))):
        ax.semilogx(K, F(kappa(lam) * K, 0.0) / F(K, 0.0), color=INK, linestyle=ls,
                    linewidth=0.9, label=rf"$\Lambda={lam:g}$")
    ax.axhline(1, color=GREY, linewidth=0.5)
    ax.set_ylim(0.9, 7.5)
    ax.set_xlim(1e-3, 30)
    ax.set_xlabel(r"$|K|$ at $e=0.5$")
    ax.set_ylabel(r"$\hat J(0.95)/\hat J(0.5)$")
    ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=2.2,
              title=r"$\gamma\,\Phi(\gamma K;0)/\Phi(K;0)$", title_fontsize=6.5)
    panel_label(ax, "(b)")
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
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.75), gridspec_kw={"wspace": 0.55})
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
    ax.set_xticklabels([r"$M_2(\varphi)$", r"$w^-$"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(1e-3, 5e3)
    ax.set_ylabel(r"change in delivered energy [\%]", labelpad=1)
    panel_label(ax, "(b)", x=0.05)
    fig.savefig(OUT / "fig4_mechanisms.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    print("figures written to", OUT)
