# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S4: theory figures — impact compliance G0 with its poles and zeros, and the gating test."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import COLORS, INK, INK2, LABELS, baseline, style_axes  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import impact_compliance_undamped, linearize, undamped_modes  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"


def compliance_figure():
    dev = baseline()
    s1 = json.loads((OUT / "s1_frequency_sweep.json").read_text())
    ft = np.array(s1["f_theory"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.2]})
    for col, internal in enumerate(("frozen", "free")):
        lin = linearize(Model(dev, NoExcitation(), internal=internal))
        w, p = undamped_modes(lin)
        fs = np.linspace(1.0, 4.2, 6000)
        g0 = np.array([impact_compliance_undamped(lin, 2 * math.pi * f) for f in fs])
        g0n = g0 * lin.m_eff * 2 * math.pi * 2.0  # dimensionless scale (m_eff * Omega_ref)
        g0n[np.abs(g0n) > 8] = np.nan
        ax = axes[0, col]
        ax.plot(fs, g0n, color=COLORS[internal], linewidth=1.4)
        ax.axhline(0, color=INK2, linewidth=0.8)
        for wj in w:
            for m in (1, 2, 3):
                fp = wj / (2 * math.pi * m)
                if fs[0] <= fp <= fs[-1]:
                    ax.axvline(fp, color=INK2, linewidth=0.6, linestyle=":")
        for fr in s1["meta"][internal]["resonances"]:
            ax.plot(fr, 0, marker="o", color=COLORS[internal], markeredgecolor="white",
                    markersize=7, zorder=3)
        ax.set_ylabel("2 m_eff Ω_ref G0")
        ax.set_title(f"{LABELS[internal]}: G0 (dotted: poles ω_j/m; dots: zeros)",
                     fontsize=10, color=INK, loc="left")
        style_axes(ax)
        ax = axes[1, col]
        th = s1["theory"][f"{internal}_0.1"]
        ax.semilogy(ft, np.array(th["any"]) * 1e6, color=INK2, linewidth=0.8, linestyle=":")
        ax.semilogy(ft, np.array(th["valid"]) * 1e6, color=INK, linewidth=1.6)
        sims = [s for s in s1["sims"] if s["internal"] == internal and s["A"] == 0.1 and s["ok"]]
        ax.semilogy([s["f"] for s in sims], [s["power"] * 1e6 for s in sims], marker="o",
                    linestyle="none", markersize=4, color=COLORS[internal],
                    markeredgecolor="white")
        for fr in s1["meta"][internal]["resonances"]:
            ax.axvline(fr, color=COLORS[internal], linewidth=0.8, linestyle="--")
        ax.set_xlabel("forcing frequency [Hz]")
        ax.set_ylabel("power [µW], A = 0.1 m/s²")
        ax.set_ylim(0.05, 500)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "s4_impact_compliance.png", dpi=200)
    fig.savefig(OUT / "s4_impact_compliance.pdf")
    plt.close(fig)


def gating_figure():
    rows = json.loads((OUT / "s3_gating.json").read_text())
    dev = baseline()
    s_adm = (dev.k_short(0) * dev.strain_limit / dev.beam.root_strain_per_deflection
             / (dev.internal.mass * dev.g))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    for r in rows:
        face = COLORS["free"] if r["valid"] else "white"
        ax.loglog(r["kinematic_effect"], max(r["inertia_effect"], 1e-6), marker="o",
                  linestyle="none", markersize=5, markerfacecolor=face,
                  markeredgecolor=COLORS["free"])
    lim = np.array([1e-2, 1e2])
    ax.loglog(lim, lim, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("kinematic effect |ΔE(w→0)| / E")
    ax.set_ylabel("inertia effect |ΔE(M2→M2(0))| / E")
    ax.set_title("(a) per run, m2 free", fontsize=10, color=INK, loc="left")
    style_axes(ax)
    ax = axes[1]
    for r in rows:
        face = COLORS["free"] if r["valid"] else "white"
        ax.plot(r["f"], r["max_abs_phi_deg"], marker="o" if r["A"] == 0.1 else "s",
                linestyle="none", markersize=5, markerfacecolor=face,
                markeredgecolor=COLORS["free"])
    ax.axhline(math.degrees(math.asin(min(s_adm, 1))), color=INK, linewidth=1.2,
               label="strain-admissible swing asin(k x_lim / m2 g)")
    ax.axhline(math.degrees(dev.matched_angle), color=INK2, linewidth=1.0, linestyle="--",
               label="matched angle φ*")
    ax.set_xlabel("forcing frequency [Hz]")
    ax.set_ylabel("max |φ| at impact [deg]")
    ax.set_title("(b) circles A = 0.1, squares A = 0.3 m/s²", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, loc="center right", frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0)
    style_axes(ax)
    fig.text(0.01, 0.01, "filled: valid run; open: violates strain/deflection limits",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "s3_gating.png", dpi=200)
    fig.savefig(OUT / "s3_gating.pdf")
    plt.close(fig)
    return s_adm


if __name__ == "__main__":
    compliance_figure()
    s = gating_figure()
    print(f"strain-admissible swing: s_adm = {s:.4f}, asin = {math.degrees(math.asin(s)):.2f} deg")
