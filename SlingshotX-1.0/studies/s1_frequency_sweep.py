# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S1: harvested power versus forcing frequency — closed-form theory vs full model.

For each internal-DOF variant and amplitude: the closed-form period-one orbit
(where it exists, is admissible and stable), the undamped impact resonances
(zeros of G0), and steady-state simulations of the full nonlinear model.
"""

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
from common import (  # noqa: E402
    COLORS,
    INK,
    INK2,
    LABELS,
    baseline,
    run_parallel,
    style_axes,
    theory_sweep,
)

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import impact_resonances, linearize, undamped_modes  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
VARIANTS = ("free", "frozen", "none")
AMPLITUDES = (0.1, 0.3)
F_THEORY = np.arange(1.0, 4.2001, 0.005)
F_SIM = np.round(np.arange(1.2, 4.0001, 0.05), 4)


def main():
    OUT.mkdir(exist_ok=True)
    dev = baseline()
    theory, meta = {}, {}
    for internal in VARIANTS:
        lin = linearize(Model(dev, NoExcitation(), internal=internal))
        w, p = undamped_modes(lin)
        meta[internal] = {"mode_f": (w / (2 * math.pi)).tolist(),
                          "p_meff": (p * lin.m_eff).tolist(),
                          "resonances": impact_resonances(lin, 1.0, 4.2).tolist()}
        for A in AMPLITUDES:
            pv, pa = theory_sweep(dev, internal, A, F_THEORY)
            theory[f"{internal}_{A}"] = {"valid": pv.tolist(), "any": pa.tolist()}
    jobs = [{"internal": i, "A": A, "f": float(f)} for i in VARIANTS for A in AMPLITUDES
            for f in F_SIM]
    sims = run_parallel(jobs)
    data = {"f_theory": F_THEORY.tolist(), "theory": theory, "meta": meta, "sims": sims}
    (OUT / "s1_frequency_sweep.json").write_text(json.dumps(data))
    plot(data)


def plot(data):
    ft = np.array(data["f_theory"])
    for A in AMPLITUDES:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
        for ax, internal in zip(axes, VARIANTS, strict=True):
            th = data["theory"][f"{internal}_{A}"]
            pa, pv = np.array(th["any"]), np.array(th["valid"])
            ax.semilogy(ft, pa * 1e6, color=INK2, linewidth=0.8, linestyle=":",
                        label="P1 orbit, unstable or inadmissible")
            ax.semilogy(ft, pv * 1e6, color=INK, linewidth=1.6, label="P1 orbit, valid (theory)")
            sims = [s for s in data["sims"] if s["internal"] == internal and s["A"] == A
                    and s.get("ok")]
            for s in sims:
                p1 = abs(s["impacts_per_period"] - 1) < 1e-6 and s["phase_spread"] < 1e-4
                marker = "o" if p1 else "s"
                face = COLORS[internal] if s["valid"] else "white"
                ax.semilogy(s["f"], max(s["power"], 1e-12) * 1e6, marker=marker, markersize=5,
                            markerfacecolor=face, markeredgecolor=COLORS[internal],
                            markeredgewidth=1.0, linestyle="none")
            for fr in data["meta"][internal]["resonances"]:
                ax.axvline(fr, color=COLORS[internal], linewidth=0.8, linestyle="--", alpha=0.7)
            for fm in data["meta"][internal]["mode_f"]:
                if ft[0] <= fm <= ft[-1]:
                    ax.plot([fm], [0.02], marker="^", color=INK2, markersize=6,
                            linestyle="none")
            ax.set_title(LABELS[internal], fontsize=10, color=INK, loc="left")
            ax.set_xlabel("forcing frequency [Hz]")
            ax.set_ylim(0.01, 1e3)
            style_axes(ax)
        axes[0].set_ylabel("mean power in the load [µW]")
        handles = [
            plt.Line2D([], [], color=INK, linewidth=1.6, label="theory: valid P1 orbit"),
            plt.Line2D([], [], color=INK2, linewidth=0.8, linestyle=":",
                       label="theory: unstable/inadmissible"),
            plt.Line2D([], [], marker="o", color=INK2, linestyle="none",
                       label="simulation: P1"),
            plt.Line2D([], [], marker="s", color=INK2, linestyle="none",
                       label="simulation: other"),
            plt.Line2D([], [], color=INK2, linestyle="--", label="impact resonance G0 = 0"),
            plt.Line2D([], [], marker="^", color=INK2, linestyle="none",
                       label="natural frequency"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
        fig.suptitle(f"A = {A} m/s²  (filled: valid run; open: violates strain/deflection limits)",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        fig.savefig(OUT / f"s1_power_vs_frequency_A{A}.png", dpi=200)
        fig.savefig(OUT / f"s1_power_vs_frequency_A{A}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        plot(json.loads((OUT / "s1_frequency_sweep.json").read_text()))
    else:
        main()
