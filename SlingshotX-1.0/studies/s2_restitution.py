# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S2: restitution sensitivity at and away from impact resonance.

Theory: J = (1+e) m_eff V_h / ((1-e)/2 + (1+e) Lambda), K = (1+e) m_eff Omega G / (same),
with Lambda = 1/2 + m_eff H >= 0 the impact-damping number.  At an impact resonance
(G ~ 0, K ~ 0) the impulse grows with e; far from it (|K| >> 1) J -> |D|/|G|, independent
of e.  Checked against steady simulations of the full model.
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
from common import COLORS, INK, INK2, LABELS, baseline, run_parallel, style_axes  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import best_valid_orbit, linearize, period_one_orbits  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
E_VALUES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CASES = [  # (variant, f [Hz], A [m/s^2], tag)
    ("frozen", 2.105, 0.03, "frozen, impact resonance"),
    ("frozen", 2.6, 0.1, "frozen, off resonance"),
    ("none", 3.25, 0.1, "removed, near impact resonance"),
    ("none", 2.6, 0.1, "removed, off resonance"),
]


def theory(dev, internal, f, A, e):
    lin = linearize(Model(replace(dev, restitution=e), NoExcitation(), internal=internal))
    orbs = period_one_orbits(lin, A, 2 * math.pi * f)
    o = best_valid_orbit(lin, A, 2 * math.pi * f)
    if not orbs:
        return None
    o0 = orbs[0]
    lam = 0.5 + lin.m_eff * o0.admittance_H
    den = (1 - e) / 2 + (1 + e) * lam
    K = (1 + e) * lin.m_eff * 2 * math.pi * f * o0.admittance_G / den
    nan = float("nan")
    return {"power": o.power_load if o else nan, "impulse": o.impulse if o else nan,
            "Lambda": lam, "K": K}


def main():
    OUT.mkdir(exist_ok=True)
    dev = baseline()
    jobs, th = [], {}
    for internal, f, A, tag in CASES:
        for e in E_VALUES:
            th[f"{tag}|{e}"] = theory(dev, internal, f, A, e)
            jobs.append({"internal": internal, "f": f, "A": A, "restitution": e,
                         "periods": 260, "transient": 200})
    sims = run_parallel(jobs)
    data = {"cases": CASES, "e": E_VALUES, "theory": th, "sims": sims}
    (OUT / "s2_restitution.json").write_text(json.dumps(data, default=float))
    plot(data)


def plot(data):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    e = np.array(data["e"])
    styles = {0: "-", 1: "--"}
    for ci, (internal, f, A, tag) in enumerate(data["cases"]):
        ax = axes[0] if internal == "frozen" else axes[1]
        p_th = np.array([(data["theory"][f"{tag}|{x}"] or {}).get("power", np.nan) for x in e])
        sims = [s for s in data["sims"] if s["internal"] == internal and s["f"] == f
                and s["A"] == A and s.get("ok")]
        p_sim = np.array([s["power"] for s in sorted(sims, key=lambda s: s["restitution"])])
        valid = np.array([s["valid"] for s in sorted(sims, key=lambda s: s["restitution"])])
        ref_idx = list(e).index(0.8)
        ref = p_sim[ref_idx]
        ls = styles[ci % 2]
        ax.plot(e, p_th / ref, color=COLORS[internal], linestyle=ls, linewidth=1.6,
                label=f"{tag} (theory, {f} Hz)")
        ax.plot(e[valid], p_sim[valid] / ref, marker="o", linestyle="none", markersize=5,
                color=COLORS[internal], markeredgecolor="white")
        ax.plot(e[~valid], p_sim[~valid] / ref, marker="o", linestyle="none", markersize=5,
                markerfacecolor="white", markeredgecolor=COLORS[internal])
    for ax, internal in zip(axes, ("frozen", "none"), strict=True):
        ax.set_xlabel("restitution coefficient e")
        ax.set_ylabel("power / power at e = 0.8")
        ax.set_title(LABELS[internal], fontsize=10, color=INK, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        style_axes(ax)
    fig.text(0.01, 0.01, "lines: closed-form P1 theory; dots: full-model simulations "
             "(open: invalid run)", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "s2_restitution.png", dpi=200)
    fig.savefig(OUT / "s2_restitution.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
