# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S8c: exact restitution law of the period-one impulse.

From the closed form (Supplemental Material, Secs. S5 and S7), with
S = sqrt(|D|^2 (1+K^2) - Delta0^2),
the positive impulse root is J = (K/G) (S - K Delta0) / (1 + K^2), i.e.

    J |G| / |D| = F(K; r) = |K| (sqrt(1 + K^2 - r^2) - K r) / (1 + K^2),  r = Delta0/|D|.

G, D and Delta0 do not depend on e; K does, through
K_e = (1+e) m_eff Omega G / ((1-e)/2 + (1+e) Lambda).  Hence the restitution
ratio is J(e1)/J(e2) = F(kappa K; r) / F(K; r) with K = K_{e2} and
kappa = K_{e1}/K_{e2}, a function of Lambda only.  For r -> 0 and Lambda -> 0 this
is the universal curve kappa0 sqrt(1+K^2)/sqrt(1+kappa0^2 K^2), kappa0 = 13 for
(e1, e2) = (0.95, 0.5).

This script (i) checks the identity against the period-one solver on random
designs and frequencies, (ii) overlays the r = 0 curves on the S8b scatter.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import replace

import matplotlib
import numpy as np
from scipy.linalg import expm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import COLORS, INK, INK2, style_axes  # noqa: E402
from s8_generality import A_THEORY, SEED, sample_design  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import linearize, period_one_orbits  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
E1, E2 = 0.95, 0.5


def F(K, r):
    return np.abs(K) * (np.sqrt(1 + K**2 - r**2) - K * r) / (1 + K**2)


def kappa(lam, e1=E1, e2=E2):
    def gain(e):
        return (1 + e) / ((1 - e) / 2 + (1 + e) * lam)

    return gain(e1) / gain(e2)


def ingredients(lin, omega):
    T = 2 * math.pi / omega
    Phi = expm(lin.A * T)
    w = np.linalg.solve(np.eye(lin.n) - Phi, Phi @ lin.b)
    G, H = float(lin.c_pos @ w), float(lin.c_vel @ w)
    Z = np.linalg.solve(1j * omega * np.eye(lin.n) - lin.A, lin.B_f * A_THEORY)
    D = abs(complex(lin.c_pos @ Z))
    lam = 0.5 + lin.m_eff * H
    e, me = lin.restitution, lin.m_eff
    K = (1 + e) * me * omega * G / ((1 - e) / 2 + (1 + e) * lam)
    return G, D, lam, K


def check(n_samples=400):
    rng = np.random.default_rng(SEED + 1)
    errs, rows = [], []
    while len(errs) < n_samples:
        dev = sample_design(rng)
        internal = rng.choice(["free", "frozen"])
        lins = {e: linearize(Model(replace(dev, restitution=e), NoExcitation(),
                                   internal=internal)) for e in (E1, E2)}
        f = rng.uniform(1.0, 6.0)
        om = 2 * math.pi * f
        J = {}
        for e, lin in lins.items():
            orbs = period_one_orbits(lin, A_THEORY, om, n_check=4)
            J[e] = max((o.impulse for o in orbs), default=np.nan)
        if not (np.isfinite(J[E1]) and np.isfinite(J[E2])):
            continue
        G, D, lam, K = ingredients(lins[E2], om)
        r = lins[E2].gap / D
        pred = F(kappa(lam) * K, r) / F(K, r)
        j_pred = F(K, r) * D / abs(G)
        errs.append(max(abs(pred / (J[E1] / J[E2]) - 1), abs(j_pred / J[E2] - 1)))
        rows.append((K, lam, r, J[E1] / J[E2], pred))
    return np.array(errs), np.array(rows)


def plot():
    pts = np.array(json.loads((OUT / "s8b_restitution_collapse.json").read_text())["points"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogx(np.maximum(pts[:, 0], 1e-3), pts[:, 1], ".", color=COLORS["free"], markersize=2,
                alpha=0.4, label="exact damped theory, random designs")
    K = np.logspace(-3, 1.5, 300)
    for lam, ls in ((0.0, "-"), (0.05, "--"), (0.2, ":")):
        ax.semilogx(K, F(kappa(lam) * K, 0.0) / F(K, 0.0), color=INK, linestyle=ls,
                    linewidth=1.2, label=f"F(κK; 0)/F(K; 0), Λ = {lam:g}")
    ax.axhline(1.0, color=INK2, linewidth=0.6)
    ax.set_ylim(0.9, 8)
    ax.set_xlabel("|K| at e = 0.5")
    ax.set_ylabel("impulse ratio J(0.95) / J(0.5)")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "s8c_restitution_law.png", dpi=200)
    fig.savefig(OUT / "s8c_restitution_law.pdf")
    plt.close(fig)


def main():
    errs, rows = check()
    print(f"identity check on {len(errs)} random (design, variant, frequency) samples: "
          f"max relative error {errs.max():.2e}, median {np.median(errs):.2e}")
    print(f"Lambda range {rows[:, 1].min():.3g}-{rows[:, 1].max():.3g}, "
          f"r range {rows[:, 2].min():.3g}-{rows[:, 2].max():.3g}")
    (OUT / "s8c_restitution_law.json").write_text(json.dumps(
        {"max_error": float(errs.max()), "median_error": float(np.median(errs)),
         "rows": rows.tolist()}))
    plot()


if __name__ == "__main__":
    main()
