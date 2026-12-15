# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S12: fold-induced amplification, impulse-to-power conversion and saturation vs backbone.

(a) Removed variant near its fold (3.25 Hz, A = 0.1 m/s^2): impulse, impact phase and the
    three terms of P = P_f - 2 J B + J^2 C against restitution; contrast cases.
(b) Conversion factor eta_imp = M2 T C / Lambda_r of the three variants over the band.
(c) Saturation points: damped G against the conservative G0 and the conservative
    backbone frequency G0(Omega_b) = -Delta0 / J_env(Omega_s).
(d) Restitution sensitivity: geometric factor E(K, r) and dissipative share eps / b.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import baseline  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import (  # noqa: E402
    conversion_factor,
    impact_compliance_undamped,
    impulse_structure,
    linearize,
    period_one_orbits,
    power_decomposition,
    restitution_elasticity,
    undamped_modes,
)

OUT = pathlib.Path(__file__).parent / "out"
TWO_PI = 2.0 * math.pi


def lin_of(internal, **kw):
    return linearize(Model(replace(baseline(), **kw), NoExcitation(), internal=internal))


def restitution_scan(internal, f, A, e_grid):
    rows = []
    om = TWO_PI * f
    for e in e_grid:
        lin = lin_of(internal, restitution=float(e))
        st = impulse_structure(lin, A, om)
        orbs = period_one_orbits(lin, A, om, n_check=3000)
        up = max(orbs, key=lambda o: o.impulse) if orbs else None
        row = {
            "e": float(e),
            "K": st.K,
            "r": st.r,
            "b": st.b,
            "Lambda": st.Lam,
            "J_env": st.J_env,
            "fold_distance": st.fold_distance,
            "eps": (1 - e) / (2 * (1 + e)),
        }
        # impact-free power (same for every e)
        if up is not None:
            pd = power_decomposition(lin, up)
            J = up.impulse
            psi = math.atan2(-J / st.J_env, st.r + st.K * J / st.J_env)  # sin = -j, cos = r + K j
            row.update(
                {
                    "J": J,
                    "j": J / st.J_env,
                    "psi_deg": math.degrees(psi),
                    "valid": bool(up.admissible and up.stable),
                    "P_f": pd["P_f"],
                    "interference": -2 * J * pd["B"],
                    "train": J * J * pd["C"],
                    "P": pd["P"],
                    "B": pd["B"],
                    "C": pd["C"],
                    "elasticity": restitution_elasticity(st.K, st.r, 1),
                    "dlnJ_de": restitution_elasticity(st.K, st.r, 1) / ((1 + e) ** 2 * st.b),
                }
            )
        rows.append(row)
    return rows


def impact_free_power(internal, f, A):
    lin = lin_of(internal)
    from slingshot.linear import harmonic_response

    Z = harmonic_response(lin, A, TWO_PI * f)
    return abs(Z[-1]) ** 2 / (2 * lin.load)


def main():
    OUT.mkdir(exist_ok=True)
    res = {}
    e_grid = np.round(np.arange(0.30, 0.9951, 0.005), 4)
    cases = {
        "removed_fold": ("none", 3.25, 0.1),
        "frozen_resonance": ("frozen", 2.105, 0.03),
        "removed_off": ("none", 2.6, 0.1),
        "frozen_off": ("frozen", 2.6, 0.1),
    }
    res["restitution"] = {}
    for tag, (internal, f, A) in cases.items():
        rows = restitution_scan(internal, f, A, e_grid)
        res["restitution"][tag] = {
            "internal": internal,
            "f": f,
            "A": A,
            "rows": rows,
            "P_free": impact_free_power(internal, f, A),
        }
    # summary of the fold case at the tabulated restitutions
    fold = {round(r["e"], 3): r for r in res["restitution"]["removed_fold"]["rows"]}
    print(
        "removed variant, 3.25 Hz, A=0.1: impact-free power %.3f uW"
        % (res["restitution"]["removed_fold"]["P_free"] * 1e6)
    )
    print(" e     J[mNs]   j     psi    1+K2-r2  P_f    -2JB    J2C     P[uW]  valid  E    dlnJ/de")
    for e in (0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        r = fold.get(round(e, 3))
        if r is None or "J" not in r:
            print(
                f"{e:4.2f}  no impacting orbit "
                f"(1+K2-r2={r['fold_distance'] if r else float('nan'):.3f})"
            )
            continue
        print(
            f"{e:4.2f} {r['J'] * 1e3:7.4f} {r['j']:5.3f} {r['psi_deg']:6.1f}"
            f" {r['fold_distance']:7.4f}"
            f" {r['P_f'] * 1e6:6.3f} {r['interference'] * 1e6:7.3f} {r['train'] * 1e6:7.3f}"
            f" {r['P'] * 1e6:7.3f} {str(r['valid']):5s} {r['elasticity']:5.2f} {r['dlnJ_de']:6.3f}"
        )
    for tag in ("frozen_resonance", "removed_off", "frozen_off"):
        rr = {round(r["e"], 3): r for r in res["restitution"][tag]["rows"]}
        a, b_ = rr[0.4], rr[0.95]
        print(
            tag,
            "J(0.95)/J(0.4) = %.3f  P(0.95)/P(0.4) = %.3f  share eps/b at 0.8 = %.3f  E(0.8)=%.3f"
            % (
                b_["J"] / a["J"],
                b_["P"] / a["P"],
                rr[0.8]["eps"] / rr[0.8]["b"],
                rr[0.8]["elasticity"],
            ),
        )
    a, b_ = fold[0.4], fold[0.95]
    print(
        "removed_fold J(0.95)/J(0.4) = %.3f  P(0.95)/P(0.4) = %.1f  J2C ratio %.1f"
        "  share eps/b at 0.4,0.8: %.3f %.3f"
        % (
            b_["J"] / a["J"],
            b_["P"] / a["P"],
            b_["train"] / a["train"],
            a["eps"] / a["b"],
            fold[0.8]["eps"] / fold[0.8]["b"],
        )
    )

    # (b) conversion factor
    res["conversion"] = {}
    freqs = np.round(np.arange(1.0, 4.2001, 0.01), 4)
    for internal in ("free", "frozen", "none"):
        lin = lin_of(internal)
        rows = []
        for f in freqs:
            c = conversion_factor(lin, TWO_PI * f, n=2000)
            rows.append({"f": float(f), **c})
        etas = np.array([r["eta_imp"] for r in rows])
        res["conversion"][internal] = rows
        print(
            f"eta_imp {internal}: min {etas.min():.3f} max {etas.max():.3f}"
            f" median {np.median(etas):.3f}"
        )
        for f0 in (1.75, 2.1, 2.15, 3.2, 3.21):
            r = rows[int(round((f0 - 1.0) / 0.01))]
            print(f"   f={f0}: eta={r['eta_imp']:.3f} Lambda_r={r['Lambda_r']:.3f}")

    # (c) saturation against the conservative backbone
    res["backbone"] = []
    for internal, A, f_lo, f_hi in (
        ("frozen", 0.1, 2.0, 2.2),
        ("frozen", 0.3, 2.0, 2.2),
        ("none", 0.1, 3.1, 3.3),
        ("none", 0.3, 3.2, 3.4),
    ):
        lin = lin_of(internal)

        def gfun(f, lin=lin, A=A):
            st_ = impulse_structure(lin, A, TWO_PI * f)
            return st_.K + st_.r

        fs = np.linspace(f_lo, f_hi, 401)
        vals = [gfun(f) for f in fs]
        k = next(i for i in range(len(fs) - 1) if vals[i] * vals[i + 1] < 0)
        f_s = brentq(gfun, fs[k], fs[k + 1], xtol=1e-12)
        st = impulse_structure(lin, A, TWO_PI * f_s)
        G0 = impact_compliance_undamped(lin, TWO_PI * f_s)
        target = -abs(lin.gap) / st.J_env
        w, _ = undamped_modes(lin)
        poles = sorted(set(float(wj / n / TWO_PI) for wj in w for n in range(1, 8)))
        lo = max([p for p in poles if p < f_s] + [0.2]) + 1e-9
        hi = min([p for p in poles if p > f_s] + [10.0]) - 1e-9

        def bfun(f, lin=lin, target=target):
            return impact_compliance_undamped(lin, TWO_PI * f) - target

        f_b = brentq(bfun, lo, hi, xtol=1e-12)
        row = {
            "variant": internal,
            "A": A,
            "f_sat": f_s,
            "G": st.G,
            "G0": G0,
            "rel_diff": (st.G - G0) / abs(st.G),
            "f_backbone": f_b,
            "rel_offset": (f_b - f_s) / f_s,
            "Lambda": st.Lam,
            "b": st.b,
        }
        res["backbone"].append(row)
        print(
            f"backbone {internal} A={A}: f_sat={f_s:.4f} G={st.G:.4e} G0={G0:.4e} "
            f"rel diff {row['rel_diff']:+.3f}; conservative backbone at {f_b:.4f} Hz "
            f"({100 * row['rel_offset']:+.2f}%), Lambda={st.Lam:.3f}"
        )
    # reviewer's example
    Lam, e = 10.0, 0.8
    b = Lam + (1 - e) / (2 * (1 + e))
    print("example K=0, Lambda=10, e=0.8: dlnJ/de =", 1.0 / ((1 + e) ** 2 * b))
    (OUT / "s12_fold_and_conversion.json").write_text(json.dumps(res, indent=1))


def plot():
    """SM figure: conversion factor of the three variants over the band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import COLORS, LABELS, style_axes

    res = json.loads((OUT / "s12_fold_and_conversion.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"wspace": 0.32})
    for internal in ("free", "frozen", "none"):
        rows = res["conversion"][internal]
        f = [r["f"] for r in rows]
        axes[0].plot(
            f, [r["eta_imp"] for r in rows], color=COLORS[internal], label=LABELS[internal]
        )
        axes[1].semilogy(f, [r["absorbed_per_J2"] for r in rows], color=COLORS[internal])
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("forcing frequency (Hz)")
    axes[0].set_ylabel(r"$\eta_{\rm imp}=M_2TC/\Lambda_2$")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_xlabel("forcing frequency (Hz)")
    axes[1].set_ylabel(r"$\Lambda_2/M_2$ (kg$^{-1}$)")
    for ax, lab in zip(axes, ("(a)", "(b)"), strict=True):
        style_axes(ax)
        ax.text(0.02, 0.97, lab, transform=ax.transAxes, va="top", fontsize=8)
    fig.savefig(OUT / "s12_conversion.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main()
    plot()
