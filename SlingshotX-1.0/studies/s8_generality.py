# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S8: do interlacing and the restitution signature hold across designs?

Random feasible designs (seed fixed).  For each design and internal-DOF variant:
  * zeros of the load-corrected impact compliance G0 in a band around the modes;
  * local maxima of the period-one impulse J(Omega) of the exact damped theory
    (large forcing, so the gap does not truncate the peaks);
  * impulse ratio J(e=0.95)/J(e=0.5) at each G0 zero and at the first point towards
    the next pole where |K(e=0.5)| >= 5 (off resonance).
Full-model spot checks on a subset of designs follow (period-one runs only).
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
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import COLORS, INK, INK2, style_axes  # noqa: E402

from slingshot import (  # noqa: E402
    HarmonicExcitation,
    Model,
    NoExcitation,
    design_baseline,
    simulate,
)
from slingshot.linear import (  # noqa: E402
    best_valid_orbit,
    impact_compliance_loaded,
    linearize,
    loaded_modes,
    period_one_orbits,
)

OUT = pathlib.Path(__file__).parent / "out"
SEED = 20261212
N_DESIGNS = 200
A_THEORY = 3.0  # large: removes gap truncation; the linear theory scales with A


def sample_design(rng):
    for _ in range(100):
        try:
            return design_baseline(
                mu1=float(rng.uniform(0.3, 5.0)), mu2=float(rng.uniform(0.2, 4.0)),
                lambda_g=float(rng.uniform(0.1, 0.85)),
                striker_arm=float(rng.uniform(20e-3, 60e-3)),
                internal_arm=float(rng.uniform(20e-3, 60e-3)),
                restitution=float(rng.uniform(0.5, 0.95)),
                zeta_beam=float(rng.uniform(0.002, 0.02)),
                zeta_pivots=float(rng.uniform(0.002, 0.02)))
        except ValueError:
            continue
    raise RuntimeError("no feasible design found")


def impulse(lin, omega):
    orbs = period_one_orbits(lin, A_THEORY, omega, n_check=4)
    return max((o.impulse for o in orbs), default=np.nan)


def k_value(lin, omega):
    """K of the closed form (uses the exact damped admittances)."""
    T = 2 * math.pi / omega
    Phi = expm(lin.A * T)
    w = np.linalg.solve(np.eye(lin.n) - Phi, Phi @ lin.b)
    G, H = float(lin.c_pos @ w), float(lin.c_vel @ w)
    e, me = lin.restitution, lin.m_eff
    lam = 0.5 + me * H
    return (1 + e) * me * omega * G / ((1 - e) / 2 + (1 + e) * lam), G


def analyse(dev, internal):
    model = Model(dev, NoExcitation(), internal=internal)
    lin = linearize(model)
    w, _ = loaded_modes(lin, model)
    f_modes = w / (2 * math.pi)
    lo, hi = 0.6 * min(f_modes), 1.3 * max(f_modes)
    poles = sorted({fm / k for fm in f_modes for k in range(1, 400) if lo < fm / k < hi})
    fundamentals = [fm for fm in f_modes if lo < fm < hi]
    fs = np.linspace(lo, hi, 900)
    g0 = np.array([impact_compliance_loaded(lin, model, 2 * math.pi * f) for f in fs])
    zeros = []
    for i in range(fs.size - 1):
        if g0[i] < 0 < g0[i + 1]:  # G0 increases through its zeros (Prop. 5)
            zeros.append(brentq(lambda f: impact_compliance_loaded(lin, model, 2 * math.pi * f),
                                fs[i], fs[i + 1], xtol=1e-12))
    J = np.array([impulse(lin, 2 * math.pi * f) for f in fs])
    peaks = [fs[i] for i in range(1, fs.size - 1)
             if np.isfinite(J[i - 1:i + 2]).all() and J[i] > J[i - 1] and J[i] >= J[i + 1]]
    counts = [sum(a < z < b for z in zeros) for a, b in zip(poles[:-1], poles[1:], strict=True)
              if b - a > 2 * (fs[1] - fs[0])]
    lin_e = {e: linearize(Model(replace(dev, restitution=e), NoExcitation(), internal=internal))
             for e in (0.5, 0.95)}
    rows = []
    for z in zeros:
        near = [p for p in peaks if abs(p - z) < 0.15 * z]
        err = min((abs(p - z) / z for p in near), default=np.nan)
        # zero of the exact damped G nearby (increasing crossing)
        gz = np.nan
        grid = np.linspace(0.9 * z, 1.1 * z, 81)
        gv = np.array([k_value(lin, 2 * math.pi * f)[1] for f in grid])
        for i in range(grid.size - 1):
            if gv[i] < 0 < gv[i + 1]:
                gz = grid[i] - gv[i] * (grid[i + 1] - grid[i]) / (gv[i + 1] - gv[i])
                break
        err_d = min((abs(p - gz) / gz for p in near), default=np.nan) if np.isfinite(gz) \
            else np.nan
        ratio_on = impulse(lin_e[0.95], 2 * math.pi * z) / impulse(lin_e[0.5], 2 * math.pi * z)
        # off resonance: first frequency towards the next pole with |K(e=0.5)| >= 5
        right = min([p for p in poles if p > z], default=hi)
        ratio_off, k_off = np.nan, np.nan
        for f in np.linspace(z, right, 60)[1:-1]:
            kk, _ = k_value(lin_e[0.5], 2 * math.pi * f)
            if abs(kk) >= 5:
                j95 = impulse(lin_e[0.95], 2 * math.pi * f)
                j50 = impulse(lin_e[0.5], 2 * math.pi * f)
                if np.isfinite(j95) and np.isfinite(j50):
                    ratio_off, k_off = j95 / j50, kk
                break
        k_on, _ = k_value(lin_e[0.5], 2 * math.pi * z)
        left = max([p for p in poles if p < z], default=lo)
        is_fund = any(abs(left - fm) < 1e-9 for fm in fundamentals) and (
            right >= hi or any(abs(right - fm) < 1e-9 for fm in fundamentals))
        rows.append({"zero": z, "fundamental": bool(is_fund), "damped_zero": gz,
                     "peak_error": err, "peak_error_damped": err_d,
                     "ratio_on": ratio_on, "ratio_off": ratio_off, "K_on": k_on, "K_off": k_off})
    return {"zeros": rows, "interlacing_counts": counts}


def spot_check(dev, internal):
    model0 = Model(dev, NoExcitation(), internal=internal)
    lin = linearize(model0)
    w, _ = loaded_modes(lin, model0)
    out = []
    for f in np.linspace(0.7, 1.3, 7) * (w.min() / (2 * math.pi)):
        o = best_valid_orbit(lin, 0.1, 2 * math.pi * f)
        if o is None:
            continue
        exc = HarmonicExcitation(0.1, float(f))
        res = simulate(Model(dev, exc, internal=internal), 150 * exc.period)
        imp = res.impacts_after(100 * exc.period)
        if imp["t"].size != 50 or np.std(imp["t"] % exc.period) > 1e-6 * exc.period:
            continue
        out.append(abs(res.mean_power(100 * exc.period) - o.power_load) / o.power_load)
        if len(out) >= 2:
            break
    return out


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    designs = [sample_design(rng) for _ in range(N_DESIGNS)]
    results = []
    for k, dev in enumerate(designs):
        for internal in ("free", "frozen"):
            r = analyse(dev, internal)
            r.update({"design": k, "variant": internal, "mu1": dev.mu1, "mu2": dev.mu2,
                      "lambda_g": dev.lambda_g(0), "e": dev.restitution})
            results.append(r)
    spots = []
    for k in range(0, N_DESIGNS, N_DESIGNS // 12):
        for internal in ("free", "frozen"):
            spots += spot_check(designs[k], internal)
    data = {"seed": SEED, "results": results, "spot_errors": spots}
    (OUT / "s8_generality.json").write_text(json.dumps(data, default=float))
    summarise(data)
    plot(data)


def summarise(data):
    zs = [z for r in data["results"] for z in r["zeros"]]
    err = np.array([z["peak_error"] for z in zs])
    on = np.array([z["ratio_on"] for z in zs])
    off = np.array([z["ratio_off"] for z in zs])
    counts = np.array([c for r in data["results"] for c in r["interlacing_counts"]])
    print(f"designs x variants: {len(data['results'])}; impact resonances analysed: {len(zs)}")
    print(f"interlacing: intervals with exactly one zero: {np.mean(counts == 1):.4f} "
          f"({counts.size} intervals)")
    ok = np.isfinite(err)
    print(f"impulse peak found within 15%: {ok.mean():.3f}; peak-to-zero error median "
          f"{np.median(err[ok]):.4f}, 90th pct {np.percentile(err[ok], 90):.4f}")
    fund = np.array([z["fundamental"] for z in zs])
    for tag, sel in (("fundamental-interval zeros", fund), ("subharmonic zeros", ~fund)):
        e_sel = err[sel & ok]
        if e_sel.size:
            print(f"  {tag}: n={sel.sum()}, peak found {np.mean(ok[sel]):.3f}, error median "
                  f"{np.median(e_sel):.4f}, 90th pct {np.percentile(e_sel, 90):.4f}")
    kon = np.abs(np.array([z["K_on"] for z in zs]))
    print(f"|K| at G0 zeros (exact damped, e = 0.5): median {np.median(kon):.3f}; off-resonance "
          f"points with |K| >= 5 found for {np.mean(np.isfinite(off)):.3f} of zeros")
    errd = np.array([z["peak_error_damped"] for z in zs])
    okd = np.isfinite(errd)
    print(f"vs exact damped G zero: found {okd.mean():.3f}; error median "
          f"{np.median(errd[okd]):.4f}, 90th pct {np.percentile(errd[okd], 90):.4f}")
    good = np.isfinite(on) & np.isfinite(off)
    print(f"restitution ratio J(0.95)/J(0.5): on-resonance median {np.median(on[good]):.2f} "
          f"(10th pct {np.percentile(on[good], 10):.2f}); off-resonance median "
          f"{np.median(off[good]):.3f} (90th pct {np.percentile(off[good], 90):.3f}); "
          f"on > off in {np.mean(on[good] > off[good]):.3f} of cases")
    sp = np.array(data["spot_errors"])
    if sp.size:
        print(f"full-model spot checks (period-one runs): n={sp.size}, median power error "
              f"{np.median(sp):.4f}, max {np.max(sp):.4f}")


def plot(data):
    zs = [z for r in data["results"] for z in r["zeros"]]
    err = np.array([z["peak_error"] for z in zs])
    on = np.array([z["ratio_on"] for z in zs])
    off = np.array([z["ratio_off"] for z in zs])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    e = err[np.isfinite(err)]
    ax.hist(np.log10(np.maximum(e, 1e-5)), bins=40, color=COLORS["free"], edgecolor="white")
    ax.set_xlabel("log10 |f_peak − f_G0=0| / f_G0=0")
    ax.set_ylabel("impact resonances")
    ax.set_title("(a) peak location vs G0 zero", fontsize=10, color=INK, loc="left")
    style_axes(ax)
    ax = axes[1]
    good = np.isfinite(on) & np.isfinite(off)
    bins = np.linspace(0, max(4.0, np.percentile(on[good], 95)), 50)
    ax.hist(off[good], bins=bins, color=INK2, alpha=0.8, label="off resonance, |K| ≥ 5")
    ax.hist(on[good], bins=bins, color=COLORS["frozen"], alpha=0.8, label="at G0 = 0")
    ax.set_xlabel("impulse ratio J(e = 0.95) / J(e = 0.5)")
    ax.set_ylabel("count")
    ax.set_title("(b) restitution signature", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "s8_generality.png", dpi=200)
    fig.savefig(OUT / "s8_generality.pdf")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(json.loads((OUT / "s8_generality.json").read_text()))
    else:
        main()
