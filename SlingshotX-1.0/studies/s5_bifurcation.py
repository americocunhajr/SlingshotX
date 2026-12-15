# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S5: what happens where the period-one theory fails (free variant, A = 0.1 m/s^2).

(a) Period-one branch: admissibility (gap between impacts) and Floquet multipliers.
(b) Two-impact orbits: semi-analytical solver continued in frequency from a simulation seed.
(c) Full-model continuation sweeps, up and down in frequency (stroboscopic samples).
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
from common import COLORS, INK, INK2, baseline, style_axes  # noqa: E402

from slingshot import HarmonicExcitation, Model, NoExcitation, simulate  # noqa: E402
from slingshot.diagnostics import validity_report  # noqa: E402
from slingshot.linear import linearize, period_one_orbits, periodic_orbit  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
A = 0.1
F_GRID = np.round(np.arange(1.30, 3.0001, 0.01), 4)


def p1_branch(lin):
    rows = []
    for f in np.arange(1.30, 3.40, 0.0025):
        for o in period_one_orbits(lin, A, 2 * math.pi * f):
            lam = o.multipliers[np.argmax(np.abs(o.multipliers))]
            rows.append({"f": float(f), "admissible": o.admissible, "stable": o.stable,
                         "lam_abs": float(abs(lam)), "lam_arg": float(np.angle(lam)),
                         "max_gap": o.max_gap, "power": o.power_load})
    return rows


def classify_transitions(rows):
    """Where the period-one branch changes admissibility, stability or existence, and how.

    Comparisons are made only between neighbouring frequencies that both host a
    single orbit; a change in the number of orbits is reported as a fold.
    """
    by_f = {}
    for r in rows:
        by_f.setdefault(round(r["f"], 6), []).append(r)
    fs = sorted(by_f)
    events = []
    for fa, fb in zip(fs[:-1], fs[1:], strict=True):
        if fb - fa > 0.003:
            continue
        ra, rb = by_f[fa], by_f[fb]
        if len(ra) != len(rb):
            events.append({"f": 0.5 * (fa + fb), "type": f"fold: {len(ra)} -> {len(rb)} orbits"})
            continue
        if len(ra) != 1:
            continue
        a, b = ra[0], rb[0]
        if a["admissible"] != b["admissible"]:
            events.append({"f": 0.5 * (fa + fb),
                           "type": "grazing (gap between impacts touches zero)"})
        if a["stable"] != b["stable"]:
            arg = abs(b["lam_arg"] if b["lam_abs"] > a["lam_abs"] else a["lam_arg"])
            kind = ("period doubling (multiplier -1)" if abs(arg - math.pi) < 1e-3 else
                    "fold (multiplier +1)" if arg < 1e-3 else
                    f"Neimark-Sacker (complex pair, arg {math.degrees(arg):.0f} deg)")
            admissible = a["admissible"] and b["admissible"]
            events.append({"f": 0.5 * (fa + fb),
                           "type": kind + ("" if admissible else " [orbit inadmissible]")})
    # orbit count at the edges of the scanned range
    return events


def two_impact_branch(dev, f_seed, t_seed):
    lin = linearize(Model(dev, NoExcitation(), internal="free"))
    out = []
    for direction in (+1, -1):
        f, t = f_seed, np.array(t_seed)
        while 1.3 <= f <= 3.0:
            o = periodic_orbit(lin, A, 2 * math.pi * f, 1, t)
            if not o.converged or np.any(o.impulses <= 0) or o.n != 2:
                break
            out.append({"f": float(f), "valid": o.valid, "admissible": o.admissible,
                        "stable": o.stable, "power": o.power_load,
                        "lam_abs": float(np.max(np.abs(o.multipliers))),
                        "times": o.times.tolist()})
            f_new = round(f + direction * 0.005, 6)
            t = o.times * f / f_new
            f = f_new
    return sorted(out, key=lambda r: r["f"])


def sweep(dev, freqs):
    rows, y = [], None
    for i, f in enumerate(freqs):
        exc = HarmonicExcitation(A, float(f))
        model = Model(dev, exc, internal="free")
        T = exc.period
        n_per = 160 if i == 0 else 80
        t_eval = T * np.arange(n_per + 1)
        res = simulate(model, n_per * T, y0=y, t_eval=t_eval)
        y = res.y_final.copy()
        y[model.i_ledger:] = 0.0
        t0 = (n_per - 40) * T
        imp = res.impacts_after(t0)
        rep = validity_report(res, t0)
        mask = res.t >= t0 - 1e-12
        rows.append({"f": float(f), "strobe_x": res.y[1][mask].tolist(),
                     "impacts_per_period": imp["t"].size / 40, "power": res.mean_power(t0),
                     "valid": bool(rep["max strain / limit"] <= 1 and rep["max |x| / L_b"] <= 0.1),
                     "phases": ((imp["t"] % T) / T).tolist()})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    dev = baseline()
    lin = linearize(Model(dev, NoExcitation(), internal="free"))
    p1 = p1_branch(lin)
    events = classify_transitions(p1)
    # seed the two-impact branch from a simulation at 1.6 Hz
    exc = HarmonicExcitation(A, 1.6)
    model = Model(dev, exc, internal="free")
    r = simulate(model, 200 * exc.period)
    imp = r.impacts_after(150 * exc.period)
    ph = np.sort(imp["t"] % exc.period)
    seed = [float(np.median(c)) for c in np.array_split(ph, 2)]
    two = two_impact_branch(dev, 1.6, seed)
    up = sweep(dev, F_GRID)
    down = sweep(dev, F_GRID[::-1])
    data = {"p1": p1, "events": events, "two": two, "up": up, "down": down}
    (OUT / "s5_bifurcation.json").write_text(json.dumps(data))
    for ev in events:
        print(f"P1 branch: {ev['type']} at {ev['f']:.4f} Hz")
    v2 = [r for r in two if r["valid"]]
    print(f"two-impact branch: {two[0]['f']:.3f}-{two[-1]['f']:.3f} Hz, valid on "
          f"{len(v2)}/{len(two)} points" if two else "two-impact branch: none")
    plot(data)


def plot(data):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 0.8, 1.3]})
    ax = axes[0]
    for rows, color, label in ((data["up"], COLORS["free"], "sweep up"),
                               (data["down"], COLORS["frozen"], "sweep down")):
        for r in rows:
            xs = np.array(r["strobe_x"]) * 1e3
            ax.plot(np.full(xs.size, r["f"]), xs, ",", color=color, alpha=0.8)
        ax.plot([], [], "o", color=color, markersize=4, label=label)
    ax.set_ylabel("stroboscopic x [mm]")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    style_axes(ax)
    ax = axes[1]
    for rows, color in ((data["up"], COLORS["free"]), (data["down"], COLORS["frozen"])):
        ax.plot([r["f"] for r in rows], [r["impacts_per_period"] for r in rows], "o",
                markersize=2.5, color=color)
    ax.set_ylabel("impacts per period")
    style_axes(ax)
    ax = axes[2]
    for rows, color in ((data["up"], COLORS["free"]), (data["down"], COLORS["frozen"])):
        ax.semilogy([r["f"] for r in rows], [r["power"] * 1e6 for r in rows], "o", markersize=2.5,
                    color=color)
    p1 = sorted(data["p1"], key=lambda r: r["f"])
    f1 = np.array([r["f"] for r in p1])
    pw = np.array([r["power"] for r in p1]) * 1e6
    ok = np.array([r["admissible"] and r["stable"] for r in p1])
    ax.semilogy(f1, np.where(ok, pw, np.nan), color=INK, linewidth=1.6, label="P1 theory, valid")
    ax.semilogy(f1[~ok], pw[~ok], ".", color=INK2, markersize=1.5,
                label="P1 theory, invalid")
    two = data["two"]
    if two:
        f2 = np.array([r["f"] for r in two])
        p2 = np.array([r["power"] for r in two]) * 1e6
        v2 = np.array([r["valid"] for r in two])
        ax.semilogy(f2, np.where(v2, p2, np.nan), color=COLORS["none"], linewidth=2.0,
                    label="two-impact theory, valid")
        ax.semilogy(f2, np.where(~v2, p2, np.nan), color=COLORS["none"], linewidth=0.8,
                    linestyle="--", label="two-impact theory, invalid")
    for ev in data["events"]:
        if "inadmissible" in ev["type"]:
            continue
        for a in axes:
            a.axvline(ev["f"], color=INK2, linewidth=0.5, linestyle="-.")
    ax.set_ylabel("power [µW]")
    ax.set_xlabel("forcing frequency [Hz]")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    style_axes(ax)
    fig.suptitle("m2 free, A = 0.1 m/s²; dash-dot lines: P1 grazing / bifurcations (theory)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "s5_bifurcation.png", dpi=200)
    fig.savefig(OUT / "s5_bifurcation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        data = json.loads((OUT / "s5_bifurcation.json").read_text())
        data["events"] = classify_transitions(data["p1"])
        (OUT / "s5_bifurcation.json").write_text(json.dumps(data))
        for ev in data["events"]:
            print(f"P1 branch: {ev['type']} at {ev['f']:.4f} Hz")
        plot(data)
    else:
        main()
