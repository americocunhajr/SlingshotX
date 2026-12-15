# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S7b: mechanisms behind the robustness deviations found in S7.

(a) Compliant contact: in the period-one regime, does the change in power equal
    the closed-form prediction with e replaced by the measured e_eff?
(b) Irregular regimes (free variant, 2.1 and 3.0 Hz): S7 averages over 50 periods;
    repeat with 500-period averages.
(c) FE receiver: Galerkin truncation (1, 2, 3, all modes), mesh refinement and the
    damping ratio of the second beam mode, to separate mode-shape, impulse
    partition and higher-mode memory effects; impulse fraction into mode 1.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import replace

import numpy as np

from slingshot import HarmonicExcitation, Model, NoExcitation, design_baseline, simulate
from slingshot.compliant import ContactLaw, simulate_compliant
from slingshot.fe import beam_matrices, fe_linear_system
from slingshot.linear import linearize, period_one_orbits

OUT = pathlib.Path(__file__).parent / "out"
A = 0.1


def p1_power(lin, f):
    orbits = [o for o in period_one_orbits(lin, A, 2 * math.pi * f, 1000)
              if o.admissible and o.stable]
    return orbits[0].power_load if orbits else float("nan")


def part_a(dev):
    rows = json.loads((OUT / "s7_robustness.json").read_text())["contact"]
    out = []
    for r in rows:
        if r["newton"] < 1e-6:
            continue
        for law in ("PEEK pad", "steel pad"):
            e_eff = r[law + " e_eff"]
            if e_eff == 0.0:
                continue
            p = [p1_power(linearize(Model(replace(dev, restitution=e), NoExcitation(),
                                          internal=r["variant"])), r["f"])
                 for e in (dev.restitution, e_eff)]
            out.append({"variant": r["variant"], "f": r["f"], "law": law, "e_eff": e_eff,
                        "theory_change": p[1] / p[0] - 1, "sim_change": r[law] / r["newton"] - 1})
    return out


def part_b(dev):
    radius = (3 * dev.striker.mass / (4 * math.pi * 7850)) ** (1 / 3)
    laws = {"PEEK pad": ContactLaw.hertz_sphere_on_flat(radius, 200e9, 0.3, 3.6e9, 0.38,
                                                         dev.restitution),
            "steel pad": ContactLaw.hertz_sphere_on_flat(radius, 200e9, 0.3, 200e9, 0.3,
                                                          dev.restitution)}
    out = []
    for f in (2.1, 3.0):
        exc = HarmonicExcitation(A, f)
        model = Model(dev, exc, internal="free")
        T = exc.period
        row = {"f": f, "newton": simulate(model, 700 * T).mean_power(200 * T)}
        for name, law in laws.items():
            row[name] = simulate_compliant(model, law, 700 * T).result.mean_power(200 * T)
        out.append(row)
        print(f"(b) {f} Hz done", flush=True)
    return out


def curve(lin, f):
    vals = []
    for x in f:
        o = [o.power_load for o in period_one_orbits(lin, A, 2 * math.pi * x, 1000) if o.valid]
        vals.append(o[0] if o else np.nan)
    return np.array(vals)


def part_c(dev):
    f = np.round(np.arange(1.9, 3.4, 0.01), 4)
    out = {}
    for v in ("none", "frozen", "free"):
        cases = {"ritz": linearize(Model(dev, NoExcitation(), internal=v))}
        for n in (1, 2, 3):
            cases[f"fe_{n}_modes"] = fe_linear_system(dev, v, 16, n_modes=n)[0]
        for n_el in (8, 16, 32):
            cases[f"fe_nel{n_el}"] = fe_linear_system(dev, v, n_el)[0]
        for z2 in (0.03, 0.1):
            cases[f"fe_zeta2_{z2}"] = fe_linear_system(dev, v, 16, zeta_2=z2)[0]
        res = {}
        for k, lin in cases.items():
            a = curve(lin, f)
            i = int(np.nanargmax(a))
            res[k] = {"f_peak": float(f[i]), "p_peak": float(a[i]), "m_eff": float(lin.m_eff)}
        Kb, Mb, _ = beam_matrices(dev, v, 16)
        Mt = Mb.copy()
        Mt[-2, -2] += dev.tip_mass + (dev.internal.mass if v != "none" else 0.0)
        w2, V = np.linalg.eig(np.linalg.solve(Mt, Kb))
        V = V[:, np.argsort(w2.real)].real
        V = V / np.sqrt(np.einsum("ij,ik,kj->j", V, Mt, V))
        res["mode1_impulse_fraction"] = float(V[-2, 0] ** 2 / np.linalg.inv(Mt)[-2, -2])
        out[v] = res
        print(f"(c) {v} done", flush=True)
    return out


def main():
    dev = design_baseline()
    data = {"a": part_a(dev), "c": part_c(dev), "b": part_b(dev)}
    (OUT / "s7b_mechanisms.json").write_text(json.dumps(data, indent=1))
    print("(a) compliant contact as effective restitution (period-one cases):")
    for r in data["a"]:
        print(f"   {r['variant']:6s} {r['f']:.1f} Hz {r['law']:9s} e_eff {r['e_eff']:.4f}: "
              f"theory {100 * r['theory_change']:+.2f}%  simulation {100 * r['sim_change']:+.2f}%")
    print("(b) 500-period averages, free variant:")
    for r in data["b"]:
        print(f"   {r['f']} Hz: Newton {1e6 * r['newton']:.3f}, PEEK {1e6 * r['PEEK pad']:.3f},"
              f" steel {1e6 * r['steel pad']:.3f} uW")
    print("(c) FE receiver, peak of the valid period-one power curve (A = 0.1 m/s^2):")
    for v, res in data["c"].items():
        print(f"   {v}: impulse fraction into beam mode 1 = {res['mode1_impulse_fraction']:.4f}")
        for k, r in res.items():
            if isinstance(r, dict):
                print(f"      {k:14s} f_peak {r['f_peak']:.2f} Hz,"
                      f" P_peak {1e6 * r['p_peak']:7.2f} uW, m_eff {1e3 * r['m_eff']:.3f} g")


if __name__ == "__main__":
    main()
