# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S9: impulse, energy transfer and harvested power along the period-one branch.

For the three variants, over frequency, the exact damped theory gives
* the impulse J, its envelope J_env and the resonance factor Phi = J / J_env,
  with the branch (upper j+ or lower j-) of every stable admissible orbit;
* the receiver energy gain per impact, Delta E_r = -J w_f + J^2 Lambda_r / M2;
* the load power and its exact split P = P_f - 2 J B + J^2 C.
The locations of the maxima of J, Delta E_r / T and P are compared in windows
around each impact resonance.  Simulations of the full model that settle on
one impact per period are re-run to record their impulses and the receiver
energy gain per impact, which are compared with the theory.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import baseline, run_parallel  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import (  # noqa: E402
    energy_decomposition,
    impact_resonances,
    impulse_structure,
    linearize,
    period_one_orbits,
    power_decomposition,
)

OUT = pathlib.Path(__file__).parent / "out"
VARIANTS = ("free", "frozen", "none")
AMPLITUDES = (0.1, 0.3)
F = np.round(np.arange(1.0, 4.2001, 0.0025), 5)


def sweep(internal: str, A: float) -> dict:
    lin = linearize(Model(baseline(), NoExcitation(), internal=internal))
    rows = []
    for f in F:
        om = 2 * math.pi * f
        s = impulse_structure(lin, A, om)
        row = {"f": float(f), "K": s.K, "r": s.r, "Lam": s.Lam, "J_env": s.J_env,
               "j_upper": s.j_upper, "j_lower": s.j_lower, "regime": s.regime, "orbits": []}
        for o in period_one_orbits(lin, A, om, n_check=2000):
            ed = energy_decomposition(lin, o)
            pdx = power_decomposition(lin, o, n=2000)
            j = o.impulse / s.J_env
            branch = "upper" if abs(j - s.j_upper) < 1e-8 * max(1.0, j) else "lower"
            row["orbits"].append({
                "J": o.impulse, "j": j, "branch": branch, "valid": o.valid,
                "admissible": o.admissible, "stable": o.stable,
                "dE_r": ed["dE_r"], "dE_forced": ed["dE_forced"], "dE_train": ed["dE_train"],
                "Lambda_r": ed["Lambda_r"], "P": o.power_load, "P_f": pdx["P_f"],
                "B": pdx["B"], "C": pdx["C"],
                "identity_err_P": abs(pdx["P"] - o.power_load) / max(o.power_load, 1e-30),
                "identity_err_E": abs(ed["dE_r"] - ed["dE_r_direct"])
                / max(abs(ed["dE_r_direct"]), 1e-30)})
        rows.append(row)
    res = impact_resonances(lin, 1.0, 4.2).tolist()
    return {"rows": rows, "resonances": res, "M2_m": lin.m_eff}


def best_valid(row: dict, key: str) -> float:
    vals = [o[key] for o in row["orbits"] if o["valid"]]
    return max(vals) if vals else float("nan")


def maxima_table(data: dict, internal: str, A: float, windows) -> list[dict]:
    rows = data["rows"]
    f = np.array([r["f"] for r in rows])
    out = []
    for lo, hi in windows:
        m = (f >= lo) & (f <= hi)
        if not np.any(m):
            continue
        entry = {"variant": internal, "A": A, "window": [lo, hi]}
        for key, name in (("J", "J"), ("dE_r", "dE"), ("P", "P")):
            vals = np.array([best_valid(r, key) for r in rows])[m]
            if np.all(np.isnan(vals)):
                entry[name] = None
                continue
            k = int(np.nanargmax(vals))
            entry[name] = [float(f[m][k]), float(vals[k])]
        # saturation point K = -r on the valid upper branch, if any
        Kr = np.array([r["K"] + r["r"] for r in rows])[m]
        sgn = np.sign(Kr)
        idx = np.where(np.diff(sgn) != 0)[0]
        entry["K_eq_minus_r"] = [float(f[m][i]) for i in idx]
        out.append(entry)
    return out


def sim_jobs():
    s1 = json.loads((OUT / "s1_frequency_sweep.json").read_text())
    jobs = []
    for s in s1["sims"]:
        if s.get("ok") and abs(s["impacts_per_period"] - 1.0) < 1e-9 and s["phase_spread"] < 1e-4:
            jobs.append({"internal": s["internal"], "A": s["A"], "f": s["f"],
                         "keep_impacts": True})
    return jobs


def main():
    OUT.mkdir(exist_ok=True)
    data, tables = {}, []
    windows = {"frozen": [(1.95, 2.30)], "none": [(3.00, 3.45)],
               "free": [(1.70, 1.90), (1.95, 2.15), (2.62, 2.84)]}
    for internal in VARIANTS:
        for A in AMPLITUDES:
            d = sweep(internal, A)
            data[f"{internal}_{A}"] = d
            tables += maxima_table(d, internal, A, windows[internal])
            print(internal, A, "done", flush=True)
    worst_P = max(o["identity_err_P"] for d in data.values() for r in d["rows"]
                  for o in r["orbits"])
    worst_E = max(o["identity_err_E"] for d in data.values() for r in d["rows"]
                  for o in r["orbits"])
    # simulations: impulses and receiver energy gain per impact
    sims = run_parallel(sim_jobs())
    comp = []
    for s in sims:
        if not s.get("ok") or "impacts" not in s:
            continue
        imp = s["impacts"]
        J_sim = float(np.mean(imp["impulse"]))
        dE_sim = float(np.mean(np.array(imp["ke_receiver_plus"])
                               - np.array(imp["ke_receiver_minus"])))
        lin = linearize(Model(baseline(), NoExcitation(), internal=s["internal"]))
        orbs = [o for o in period_one_orbits(lin, s["A"], 2 * math.pi * s["f"]) if o.valid]
        if not orbs:
            continue
        o = min(orbs, key=lambda o: abs(o.impulse - J_sim))
        ed = energy_decomposition(lin, o)
        comp.append({"internal": s["internal"], "A": s["A"], "f": s["f"], "J_sim": J_sim,
                     "J_th": o.impulse, "dE_sim": dE_sim, "dE_th": ed["dE_r"],
                     "P_sim": s["power"], "P_th": o.power_load, "valid": s["valid"]})
    errJ = [abs(c["J_th"] - c["J_sim"]) / c["J_sim"] for c in comp]
    errE = [abs(c["dE_th"] - c["dE_sim"]) / abs(c["dE_sim"]) for c in comp]
    summary = {"identity_max_rel_err_P": worst_P, "identity_max_rel_err_E": worst_E,
               "n_sim_compared": len(comp),
               "J_err_median": float(np.median(errJ)), "J_err_max": float(np.max(errJ)),
               "dE_err_median": float(np.median(errE)), "dE_err_max": float(np.max(errE)),
               "maxima": tables}
    (OUT / "s9_energy_power.json").write_text(json.dumps(
        {"f": F.tolist(), "data": data, "sim_comparison": comp, "summary": summary}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
