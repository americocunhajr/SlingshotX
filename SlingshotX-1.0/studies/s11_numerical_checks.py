# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S11: numerical checks requested in review.

Parts (run all, or name them on the command line):

accounting   classify the 342 runs of S1 against the theory (stable, admissible
             period-one orbit or not) and list the disagreements;
admissible   re-decide admissibility of every theory point of S1 with the
             analytical gap maxima and count changes;
adaptive     re-run every S1 case with an adaptive steady-state criterion based on
             the full stroboscopic state (periodic) or on block means (irregular);
basins       random initial conditions near the principal resonances;
tolerance    convergence of impact phase, impulse and power with the tolerance;
floquet      multipliers of the full nonlinear model by finite differences of its
             stroboscopic map, against the closed form;
strain       strain-feasible performance of the three configurations.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import baseline  # noqa: E402

from slingshot import HarmonicExcitation, Model, NoExcitation, simulate  # noqa: E402
from slingshot.diagnostics import is_valid, validity_report  # noqa: E402
from slingshot.linear import harmonic_response, linearize, period_one_orbits  # noqa: E402
from slingshot.simulate import SolverOptions  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
S1 = OUT / "s1_frequency_sweep.json"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def lin_of(internal):
    return linearize(Model(baseline(), NoExcitation(), internal=internal))


def theory_status(internal, A, f, n_check=4000):
    orbs = period_one_orbits(lin_of(internal), A, 2 * math.pi * f, n_check=n_check)
    valid = [o for o in orbs if o.valid]
    return {"n_roots": len(orbs), "n_valid": len(valid),
            "adm": [o.admissible for o in orbs], "stab": [o.stable for o in orbs],
            "P_valid": [o.power_load for o in valid], "J_valid": [o.impulse for o in valid]}


def orbit_samples(lin, orbit, n=2000):
    """States along one period of a closed-form orbit, starting just after the impact."""
    T = 2 * math.pi / orbit.omega
    Z = harmonic_response(lin, orbit.amplitude, orbit.omega)
    zf = orbit.z_plus - np.real(Z * np.exp(1j * orbit.omega * orbit.t_impact))
    E = expm(lin.A * (T / n))
    out = np.empty((n + 1, lin.n))
    for k in range(n + 1):
        out[k] = np.real(Z * np.exp(1j * orbit.omega * (orbit.t_impact + k * T / n))) + zf
        zf = E @ zf
    return out


def classify_strobe(Y, scale, tol=1e-6, m_max=8):
    """Smallest m such that the stroboscopic sequence Y (rows) is m-periodic to tol."""
    if Y.shape[0] < 2 * m_max + 2:
        return None, np.inf
    for m in range(1, m_max + 1):
        d = np.max(np.abs(Y[-m_max - 1:] - Y[-m_max - 1 - m:-m]) / scale)
        if d < tol:
            return m, d
    return None, float(np.max(np.abs(Y[-1] - Y[-2]) / scale))


def adaptive_run(args):
    """Integrate in blocks of 100 periods until the stroboscopic state is periodic
    (relative change < 1e-6 between m-shifted samples, m <= 8) or, for
    non-periodic motion, until the mean power of two consecutive blocks agrees
    within 1%; at most ``max_periods``."""
    internal, A, f = args["internal"], args["A"], args["f"]
    dev = baseline()
    exc = HarmonicExcitation(amplitude=A, frequency=f)
    model = Model(dev, exc, internal=internal)
    T = exc.period
    n_core = 2 * model.ndof + 1
    scale = model.scales()[:n_core]
    y0 = args.get("y0")
    y = model.state() if y0 is None else np.concatenate([np.asarray(y0), np.zeros(
        model.n_state - n_core)])
    block, max_periods = args.get("block", 100), args.get("max_periods", 1000)
    strobe, powers, impacts = [], [], []
    t0, status, m = 0.0, "unconverged", None
    for blk in range(max_periods // block):
        t_eval = t0 + T * np.arange(block + 1)
        try:
            res = simulate(model, t0 + block * T, y0=y, t0=t0, t_eval=t_eval)
        except Exception as err:  # noqa: BLE001
            return {**_key(args), "ok": False, "error": repr(err)}
        strobe.append(res.y[:n_core, 1:].T)
        powers.append(res.mean_power(t0))
        impacts.append(res.impacts["t"].size)
        y = res.y_final.copy() if res.y_final.size else res.y[:, -1].copy()
        y[n_core:] = 0.0
        t0 += block * T
        Y = np.vstack(strobe)
        m, d = classify_strobe(Y, scale)
        if m is not None:
            status = f"period-{m}"
            break
        if blk >= 2 and abs(powers[-1] - powers[-2]) <= 0.01 * max(powers[-1], 1e-30):
            status = "statistical"
            break
    # measurement window after convergence: 60 further periods from the final state
    n_meas = 60
    try:
        meas = simulate(model, t0 + n_meas * T, y0=y, t0=t0)
    except Exception as err:  # noqa: BLE001
        return {**_key(args), "ok": False, "error": repr(err)}
    count = meas.impacts["t"].size
    n_imp = round(count * m / n_meas) / m if m else count / n_meas
    rep = validity_report(meas, meas.t_start)
    return {**_key(args), "ok": True, "status": status, "m": m, "periods": int(t0 / T),
            "power": meas.mean_power(t0), "impacts_per_period": n_imp, "valid": is_valid(rep),
            "strain": rep["max strain / limit"]}


def _key(args):
    return {k: args[k] for k in ("internal", "A", "f", "tag") if k in args}


# --------------------------------------------------------------------------- #
# parts
# --------------------------------------------------------------------------- #
def part_accounting():
    s1 = json.loads(S1.read_text())
    rows = []
    for s in s1["sims"]:
        th = theory_status(s["internal"], s["A"], s["f"])
        p1 = bool(s.get("ok") and abs(s["impacts_per_period"] - 1) < 1e-9
                  and s["phase_spread"] < 1e-4)
        kind = ("P1" if p1 else "non-impacting" if s.get("impacts_per_period", 0) == 0
                else "other")
        rows.append({"internal": s["internal"], "A": s["A"], "f": s["f"], "sim": kind,
                     "sim_power": s.get("power"), "sim_valid": s.get("valid"),
                     "impacts_per_period": s.get("impacts_per_period"),
                     "theta_max": s.get("theta_max"), **th})
    tab = {}
    for r in rows:
        key = f"{r['sim']}|{'valid' if r['n_valid'] else 'none'}"
        tab[key] = tab.get(key, 0) + 1
    disagree = [r for r in rows if (r["sim"] == "P1") != (r["n_valid"] > 0)]
    return {"table": tab, "n": len(rows), "disagreements": disagree, "rows": rows}


def part_admissible():
    s1 = json.loads(S1.read_text())
    F = np.array(s1["f_theory"])
    changes, total = [], 0
    for key, th in s1["theory"].items():
        internal, A = key.rsplit("_", 1)
        A = float(A)
        old = np.isfinite(np.array(th["valid"], dtype=float))
        lin = lin_of(internal)
        for i, f in enumerate(F):
            orbs = period_one_orbits(lin, A, 2 * math.pi * f)
            new = any(o.valid for o in orbs)
            total += 1
            if new != bool(old[i]):
                changes.append({"case": key, "f": float(f), "old": bool(old[i]), "new": new})
    return {"points": total, "changes": changes}


def part_adaptive():
    s1 = json.loads(S1.read_text())
    jobs = [{"internal": s["internal"], "A": s["A"], "f": s["f"]} for s in s1["sims"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(adaptive_run, jobs, chunksize=2))
    old = {(s["internal"], s["A"], s["f"]): s for s in s1["sims"]}
    comp = []
    for r in res:
        o = old[(r["internal"], r["A"], r["f"])]
        if not r.get("ok") or not o.get("ok"):
            continue
        p1_old = abs(o["impacts_per_period"] - 1) < 1e-9 and o["phase_spread"] < 1e-4
        p1_new = r["status"] == "period-1" and abs(r["impacts_per_period"] - 1) < 1e-9
        comp.append({**r, "power_200": o["power"], "p1_200": bool(p1_old), "p1_new": p1_new,
                     "dP": (r["power"] - o["power"]) / max(o["power"], 1e-30)})
    return {"runs": comp,
            "status_counts": {s: sum(c["status"] == s for c in comp)
                              for s in sorted({c["status"] for c in comp})},
            "p1_changed": [c for c in comp if c["p1_200"] != c["p1_new"]],
            "periods_median": float(np.median([c["periods"] for c in comp])),
            "periods_max": int(max(c["periods"] for c in comp)),
            "dP_p1_max": float(max(abs(c["dP"]) for c in comp if c["p1_200"] and c["p1_new"]))}


BASIN_CASES = [("frozen", 0.1, 2.10), ("none", 0.1, 3.20), ("free", 0.1, 2.04),
               ("free", 0.1, 1.82), ("frozen", 0.1, 2.60)]
BASIN_CASES_2 = [("frozen", 0.1, 3.25), ("frozen", 0.1, 1.60), ("none", 0.1, 2.30)]


def part_basins(n_ic=40, seed=7, cases=None):
    cases = BASIN_CASES if cases is None else cases
    rng = np.random.default_rng(seed)
    jobs = []
    for internal, A, f in cases:
        model = Model(baseline(), HarmonicExcitation(A, f), internal=internal)
        for k in range(n_ic):
            while True:
                th = rng.uniform(-0.25, 0.05)
                x = rng.uniform(-4e-3, 2e-3)
                ph = rng.uniform(-0.3, 0.3) if model.ndof == 3 else 0.0
                thd = rng.uniform(-1.0, 1.0)
                xd = rng.uniform(-0.05, 0.05)
                phd = rng.uniform(-1.0, 1.0) if model.ndof == 3 else 0.0
                y = model.state(th, x, ph, thd, xd, phd, 0.0)
                if model.gap(y) < -1e-5:
                    break
            n_core = 2 * model.ndof + 1
            jobs.append({"internal": internal, "A": A, "f": f, "tag": k,
                         "y0": y[:n_core].tolist(), "max_periods": 800})
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(adaptive_run, jobs, chunksize=2))
    summary = []
    for internal, A, f in cases:
        rs = [r for r in res if r.get("ok") and r["internal"] == internal and r["f"] == f]
        th = theory_status(internal, A, f)
        cats = {}
        for r in rs:
            if r["impacts_per_period"] == 0:
                c = "non-impacting"
            elif r["status"] == "period-1" and abs(r["impacts_per_period"] - 1) < 1e-9:
                c = "P1"
            elif r["status"].startswith("period"):
                c = f"{r['status']}, {r['impacts_per_period']:.2f} impacts/T"
            else:
                c = r["status"]
            cats[c] = cats.get(c, 0) + 1
        p1p = [r["power"] for r in rs if r["status"] == "period-1"
               and abs(r["impacts_per_period"] - 1) < 1e-9]
        summary.append({"internal": internal, "A": A, "f": f, "n": len(rs), "categories": cats,
                        "theory_P_valid": th["P_valid"],
                        "P1_power_range": [min(p1p), max(p1p)] if p1p else None})
    return {"summary": summary, "runs": res}


def part_tolerance():
    cases = [("frozen", 0.1, 2.10), ("none", 0.1, 3.20), ("free", 0.1, 2.20)]
    out = []
    for internal, A, f in cases:
        exc = HarmonicExcitation(A, f)
        model = Model(baseline(), exc, internal=internal)
        T = exc.period
        ref = None
        rows = []
        for rtol in (1e-12, 1e-10, 1e-8, 1e-6):
            res = simulate(model, 200 * T, options=SolverOptions(rtol=rtol, atol_factor=rtol))
            imp = res.impacts_after(140 * T)
            q = {"rtol": rtol, "phase": float(np.mean(imp["t"] % T) / T),
                 "J": float(np.mean(imp["impulse"])), "P": res.mean_power(140 * T),
                 "n_imp": int(imp["t"].size), "nfev": res.nfev,
                 "ledger": validity_report(res, 140 * T)["ledger residual (relative)"]}
            rows.append(q)
            if ref is None:
                ref = q
        for q in rows:
            q["d_phase"] = abs(q["phase"] - ref["phase"])
            q["d_J"] = abs(q["J"] - ref["J"]) / ref["J"]
            q["d_P"] = abs(q["P"] - ref["P"]) / ref["P"]
        lin = lin_of(internal)
        o = [o for o in period_one_orbits(lin, A, 2 * math.pi * f) if o.valid][0]
        out.append({"case": [internal, A, f], "rows": rows,
                    "theory": {"phase": float(o.t_impact / T), "J": o.impulse,
                               "P": o.power_load}})
    return out


def part_floquet():
    cases = [("frozen", 0.1, 2.10), ("frozen", 0.1, 2.60), ("none", 0.1, 3.20),
             ("free", 0.1, 2.20)]
    out = []
    for internal, A, f in cases:
        exc = HarmonicExcitation(A, f)
        model = Model(baseline(), exc, internal=internal)
        T = exc.period
        n_core = 2 * model.ndof + 1
        lin = lin_of(internal)
        o = [o for o in period_one_orbits(lin, A, 2 * math.pi * f) if o.valid][0]
        # converge onto the orbit, then take the stroboscopic point half a period after impact
        res = simulate(model, 600 * T)
        imp = res.impacts_after(590 * T)
        t_imp = float(imp["t"][-1])
        t_s = res.t_end + ((t_imp + 0.5 * T - res.t_end) % T)
        if t_s - res.t_end < 1e-6 * T:
            t_s += T
        res2 = simulate(model, t_s, y0=res.y_final, t0=res.t_end)
        y_star = res2.y_final.copy()
        y_star[n_core:] = 0.0

        def strobe(y, model=model, t_s=t_s, T=T, n_core=n_core):
            r = simulate(model, t_s + T, y0=y, t0=t_s, t_eval=np.array([t_s, t_s + T]))
            out_ = r.y_final.copy() if r.y_final.size else r.y[:, -1].copy()
            return out_[:n_core], r.impacts["t"].size

        F0, n0 = strobe(y_star)
        scale = model.scales()[:n_core]
        Jac = np.empty((n_core, n_core))
        for i in range(n_core):
            h = 1e-6 * scale[i]
            yp, ym = y_star.copy(), y_star.copy()
            yp[i] += h
            ym[i] -= h
            Fp, npl = strobe(yp)
            Fm, nmi = strobe(ym)
            Jac[:, i] = (Fp - Fm) / (2 * h)
        mu_fd = np.linalg.eigvals(Jac)
        mu_th = o.multipliers
        fd_sorted = sorted(mu_fd, key=lambda z: -abs(z))
        th_sorted = sorted(mu_th, key=lambda z: -abs(z))
        out.append({"case": [internal, A, f], "fixed_point_defect":
                    float(np.max(np.abs(F0 - y_star[:n_core]) / scale)),
                    "impacts_per_map": int(n0),
                    "mu_fd": [[float(z.real), float(z.imag)] for z in fd_sorted],
                    "mu_th": [[float(z.real), float(z.imag)] for z in th_sorted],
                    "max_abs_fd": float(abs(fd_sorted[0])),
                    "max_abs_th": float(abs(th_sorted[0]))})
    return out


def part_strain():
    dev = baseline()
    x_lim = dev.strain_limit / dev.beam.root_strain_per_deflection
    F = np.round(np.arange(1.0, 4.2001, 0.005), 4)
    s1 = json.loads(S1.read_text())
    out = []
    for internal in ("free", "frozen", "none"):
        lin = lin_of(internal)
        for A in (0.1, 0.3):
            P_ok, f_ok = [], []
            for f in F:
                orbs = [o for o in period_one_orbits(lin, A, 2 * math.pi * f, n_check=1000)
                        if o.valid]
                best = None
                for o in orbs:
                    zs = orbit_samples(lin, o, 1000)
                    if np.max(np.abs(zs[:, 1])) <= x_lim:
                        best = max(best or 0.0, o.power_load)
                if best is not None:
                    P_ok.append(best)
                    f_ok.append(float(f))
            P_ok = np.array(P_ok)
            sims = [s for s in s1["sims"] if s["internal"] == internal and s["A"] == A
                    and s.get("ok") and s["valid"]]
            ps = max(sims, key=lambda s: s["power"]) if sims else None
            df = 0.005
            out.append({
                "internal": internal, "A": A,
                "theory_best": [float(np.max(P_ok)), f_ok[int(np.argmax(P_ok))]]
                if P_ok.size else None,
                "theory_band_10uW_Hz": float(np.sum(P_ok >= 10e-6) * df),
                "theory_band_half_Hz": float(np.sum(P_ok >= 0.5 * P_ok.max()) * df)
                if P_ok.size else 0.0,
                "sim_best": [ps["power"], ps["f"], ps["impacts_per_period"]] if ps else None,
                "sim_band_10uW_Hz": 0.05 * sum(s["power"] >= 10e-6 for s in sims)})
    return out


def part_basins2():
    return part_basins(cases=BASIN_CASES_2, seed=11)


PARTS = {"basins2": part_basins2, "accounting": part_accounting, "admissible": part_admissible,
         "adaptive": part_adaptive, "basins": part_basins, "tolerance": part_tolerance,
         "floquet": part_floquet, "strain": part_strain}


def main():
    names = sys.argv[1:] or list(PARTS)
    path = OUT / "s11_numerical_checks.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        print("running", name, flush=True)
        data[name] = PARTS[name]()
        path.write_text(json.dumps(data, default=float))
        print("done", name, flush=True)


if __name__ == "__main__":
    main()
