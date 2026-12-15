# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S10: one-to-one matching of impact resonances and impulse maxima.

Same 200 random designs as S8 (seed 20261212), free and frozen variants.  For
every interval between consecutive poles f_j/n of the load-corrected,
undamped impact compliance G0 (contact-active modes only, p_j > 0):

* the zero of G0 is found by bracketed root finding between the two poles
  (Proposition S3 guarantees exactly one);
* the impulse of the exact damped theory (upper branch) is evaluated on a
  uniform grid of the interval and every local maximum is refined by bounded
  maximisation;
* each zero is matched to the nearest maximum in its own interval; the offset
  is reported relative to the frequency and to the interval width (local pole
  spacing); maxima without a zero partner and zeros without a maximum are
  counted;
* the zero crossings of the exact damped G in the interval are classified by
  the sign of their slope, with the impact-damping number at each.

The forcing is A = 3 m/s^2 with the 1 mm gap, i.e. small gap ratios r; by the
similarity of the linear theory this is the same as a gap of 1/30 mm at
A = 0.1 m/s^2.  A second pass at A = 0.3 m/s^2 shows the finite-gap shift.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from s8_generality import N_DESIGNS, SEED, sample_design  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import impulse_structure, linearize, loaded_modes, memory  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"
N_GRID = 80  # samples per pole interval


def g0_loaded(w, p, omega):
    return float(np.sum(p / (2.0 * w) / np.tan(math.pi * w / omega)))


def j_upper(lin, A, omega):
    s = impulse_structure(lin, A, omega)
    j = s.j_upper
    return s.J_env * j if (np.isfinite(j) and j > 0) else np.nan, s


def analyse(args):
    k, internal, A = args
    rng = np.random.default_rng(SEED)
    designs = [sample_design(rng) for _ in range(N_DESIGNS)]
    dev = designs[k]
    model = Model(dev, NoExcitation(), internal=internal)
    lin = linearize(model)
    w, p = loaded_modes(lin, model)
    active = p > 1e-12 * p.sum()
    w, p = w[active], p[active]
    f_modes = w / (2 * math.pi)
    lo, hi = 0.6 * f_modes.min(), 1.3 * f_modes.max()
    poles_all = [(fm / n, j, n) for j, fm in enumerate(f_modes) for n in range(1, 400)
                 if lo < fm / n < hi]
    poles_all.sort()
    # merge coincident poles (relative distance < 1e-9)
    poles, coincident = [], 0
    for item in poles_all:
        if poles and abs(item[0] - poles[-1][0]) < 1e-9 * item[0]:
            coincident += 1
            continue
        poles.append(item)
    intervals = []
    for (a, _ja, na), (b, _jb, nb) in zip(poles[:-1], poles[1:], strict=True):
        eps = 1e-10 * (b - a)
        fz = brentq(lambda f: g0_loaded(w, p, 2 * math.pi * f), a + eps, b - eps, xtol=1e-14,
                    maxiter=500)
        # monotonicity check of G0 on a fine grid (guards the implementation)
        fg = np.linspace(a + 1e-6 * (b - a), b - 1e-6 * (b - a), 400)
        g = np.array([g0_loaded(w, p, 2 * math.pi * f) for f in fg])
        monotone = bool(np.all(np.diff(g) > 0))
        # impulse on the interval, local maxima refined
        fs = np.linspace(a, b, N_GRID + 2)[1:-1]
        J = np.array([j_upper(lin, A, 2 * math.pi * f)[0] for f in fs])
        maxima = []
        for i in range(fs.size):
            left = J[i - 1] if i > 0 else -np.inf
            right = J[i + 1] if i < fs.size - 1 else -np.inf
            if np.isfinite(J[i]) and J[i] > left and J[i] >= right:
                lo_i = fs[i - 1] if i > 0 else a + 1e-6 * (b - a)
                hi_i = fs[i + 1] if i < fs.size - 1 else b - 1e-6 * (b - a)

                def neg(f):
                    v = j_upper(lin, A, 2 * math.pi * f)[0]
                    return -v if np.isfinite(v) else 0.0

                res = minimize_scalar(neg, bounds=(lo_i, hi_i), method="bounded",
                                      options={"xatol": 1e-9 * fz})
                fm = float(res.x)
                Jm, s = j_upper(lin, A, 2 * math.pi * fm)
                edge = (i == 0) or (i == fs.size - 1)
                maxima.append({"f": fm, "J": float(Jm), "Phi": float(s.j_upper), "K": s.K,
                               "r": s.r, "edge": bool(edge)})
        # saturation point K = -r on the grid
        sat = []
        Kr = []
        for f in fs:
            s = impulse_structure(lin, A, 2 * math.pi * f)
            Kr.append(s.K + s.r)
        Kr = np.array(Kr)
        for i in range(fs.size - 1):
            if Kr[i] < 0 <= Kr[i + 1] or Kr[i] > 0 >= Kr[i + 1]:
                sat.append(float(fs[i] - Kr[i] * (fs[i + 1] - fs[i]) / (Kr[i + 1] - Kr[i])))
        # damped G zero crossings, by slope sign
        fd = np.linspace(a, b, 202)[1:-1]
        Gd = np.array([memory(lin, 2 * math.pi * f)[2] for f in fd])
        crossings = []
        for i in range(fd.size - 1):
            if np.sign(Gd[i]) != np.sign(Gd[i + 1]):
                fc = float(fd[i] - Gd[i] * (fd[i + 1] - fd[i]) / (Gd[i + 1] - Gd[i]))
                _, _, _, H = memory(lin, 2 * math.pi * fc)
                crossings.append({"f": fc, "slope": int(np.sign(Gd[i + 1] - Gd[i])),
                                  "Lambda": 0.5 + lin.m_eff * H})
        # one-to-one match: nearest interior maximum to the zero
        interior = [m for m in maxima if not m["edge"]]
        match = min(interior, key=lambda m: abs(m["f"] - fz)) if interior else None
        intervals.append({
            "a": a, "b": b, "zero": fz, "monotone": monotone,
            "fundamental_left": na == 1, "fundamental_right": nb == 1,
            "maxima": maxima, "n_interior_maxima": len(interior),
            "match": match,
            "offset_rel": (match["f"] - fz) / fz if match else None,
            "offset_width": (match["f"] - fz) / (b - a) if match else None,
            "saturation": sat, "damped_crossings": crossings})
    return {"design": k, "variant": internal, "A": A, "coincident_poles": coincident,
            "n_modes_active": int(active.sum()), "intervals": intervals}


def summarise(results, A):
    iv = [i for r in results if r["A"] == A for i in r["intervals"]]
    n = len(iv)
    matched = [i for i in iv if i["match"] is not None]
    rel = np.array([abs(i["offset_rel"]) for i in matched])
    wid = np.array([abs(i["offset_width"]) for i in matched])
    extra = sum(max(i["n_interior_maxima"] - 1, 0) for i in iv)
    fund = [i for i in matched if i["fundamental_left"] and i["fundamental_right"]]
    sub = [i for i in matched if not (i["fundamental_left"] and i["fundamental_right"])]
    per_design = []
    for r in results:
        if r["A"] != A or not r["intervals"]:
            continue
        m = [abs(i["offset_width"]) for i in r["intervals"] if i["match"] is not None]
        per_design.append({"frac_matched": len(m) / len(r["intervals"]),
                           "median_width_offset": float(np.median(m)) if m else np.nan})
    pd_frac = np.array([d["frac_matched"] for d in per_design])
    pd_med = np.array([d["median_width_offset"] for d in per_design])
    pos = [c for i in iv for c in i["damped_crossings"] if c["slope"] > 0]
    neg = [c for i in iv for c in i["damped_crossings"] if c["slope"] < 0]
    phi = np.array([i["match"]["Phi"] for i in matched])
    sat_dist = []
    for i in matched:
        if i["saturation"]:
            s = min(i["saturation"], key=lambda x: abs(x - i["match"]["f"]))
            sat_dist.append(abs(i["match"]["f"] - s) / (i["b"] - i["a"]))
    sat_dist = np.array(sat_dist)
    return {
        "A": A, "systems": len([r for r in results if r["A"] == A]), "intervals": n,
        "all_monotone": all(i["monotone"] for i in iv),
        "coincident_poles": int(sum(r["coincident_poles"] for r in results if r["A"] == A)),
        "matched_fraction": len(matched) / n, "unmatched_zeros": n - len(matched),
        "extra_maxima": int(extra),
        "rel_offset_median": float(np.median(rel)), "rel_offset_p90": float(np.percentile(rel, 90)),
        "width_offset_median": float(np.median(wid)),
        "width_offset_p90": float(np.percentile(wid, 90)),
        "width_offset_frac_below_0.1": float(np.mean(wid < 0.1)),
        "fundamental": {"n": len(fund), "width_offset_median":
                        float(np.median([abs(i["offset_width"]) for i in fund])) if fund else None},
        "subharmonic": {"n": len(sub), "width_offset_median":
                        float(np.median([abs(i["offset_width"]) for i in sub])) if sub else None},
        "per_design_frac_matched_median": float(np.median(pd_frac)),
        "per_design_frac_matched_min": float(np.min(pd_frac)),
        "per_design_width_offset_median_of_medians": float(np.nanmedian(pd_med)),
        "per_design_width_offset_p90_of_medians": float(np.nanpercentile(pd_med, 90)),
        "Phi_at_match_median": float(np.median(phi)),
        "Phi_at_match_p10": float(np.percentile(phi, 10)),
        "max_to_saturation_width_median": float(np.median(sat_dist)) if sat_dist.size else None,
        "damped_crossings_positive": len(pos), "damped_crossings_negative": len(neg),
        "Lambda_positive_median": float(np.median([c["Lambda"] for c in pos])) if pos else None,
        "Lambda_negative_median": float(np.median([c["Lambda"] for c in neg])) if neg else None,
        "intervals_with_positive_crossing": float(np.mean(
            [any(c["slope"] > 0 for c in i["damped_crossings"]) for i in iv])),
    }


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [(k, v, A) for A in (3.0, 0.3) for k in range(N_DESIGNS) for v in ("free", "frozen")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(analyse, jobs, chunksize=4))
    summary = {f"A={A}": summarise(results, A) for A in (3.0, 0.3)}
    (OUT / "s10_resonance_matching.json").write_text(json.dumps(
        {"seed": SEED, "results": results, "summary": summary}, default=float))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
