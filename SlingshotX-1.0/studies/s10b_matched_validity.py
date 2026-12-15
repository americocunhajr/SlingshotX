# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S10b: are the matched impulse maxima of S10 realised by stable, admissible orbits?

S10 locates maxima of the upper-branch impulse, an algebraic quantity.  Here
the closed-form period-one orbit at every matched maximum is checked for
stability and admissibility, so that the statistics can be split into
dynamically realised and unrealised maxima.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from s8_generality import N_DESIGNS, SEED, sample_design  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import linearize, period_one_orbits  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"


def check(args):
    k, internal, A, freqs = args
    rng = np.random.default_rng(SEED)
    designs = [sample_design(rng) for _ in range(N_DESIGNS)]
    lin = linearize(Model(designs[k], NoExcitation(), internal=internal))
    out = []
    for f in freqs:
        orbs = period_one_orbits(lin, A, 2 * math.pi * f, n_check=1000)
        up = max(orbs, key=lambda o: o.impulse) if orbs else None
        out.append({"f": f, "exists": up is not None,
                    "admissible": bool(up.admissible) if up else False,
                    "stable": bool(up.stable) if up else False})
    return {"design": k, "variant": internal, "A": A, "checks": out}


def main():
    d = json.loads((OUT / "s10_resonance_matching.json").read_text())
    jobs = []
    for r in d["results"]:
        fs = [iv["match"]["f"] for iv in r["intervals"] if iv["match"]]
        if fs:
            jobs.append((r["design"], r["variant"], r["A"], fs))
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(check, jobs, chunksize=4))
    summary = {}
    for A in (3.0, 0.3):
        cs = [c for r in res if r["A"] == A for c in r["checks"]]
        summary[f"A={A}"] = {
            "matched": len(cs),
            "admissible": float(np.mean([c["admissible"] for c in cs])),
            "stable": float(np.mean([c["stable"] for c in cs])),
            "valid": float(np.mean([c["admissible"] and c["stable"] for c in cs]))}
    (OUT / "s10b_matched_validity.json").write_text(json.dumps({"results": res,
                                                                 "summary": summary}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
