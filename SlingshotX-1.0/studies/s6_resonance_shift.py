# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S6: what sets the exact location of the harvesting peaks.

Compares, near each impact resonance: the zero of G0 with short-circuit modes,
the zero of G0 with load-corrected modes, the zero of the exact damped G, the
maximum of the impulse J and the maximum of power on the period-one branch.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import baseline  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import (  # noqa: E402
    impact_compliance_loaded,
    impact_compliance_undamped,
    linearize,
    period_one_orbits,
)

OUT = pathlib.Path(__file__).parent / "out"
WINDOWS = {"frozen": [(1.95, 2.30)], "none": [(3.0, 3.45)],
           "free": [(1.70, 1.90), (1.95, 2.15), (2.62, 2.84)]}


def zero_in(fun, lo, hi, n=800):
    fs = np.linspace(lo, hi, n)
    vals = np.array([fun(f) for f in fs])
    for i in range(n - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]) and np.isfinite(vals[i]) and \
                abs(vals[i]) < 1e3 * np.nanmedian(np.abs(vals)) and vals[i] < vals[i + 1]:
            return brentq(fun, fs[i], fs[i + 1], xtol=1e-10)
    return float("nan")


def main():
    dev = baseline()
    rows = []
    for internal, windows in WINDOWS.items():
        model = Model(dev, NoExcitation(), internal=internal)
        lin = linearize(model)

        def g_exact(f, lin=lin):
            Phi = expm(lin.A / f)
            w = np.linalg.solve(np.eye(lin.n) - Phi, Phi @ lin.b)
            return float(lin.c_pos @ w)

        for lo, hi in windows:
            fs = np.arange(lo, hi, 0.001)
            J, P = np.full(fs.size, np.nan), np.full(fs.size, np.nan)
            for i, f in enumerate(fs):
                orbs = period_one_orbits(lin, 0.1, 2 * math.pi * f, n_check=400)
                if orbs:
                    J[i] = max(o.impulse for o in orbs)
                    P[i] = max(o.power_load for o in orbs)
            row = {
                "variant": internal, "window": [lo, hi],
                "G0_short_circuit": zero_in(lambda f, lin=lin: impact_compliance_undamped(
                    lin, 2 * math.pi * f), lo, hi),
                "G0_loaded": zero_in(lambda f, lin=lin, model=model: impact_compliance_loaded(
                    lin, model, 2 * math.pi * f), lo, hi),
                "G_exact_damped": zero_in(g_exact, lo, hi),
                "J_max": float(fs[np.nanargmax(J)]) if np.any(np.isfinite(J)) else float("nan"),
                "P_max": float(fs[np.nanargmax(P)]) if np.any(np.isfinite(P)) else float("nan"),
            }
            rows.append(row)
            print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in row.items()))
    (OUT / "s6_resonance_shift.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
