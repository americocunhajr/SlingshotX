# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S7c: higher beam modes at small gap ratio, and how they enter the impulse.

The finite-element receiver lowers the boundary-limited peak of the removed
variant by 15% at A = 0.1 m/s^2 (S7).  Here the Ritz and FE receivers are
compared at A = 0.1, 1 and 10 m/s^2 (by the similarity of the linear theory,
gap ratios r ten and a hundred times smaller), and the FE impulse is split into
the factors J = J_env Phi to show which one changes.  The share of the load
power carried by the higher modes is estimated by projecting the voltage
response on the first beam mode (n_modes=1) at the same impulse train.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import baseline  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.fe import fe_linear_system  # noqa: E402
from slingshot.linear import impulse_structure, linearize, period_one_orbits  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"


def peak(lin, A, freqs):
    best = (np.nan, -np.inf, None)
    for f in freqs:
        orbs = [o for o in period_one_orbits(lin, A, 2 * math.pi * f, 1000) if o.valid]
        if orbs and orbs[0].power_load > best[1]:
            best = (float(f), orbs[0].power_load, orbs[0])
    return best


def main():
    dev = baseline()
    out = []
    for internal, window in (("none", np.arange(3.00, 3.46, 0.0025)),
                             ("frozen", np.arange(1.95, 2.30, 0.0025))):
        lin_r = linearize(Model(dev, NoExcitation(), internal=internal))
        lin_f, info = fe_linear_system(dev, internal, n_el=16)
        lin_1, _ = fe_linear_system(dev, internal, n_el=16, n_modes=1)
        for A in (0.1, 1.0, 10.0):
            row = {"variant": internal, "A": A, "m_eff_ritz": lin_r.m_eff,
                   "m_eff_fe": lin_f.m_eff, "m_eff_fe1": lin_1.m_eff}
            for tag, lin in (("ritz", lin_r), ("fe", lin_f), ("fe1", lin_1)):
                f, P, o = peak(lin, A, window)
                s = impulse_structure(lin, A, 2 * math.pi * f)
                row[tag] = {"f": f, "P": P, "J": o.impulse, "J_env": s.J_env,
                            "Phi": o.impulse / s.J_env, "K": s.K, "r": s.r, "Lam": s.Lam,
                            "regime": s.regime}
            row["dP_fe_vs_ritz"] = row["fe"]["P"] / row["ritz"]["P"] - 1
            row["dP_fe_vs_fe1"] = row["fe"]["P"] / row["fe1"]["P"] - 1
            out.append(row)
            print(internal, A, f"ritz {row['ritz']['P']*1e6:.3f} uW at {row['ritz']['f']:.4f}",
                  f"fe {row['fe']['P']*1e6:.3f} at {row['fe']['f']:.4f}",
                  f"fe1 {row['fe1']['P']*1e6:.3f} at {row['fe1']['f']:.4f}",
                  f"dP(fe/ritz) {100*row['dP_fe_vs_ritz']:+.2f}%",
                  f"Phi ritz/fe {row['ritz']['Phi']:.3f}/{row['fe']['Phi']:.3f}",
                  f"r {row['ritz']['r']:.3f} regime {row['ritz']['regime']}", flush=True)
    (OUT / "s7c_fe_small_gap.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
