# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S3: inertia gating versus kinematic gating, impact by impact.

For every impact of steady free-variant simulations, the receiver's energy gain
is recomputed exactly from (u, w, M1, M2):  dE_R = J^2/(2 M2) - J w,
J = (1+e) m_eff (w - u).  Two counterfactuals isolate the mechanisms:
  * inertia gating off:  M2 -> M2 evaluated at phi = 0 (same x),
  * kinematic gating off: w -> 0 (receiver at rest before the impact).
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

OUT = pathlib.Path(__file__).parent / "out"
FREQS = np.round(np.arange(1.4, 3.61, 0.1), 3)
AMPS = (0.1, 0.3)


def delivered(u, w, M1, M2, e):
    meff = M1 * M2 / (M1 + M2)
    J = (1 + e) * meff * (w - u)
    return J * J / (2 * M2) - J * w


def main():
    OUT.mkdir(exist_ok=True)
    dev = baseline()
    jobs = [{"internal": "free", "A": A, "f": float(f), "keep_impacts": True} for A in AMPS
            for f in FREQS]
    sims = run_parallel(jobs)
    model = Model(dev, NoExcitation(), internal="free")
    e = dev.restitution
    rows = []
    for s in sims:
        if not s.get("ok") or not s["impacts"]["t"]:
            continue
        imp = {k: np.array(v) for k, v in s["impacts"].items()}
        u = model.d1 * np.cos(imp["theta"]) * imp["thetad"]
        w = imp["xd"]
        M1, M2 = imp["striker_mass"], imp["receiver_mass"]
        M2_0 = np.array([model._normal_response(model.state(theta=th, x=x, phi=0.0))[3]
                         for th, x in zip(imp["theta"], imp["x"], strict=True)])
        e_act = delivered(u, w, M1, M2, e)
        recorded = imp["ke_receiver_plus"] - imp["ke_receiver_minus"]
        e_nogate = delivered(u, w, M1, M2_0, e)
        e_rest = delivered(u, 0.0 * w, M1, M2, e)
        tot = np.sum(e_act)
        rows.append({
            "f": s["f"], "A": s["A"], "valid": s["valid"], "n_impacts": int(imp["t"].size),
            "max_abs_phi_deg": float(np.degrees(np.max(np.abs(imp["phi"])))),
            "identity_error": float(np.max(np.abs(e_act - recorded)) / max(np.max(np.abs(recorded)),
                                                                           1e-300)),
            "inertia_effect": float(abs(tot - np.sum(e_nogate)) / abs(tot)),
            "kinematic_effect": float(abs(tot - np.sum(e_rest)) / abs(tot)),
            "M2_spread": float((np.max(M2) - np.min(M2)) / np.mean(M2)),
        })
    (OUT / "s3_gating.json").write_text(json.dumps(rows, indent=1))
    valid = [r for r in rows if r["valid"]]
    print(f"runs analysed: {len(rows)} (valid {len(valid)})")
    print(f"max identity error: {max(r['identity_error'] for r in rows):.2e}")
    for key in ("max_abs_phi_deg", "inertia_effect", "kinematic_effect"):
        vals = np.array([r[key] for r in valid])
        print(f"{key:18s} valid runs: median {np.median(vals):.4g}  max {np.max(vals):.4g}")
    ratio = np.array([r["inertia_effect"] / r["kinematic_effect"] for r in valid])
    print(f"inertia/kinematic effect ratio: median {np.median(ratio):.3g}, max {np.max(ratio):.3g}")
    phi_star = math.degrees(dev.matched_angle)
    print(f"matched angle phi* = {phi_star:.1f} deg")


if __name__ == "__main__":
    main()
