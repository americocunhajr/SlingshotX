# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""S8b: restitution sensitivity versus |K| across random designs, and an
interval-by-interval check of interlacing.

For each design (same seed as S8) and variant, at 40 frequencies spanning the
modal band: impulse ratio J(e=0.95)/J(e=0.5) of the exact damped theory and
|K| at e = 0.5.  Prediction (§3, Prop. 4): ratio -> 1 as |K| grows; maximal at K = 0.
Interlacing: for every interval between consecutive poles, G0 is sampled densely
and checked to be increasing with exactly one sign change.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import replace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import COLORS, INK, style_axes  # noqa: E402
from s8_generality import N_DESIGNS, SEED, impulse, k_value, sample_design  # noqa: E402

from slingshot import Model, NoExcitation  # noqa: E402
from slingshot.linear import impact_compliance_loaded, linearize, loaded_modes  # noqa: E402

OUT = pathlib.Path(__file__).parent / "out"


def main():
    rng = np.random.default_rng(SEED)
    designs = [sample_design(rng) for _ in range(N_DESIGNS)]
    pts, intervals_ok, intervals = [], 0, 0
    for k, dev in enumerate(designs):
        for internal in ("free", "frozen"):
            model = Model(dev, NoExcitation(), internal=internal)
            lin = linearize(model)
            w, _ = loaded_modes(lin, model)
            fm = w / (2 * math.pi)
            lin_e = {e: linearize(Model(replace(dev, restitution=e), NoExcitation(),
                                        internal=internal)) for e in (0.5, 0.95)}
            for f in np.linspace(0.6 * fm.min(), 1.3 * fm.max(), 40):
                j50 = impulse(lin_e[0.5], 2 * math.pi * f)
                j95 = impulse(lin_e[0.95], 2 * math.pi * f)
                if np.isfinite(j50) and np.isfinite(j95) and j50 > 0:
                    kk, _ = k_value(lin_e[0.5], 2 * math.pi * f)
                    pts.append((abs(kk), j95 / j50))
            if k < 50:  # interval-by-interval interlacing check
                lo, hi = 0.6 * fm.min(), 1.3 * fm.max()
                poles = sorted({x / m for x in fm for m in range(1, 400) if lo < x / m < hi})
                for a, b in zip(poles[:-1], poles[1:], strict=True):
                    eps = 1e-9 * (b - a)
                    grid = np.linspace(a + eps, b - eps, 400)
                    g = np.array([impact_compliance_loaded(lin, model, 2 * math.pi * x)
                                  for x in grid])
                    intervals += 1
                    mono = np.all(np.diff(g) > 0)
                    one_zero = np.sum(np.diff(np.sign(g)) != 0) == 1
                    intervals_ok += int(mono and one_zero)
    pts = np.array(pts)
    data = {"points": pts.tolist(), "intervals": intervals, "intervals_ok": intervals_ok}
    (OUT / "s8b_restitution_collapse.json").write_text(json.dumps(data))
    print(f"interlacing: {intervals_ok}/{intervals} pole intervals increasing with one zero")
    for lo, hi in ((0, 0.3), (0.3, 1), (1, 3), (3, 10), (10, np.inf)):
        sel = (pts[:, 0] >= lo) & (pts[:, 0] < hi)
        if sel.any():
            print(f"|K| in [{lo}, {hi}): n={sel.sum()}, ratio median {np.median(pts[sel, 1]):.3f},"
                  f" 10-90% [{np.percentile(pts[sel, 1], 10):.3f}, "
                  f"{np.percentile(pts[sel, 1], 90):.3f}]")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogx(np.maximum(pts[:, 0], 1e-3), pts[:, 1], ".", color=COLORS["free"], markersize=2,
                alpha=0.5)
    ax.axhline(1.0, color=INK, linewidth=0.8)
    ax.set_xlabel("|K| at e = 0.5 (exact damped theory)")
    ax.set_ylabel("impulse ratio J(0.95) / J(0.5)")
    ax.set_title(f"{N_DESIGNS} random designs × 2 variants × 40 frequencies", fontsize=10,
                 color=INK, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "s8b_restitution_collapse.png", dpi=200)
    fig.savefig(OUT / "s8b_restitution_collapse.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
