# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Post-processing: impact statistics, theory curves and model-validity checks."""

from __future__ import annotations

import math

import numpy as np

from .simulate import SimulationResult


def delivery_theory(mu: np.ndarray | float, restitution: float) -> np.ndarray:
    """Energy delivered to a receiver at rest, as a fraction of the striker's kinetic energy.

    eta_d = (1 + e)^2 mu / (1 + mu)^2 with mu = M1 / M2 (impulsive masses);
    maximal, (1 + e)^2 / 4, at mu = 1 (the matched condition).  Exact for a
    receiver at rest; a reference curve otherwise.
    """
    mu = np.asarray(mu, dtype=float)
    return (1.0 + restitution) ** 2 * mu / (1.0 + mu) ** 2


def striker_loss_theory(mu: np.ndarray | float, restitution: float) -> np.ndarray:
    """Fraction of its kinetic energy the striker gives up on a receiver at rest.

    1 - ((mu - e) / (1 + mu))^2, equal to 1 at mu = e (the striker stops dead).
    For e < 1 this differs from :func:`delivery_theory`: the difference is the
    impact loss.  Both coincide when e = 1.
    """
    mu = np.asarray(mu, dtype=float)
    return 1.0 - ((mu - restitution) / (1.0 + mu)) ** 2


def receiver_share_theory(phi: np.ndarray | float, M: float, m2: float, rho2: float
                          ) -> np.ndarray:
    """Instantaneous share of the impact energy taken by the beam mode (vs m2).

    For small tip deflection the impulse sets the receiver translation and m2's
    rotation in the ratio M : m2 (1 - rho2 cos^2 phi).
    """
    phi = np.asarray(phi, dtype=float)
    extra = m2 * (1.0 - rho2 * np.cos(phi) ** 2)
    return M / (M + extra)


def striker_extraction(impacts: dict[str, np.ndarray]) -> np.ndarray:
    """Observed fraction of striker kinetic energy given up at each impact."""
    ke0 = impacts["ke_striker_minus"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ke0 > 0.0, (ke0 - impacts["ke_striker_plus"]) / ke0, np.nan)


def receiver_delivery(impacts: dict[str, np.ndarray]) -> np.ndarray:
    """Observed kinetic energy gained by the receiver, per unit striker kinetic energy."""
    ke0 = impacts["ke_striker_minus"]
    gain = impacts["ke_receiver_plus"] - impacts["ke_receiver_minus"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ke0 > 0.0, gain / ke0, np.nan)


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def phase_histogram(result: SimulationResult, t_from: float, bins: int = 36
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Histogram (density) of the internal angle phi at impacts after ``t_from``."""
    imp = result.impacts_after(t_from)
    edges = np.linspace(-math.pi, math.pi, bins + 1)
    hist, _ = np.histogram(wrap_angle(imp["phi"]), bins=edges, density=True)
    return hist, edges


def validity_report(result: SimulationResult, t_from: float | None = None) -> dict[str, float]:
    """Check the solution against the assumptions of the reduced model.

    * small tip deflection (single mode, quadratic shortening): |x| / L_b
    * admissible PZT strain: peak root strain / strain limit
    * striker stays on the flat pad: vertical misalignment at impacts / pad half-height
    * energy ledger closure
    """
    m = result.model
    d = m.device
    t_from = result.t_start if t_from is None else t_from
    mask = result.t >= t_from
    x = result.y[1][mask]
    x_max = float(np.max(np.abs(x))) if x.size else 0.0
    imp = result.impacts_after(t_from)
    if imp["t"].size:
        misalign = (m.d1 * (1.0 - np.cos(imp["theta"])) + 0.5 * m.zeta * imp["x"] ** 2)
        misalign_max = float(np.max(misalign))
    else:
        misalign_max = 0.0
    res, scale = result.energy_residual()
    return {
        "max |x| / L_b": x_max / d.beam.length,
        "max strain / limit": x_max * d.beam.root_strain_per_deflection / d.strain_limit,
        "max pad misalignment / half-height": misalign_max / d.pad_half_height,
        "ledger residual (relative)": float(np.max(np.abs(res)) / scale),
        "impacts": float(imp["t"].size),
        "plastic impacts": float(np.sum(imp["plastic"])) if imp["t"].size else 0.0,
        "contact time fraction": _contact_fraction(result, t_from),
    }


def _contact_fraction(result: SimulationResult, t_from: float) -> float:
    iv = result.contact_intervals
    if iv.size == 0:
        return 0.0
    lo = np.clip(iv[:, 0], t_from, result.t_end)
    hi = np.clip(iv[:, 1], t_from, result.t_end)
    return float(np.sum(hi - lo) / (result.t_end - t_from))


def is_valid(report: dict[str, float], deflection_limit: float = 0.1) -> bool:
    return (report["max |x| / L_b"] <= deflection_limit
            and report["max strain / limit"] <= 1.0
            and report["max pad misalignment / half-height"] <= 1.0)
