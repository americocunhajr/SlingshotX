# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Physical parameters, derived quantities and dimensionless groups.

Units are SI throughout.

The piezoelectric beam is reduced to a single mode with the static cantilever
shape ``psi(xi) = xi**2 * (3 - xi) / 2`` (``xi = s / L_b``), normalised so that
the generalised coordinate equals the tip deflection.  This Rayleigh-Ritz shape
is exact for a tip load and accurate when the tip mass dominates the beam mass.
All shape integrals below are exact rationals; ``tests/test_params.py`` checks
them by quadrature.

The beam stands upright on the base.  Gravity therefore *compresses* it, and the
short-circuit stiffness is ``k = k_b - k_g`` with ``k_g`` proportional to the
effective gravity ``g cos(alpha)``, where ``alpha`` is an out-of-plane tilt of
the frame.  The ratio ``lambda_g = k_g / k_b`` measures the distance to buckling.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

from scipy.optimize import brentq

G_STANDARD = 9.80665  # m s^-2
EPS0 = 8.8541878128e-12  # F m^-1

# Integrals of the shape function psi(xi) = xi^2 (3 - xi) / 2 on [0, 1].
SHAPE_MODAL_MASS = 33.0 / 140.0  # int psi^2
SHAPE_FORCING = 3.0 / 8.0  # int psi
SHAPE_STIFFNESS = 3.0  # int (psi'')^2      -> k_b = 3 EI / L^3
SHAPE_SHORTENING = 6.0 / 5.0  # int (psi')^2       -> zeta = 6 / (5 L)
SHAPE_SELFWEIGHT = 3.0 / 8.0  # int (1 - xi) (psi')^2
SHAPE_TIP_SLOPE = 3.0 / 2.0  # psi'(1)
SHAPE_ROOT_CURVATURE = 3.0  # psi''(0)

Connection = Literal["series", "parallel"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Bimorph:
    """Symmetric piezoelectric bimorph (two PZT layers on a metallic shim).

    Defaults: PZT-5A layers on a steel shim (typical datasheet values).
    The sign of ``d31`` only fixes the voltage reference; the coupling
    coefficient is reported as a magnitude.
    """

    length: float  # L_b [m]
    width: float = 10e-3  # b [m]
    t_sub: float = 0.10e-3  # shim thickness [m]
    t_pzt: float = 0.127e-3  # thickness of each PZT layer [m]
    E_sub: float = 200e9  # [Pa]
    rho_sub: float = 7850.0  # [kg m^-3]
    s11E: float = 16.4e-12  # compliance at constant field [m^2 N^-1]
    d31: float = -171e-12  # [C N^-1]
    eps33T_rel: float = 1700.0  # relative permittivity at constant stress
    rho_pzt: float = 7750.0  # [kg m^-3]
    connection: Connection = "series"

    def __post_init__(self) -> None:
        for name in ("length", "width", "t_sub", "t_pzt", "E_sub", "rho_sub", "s11E",
                     "eps33T_rel", "rho_pzt"):
            _require(getattr(self, name) > 0.0, f"Bimorph.{name} must be positive")
        _require(self.connection in ("series", "parallel"), "connection must be series|parallel")
        _require(self.eps33S_bar > 0.0, "clamped permittivity must be positive")

    # material
    @property
    def E_pzt(self) -> float:
        return 1.0 / self.s11E

    @property
    def e31_bar(self) -> float:
        """Plane-stress piezoelectric constant d31 / s11E [C m^-2]."""
        return self.d31 / self.s11E

    @property
    def eps33S_bar(self) -> float:
        """Plane-stress clamped permittivity [F m^-1]."""
        return self.eps33T_rel * EPS0 - self.d31**2 / self.s11E

    # section
    @property
    def EI(self) -> float:
        """Short-circuit bending stiffness of the composite section [N m^2]."""
        hs, hp, b = self.t_sub, self.t_pzt, self.width
        return b * (self.E_sub * hs**3 / 12.0
                    + 2.0 * self.E_pzt / 3.0 * ((hs / 2 + hp) ** 3 - (hs / 2) ** 3))

    @property
    def mass_per_length(self) -> float:
        return self.width * (self.rho_sub * self.t_sub + 2.0 * self.rho_pzt * self.t_pzt)

    @property
    def beam_mass(self) -> float:
        return self.mass_per_length * self.length

    @property
    def z_pzt(self) -> float:
        """Distance from the neutral axis to the mid-plane of each PZT layer."""
        return 0.5 * (self.t_sub + self.t_pzt)

    @property
    def z_surface(self) -> float:
        return 0.5 * self.t_sub + self.t_pzt

    # reduced-order quantities
    @property
    def k_bending(self) -> float:
        return SHAPE_STIFFNESS * self.EI / self.length**3

    @property
    def modal_mass(self) -> float:
        return SHAPE_MODAL_MASS * self.beam_mass

    @property
    def forcing_mass(self) -> float:
        """Participation of the beam mass in rigid horizontal base motion."""
        return SHAPE_FORCING * self.beam_mass

    @property
    def shortening(self) -> float:
        """zeta: the tip drops by zeta * x^2 / 2 when it deflects by x [m^-1]."""
        return SHAPE_SHORTENING / self.length

    @property
    def selfweight_coeff(self) -> float:
        """Geometric stiffness due to self weight is selfweight_coeff * g [kg m^-1]."""
        return SHAPE_SELFWEIGHT * self.mass_per_length

    @property
    def coupling(self) -> float:
        """Electromechanical coupling |theta| [N V^-1] (full-length electrodes)."""
        layer = abs(self.e31_bar) * self.width * self.z_pzt * SHAPE_TIP_SLOPE / self.length
        return layer if self.connection == "series" else 2.0 * layer

    @property
    def capacitance(self) -> float:
        """Clamped capacitance C_p seen by the load [F]."""
        layer = self.eps33S_bar * self.width * self.length / self.t_pzt
        return 0.5 * layer if self.connection == "series" else 2.0 * layer

    @property
    def root_strain_per_deflection(self) -> float:
        """Peak surface strain at the clamp per unit tip deflection [m^-1]."""
        return self.z_surface * SHAPE_ROOT_CURVATURE / self.length**2


@dataclass(frozen=True)
class Pendulum:
    """Rigid physical pendulum: mass, pivot-to-CoM distance, inertia about the pivot."""

    mass: float
    l_cm: float
    inertia: float

    def __post_init__(self) -> None:
        _require(self.mass > 0.0 and self.l_cm > 0.0, "pendulum mass and arm must be positive")
        _require(self.inertia >= self.mass * self.l_cm**2 * (1.0 - 1e-12),
                 "inertia about the pivot violates the parallel-axis bound")

    @staticmethod
    def _sphere_on_rod(sphere_mass: float, arm: float, rod_mass: float,
                       density: float) -> tuple[float, float, float]:
        _require(sphere_mass > 0 and arm > 0 and rod_mass >= 0 and density > 0,
                 "invalid sphere-on-rod geometry")
        radius = (3.0 * sphere_mass / (4.0 * math.pi * density)) ** (1.0 / 3.0)
        mass = sphere_mass + rod_mass
        inertia = rod_mass * arm**2 / 3.0 + sphere_mass * (arm**2 + 0.4 * radius**2)
        l_cm = (0.5 * rod_mass * arm + sphere_mass * arm) / mass
        return mass, l_cm, inertia

    @classmethod
    def sphere_on_rod(cls, sphere_mass: float, arm: float, rod_mass: float = 0.0,
                      density: float = 7850.0) -> Pendulum:
        """Solid sphere centred at ``arm`` on a uniform rod of length ``arm``."""
        return cls(*cls._sphere_on_rod(sphere_mass, arm, rod_mass, density))

    @property
    def inertia_ratio(self) -> float:
        """rho = m l^2 / J  (1 for a point mass)."""
        return self.mass * self.l_cm**2 / self.inertia

    def omega(self, g: float) -> float:
        return math.sqrt(self.mass * g * self.l_cm / self.inertia)


@dataclass(frozen=True)
class Striker(Pendulum):
    """Hammer pendulum; ``contact_arm`` is the pivot-to-striker-centre distance d_1."""

    contact_arm: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _require(self.contact_arm > 0.0, "contact arm must be positive")

    @classmethod
    def sphere_on_rod(cls, sphere_mass: float, arm: float, rod_mass: float = 0.0,
                      density: float = 7850.0) -> Striker:
        return cls(*cls._sphere_on_rod(sphere_mass, arm, rod_mass, density), contact_arm=arm)

    @property
    def impact_mass(self) -> float:
        """Effective striker mass at the contact for a horizontal impulse at theta = 0."""
        return self.inertia / self.contact_arm**2


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Device:
    """Complete physical description of the harvester.

    Damping is specified by modal ratios evaluated in the upright configuration
    (tilt 0) and is converted once to fixed viscous coefficients, so tilting the
    frame changes stiffness but not dissipation.
    """

    beam: Bimorph
    tip_mass: float  # lumped mass at the beam tip, pad included, m2 excluded [kg]
    internal: Pendulum  # pendulum m2 hung from the tip
    striker: Striker  # hammer m1
    gap: float  # Delta_0: clearance at rest (negative = preload) [m]
    restitution: float  # Newton coefficient e
    zeta_beam: float  # structural damping ratio of the beam (short circuit, m2 frozen)
    zeta_striker: float
    zeta_internal: float
    load: float  # R [ohm]
    pad_half_height: float = 5e-3  # vertical extent of the flat impact pad [m]
    strain_limit: float = 5e-4  # admissible peak PZT strain
    g: float = G_STANDARD
    coulomb_striker: float = 0.0  # dry-friction torque at the striker pivot [N m]
    coulomb_internal: float = 0.0  # dry-friction torque at the m2 pivot [N m]
    friction_velocity: float = 1e-3  # tanh regularisation velocity [rad/s]

    def __post_init__(self) -> None:
        _require(self.tip_mass > 0.0, "tip mass must be positive")
        _require(0.0 <= self.restitution <= 1.0, "restitution must lie in [0, 1]")
        for name in ("zeta_beam", "zeta_striker", "zeta_internal"):
            _require(getattr(self, name) >= 0.0, f"{name} must be non-negative")
        _require(self.load > 0.0 and self.g > 0.0, "load and gravity must be positive")
        _require(self.coulomb_striker >= 0.0 and self.coulomb_internal >= 0.0
                 and self.friction_velocity > 0.0, "invalid friction parameters")
        _require(self.k_short(0.0) > 0.0,
                 "upright beam is buckled (k_g >= k_b); the model assumes a pre-buckled beam")

    # ---- masses -----------------------------------------------------------
    @property
    def receiver_mass(self) -> float:
        """M = tip mass + beam modal mass (the elastic mode's own inertia)."""
        return self.tip_mass + self.beam.modal_mass

    @property
    def tip_load_mass(self) -> float:
        """Masses carried at the tip (gravity load): m + m2."""
        return self.tip_mass + self.internal.mass

    # ---- gravity-dependent stiffness ---------------------------------------
    def g_eff(self, tilt: float = 0.0) -> float:
        return self.g * math.cos(tilt)

    def k_geometric(self, tilt: float = 0.0) -> float:
        b = self.beam
        return self.g_eff(tilt) * (b.shortening * self.tip_load_mass + b.selfweight_coeff)

    def k_short(self, tilt: float = 0.0) -> float:
        return self.beam.k_bending - self.k_geometric(tilt)

    def lambda_g(self, tilt: float = 0.0) -> float:
        return self.k_geometric(tilt) / self.beam.k_bending

    # ---- frequencies ---------------------------------------------------------
    def omega_beam(self, tilt: float = 0.0) -> float:
        """sqrt(k / M): elastic mode with m2 removed, short circuit."""
        return math.sqrt(self.k_short(tilt) / self.receiver_mass)

    def omega_striker(self, tilt: float = 0.0) -> float:
        return self.striker.omega(self.g_eff(tilt))

    def omega_internal(self, tilt: float = 0.0) -> float:
        return self.internal.omega(self.g_eff(tilt))

    # ---- fixed damping coefficients (from upright modal ratios) ------------
    @property
    def c_beam(self) -> float:
        return 2.0 * self.zeta_beam * math.sqrt(self.k_short(0.0) * (self.receiver_mass
                                                                     + self.internal.mass))

    @property
    def c_striker(self) -> float:
        return 2.0 * self.zeta_striker * self.striker.inertia * self.omega_striker(0.0)

    @property
    def c_internal(self) -> float:
        return 2.0 * self.zeta_internal * self.internal.inertia * self.omega_internal(0.0)

    # ---- impact inertia ----------------------------------------------------------
    @property
    def mu1(self) -> float:
        """Striker impact mass over receiver mass, J1 / (d1^2 M)."""
        return self.striker.impact_mass / self.receiver_mass

    @property
    def mu2(self) -> float:
        return self.internal.mass / self.receiver_mass

    def receiver_impact_mass(self, phi: float) -> float:
        """M2(phi) = M + m2 (1 - rho2 cos^2 phi)  (small tip deflection)."""
        rho2 = self.internal.inertia_ratio
        return self.receiver_mass + self.internal.mass * (1.0 - rho2 * math.cos(phi) ** 2)

    @property
    def matched_angle(self) -> float | None:
        """|phi*| at which M2(phi*) equals the striker impact mass, or None."""
        rho2 = self.internal.inertia_ratio
        c2 = (1.0 + self.mu2 - self.mu1) / (self.mu2 * rho2)
        if not 0.0 <= c2 <= 1.0:
            return None
        return math.acos(math.sqrt(c2))

    # ---- electromechanics --------------------------------------------------------
    def kappa2(self, tilt: float = 0.0) -> float:
        b = self.beam
        return b.coupling**2 / (self.k_short(tilt) * b.capacitance)

    def alpha_e(self, tilt: float = 0.0) -> float:
        return 1.0 / (self.omega_beam(tilt) * self.load * self.beam.capacitance)

    # ---- reporting -------------------------------------------------------------------
    def dimensionless(self, tilt: float = 0.0) -> dict[str, float]:
        wb = self.omega_beam(tilt)
        phi_star = self.matched_angle
        return {
            "beta1 = w1/wb": self.omega_striker(tilt) / wb,
            "beta2 = w2/wb": self.omega_internal(tilt) / wb,
            "mu1 = J1/(d1^2 M)": self.mu1,
            "mu2 = m2/M": self.mu2,
            "rho2 = m2 l2^2/J2": self.internal.inertia_ratio,
            "lambda_g": self.lambda_g(tilt),
            "kappa^2": self.kappa2(tilt),
            "alpha_e = 1/(wb R Cp)": self.alpha_e(tilt),
            "Delta0/d1": self.gap / self.striker.contact_arm,
            "e": self.restitution,
            "zeta_b, zeta_1, zeta_2": (self.zeta_beam, self.zeta_striker, self.zeta_internal),
            "phi* [deg]": math.degrees(phi_star) if phi_star is not None else float("nan"),
        }

    def physical(self, tilt: float = 0.0) -> dict[str, float]:
        b = self.beam
        return {
            "L_b [mm]": b.length * 1e3,
            "beam mass [g]": b.beam_mass * 1e3,
            "tip mass m [g]": self.tip_mass * 1e3,
            "M = m + modal [g]": self.receiver_mass * 1e3,
            "m2 [g]": self.internal.mass * 1e3,
            "l2 [mm]": self.internal.l_cm * 1e3,
            "m1 [g]": self.striker.mass * 1e3,
            "d1 [mm]": self.striker.contact_arm * 1e3,
            "J1/d1^2 [g]": self.striker.impact_mass * 1e3,
            "k_b [N/m]": b.k_bending,
            "k_g [N/m]": self.k_geometric(tilt),
            "f_b [Hz]": self.omega_beam(tilt) / (2 * math.pi),
            "f_1 [Hz]": self.omega_striker(tilt) / (2 * math.pi),
            "f_2 [Hz]": self.omega_internal(tilt) / (2 * math.pi),
            "theta [N/V]": b.coupling,
            "C_p [nF]": b.capacitance * 1e9,
            "R [MOhm]": self.load * 1e-6,
            "gap [mm]": self.gap * 1e3,
            "x_max at strain limit [mm]": self.strain_limit / b.root_strain_per_deflection * 1e3,
        }

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Baseline design
# --------------------------------------------------------------------------- #
def design_baseline(
    *,
    mu1: float = 1.5,
    mu2: float = 2.0,
    lambda_g: float = 0.5,
    striker_sphere_mass: float = 18e-3,
    striker_arm: float = 40e-3,
    striker_rod_mass: float = 1.0e-3,
    internal_arm: float = 25e-3,
    internal_rod_mass: float = 0.5e-3,
    gap: float = 1.0e-3,
    restitution: float = 0.8,
    zeta_beam: float = 0.01,
    zeta_pivots: float = 0.005,
    beam: Bimorph | None = None,
    load: float | None = None,
) -> Device:
    """Build a physically consistent device from target dimensionless groups.

    Choices and their rationale:

    * ``mu1 = 1.5, mu2 = 2``: the matched condition M1 = M2(phi*) is reachable at
      a moderate internal angle (phi* ~ 27 deg), which the impact-gating
      mechanism requires (it needs 1 < mu1 < 1 + mu2 rho2).
    * ``lambda_g = 0.5``: halfway to buckling, so the gravity-softened coupling
      gain 1/(1 - lambda_g) = 2 is significant while a tilt sweep can move the
      system across a wide range of lambda_g.
    * Centimetre-scale steel spheres (d1 = 40 mm, l2 = 25 mm) put f_1, f_2 at
      2.5-3.2 Hz, the band of human motion, vehicles and civil structures.
    * PZT-5A bimorph on steel (commercial layup); its length is solved so that
      lambda_g hits the target, which also fixes f_b.
    * e = 0.8: steel sphere on a hard polymer pad (protects the ceramic).
    * Load matched to the beam: R = 1 / (omega_b C_p).
    """
    striker = Striker.sphere_on_rod(striker_sphere_mass, striker_arm, striker_rod_mass)
    receiver_mass = striker.impact_mass / mu1
    m2 = mu2 * receiver_mass
    internal = Pendulum.sphere_on_rod(m2 - internal_rod_mass, internal_arm, internal_rod_mass)
    template = beam if beam is not None else Bimorph(length=0.05)

    def with_length(length: float) -> Bimorph:
        return Bimorph(**{**asdict(template), "length": length})

    def lambda_residual(length: float) -> float:
        b = with_length(length)
        tip = receiver_mass - b.modal_mass
        kg = G_STANDARD * (b.shortening * (tip + m2) + b.selfweight_coeff)
        return kg / b.k_bending - lambda_g

    length = brentq(lambda_residual, 5e-3, 0.5, xtol=1e-12)
    b = with_length(length)
    tip_mass = receiver_mass - b.modal_mass
    _require(tip_mass > 0.0, "design infeasible: beam modal mass exceeds receiver mass")
    # Provisional device to compute the matched load.
    provisional = Device(beam=b, tip_mass=tip_mass, internal=internal, striker=striker,
                         gap=gap, restitution=restitution, zeta_beam=zeta_beam,
                         zeta_striker=zeta_pivots, zeta_internal=zeta_pivots, load=1.0)
    if load is None:
        load = 1.0 / (provisional.omega_beam(0.0) * b.capacitance)
    return Device(beam=b, tip_mass=tip_mass, internal=internal, striker=striker, gap=gap,
                  restitution=restitution, zeta_beam=zeta_beam, zeta_striker=zeta_pivots,
                  zeta_internal=zeta_pivots, load=load)
