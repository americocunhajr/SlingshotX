# ------------------------------------------------------------------------------
# SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
# Author: Americo Cunha Jr <americo@lncc.br>
#         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
# Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
# https://github.com/americocunhajr/SlingshotX
# ------------------------------------------------------------------------------

"""Minimal model of an impact-driven, gravity-loaded piezoelectric harvester with an
internal pendulum ("pendulum slingshot").

Public API::

    from slingshot import design_baseline, HarmonicExcitation, Model, simulate
"""

from .excitation import BaseExcitation, HarmonicExcitation, NoExcitation
from .model import ImpactInfo, Model
from .params import Bimorph, Device, Pendulum, Striker, design_baseline
from .simulate import SimulationResult, SolverOptions, ZenoError, simulate

__all__ = [
    "BaseExcitation", "Bimorph", "Device", "HarmonicExcitation", "ImpactInfo", "Model",
    "NoExcitation", "Pendulum", "SimulationResult", "SolverOptions", "Striker", "ZenoError",
    "design_baseline", "simulate",
]
__version__ = "0.1.0"
__author__ = "Americo Cunha Jr"
__email__ = "americo@lncc.br"
__license__ = "MIT"
