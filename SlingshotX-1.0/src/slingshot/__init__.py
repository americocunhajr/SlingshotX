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
