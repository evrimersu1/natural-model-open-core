"""Physics modules for Hydro-Geomechanical Basin OS."""

from .calibration import CalibratedPoroelasticParams, PoroelasticModel
from .karst_adapter import KarstHazardModel, KarstHazardResult
from .mass_balance import ControlVolumeMassBalance, MassBalanceResult
from .poroelastic_1d import (
    AquitardParams,
    ConsolidationResult,
    simulate_aquitard_1d,
    terzaghi_analytical_degree,
)

__all__ = [
    "AquitardParams",
    "CalibratedPoroelasticParams",
    "ConsolidationResult",
    "ControlVolumeMassBalance",
    "KarstHazardModel",
    "KarstHazardResult",
    "MassBalanceResult",
    "PoroelasticModel",
    "simulate_aquitard_1d",
    "terzaghi_analytical_degree",
]
