"""Coupled 2D Lateral Groundwater Flow + Multi-Layer Aquitard PDE Package (Stage 4 Option B).

Additive, geography-agnostic 2D finite-volume groundwater flow and multi-layer
elastoplastic consolidation package that composes the immutable Stage 1-3 1D
`natural_model.physics` core without modifying a single byte in `src/natural_model/physics/`.
"""

from natural_model.coupled2d.aquifer_2d import (
    Aquifer2DGrid,
    Aquifer2DResult,
    hantush_jacob_analytical_drawdown,
    solve_aquifer_2d,
    theis_analytical_drawdown,
)
from natural_model.coupled2d.coupled_basin import (
    CoupledBasin2DResult,
    CoupledBasin2DSolver,
    NeighborInterferenceResult,
    compute_compaction_tilt_gradient,
)
from natural_model.coupled2d.multilayer_aquitard import (
    AquitardLayerSpec,
    MultiLayerGridResult,
    MultiLayerStackResult,
    simulate_multilayer_grid_2d,
    simulate_multilayer_stack_1d,
)

__all__ = [
    "Aquifer2DGrid",
    "Aquifer2DResult",
    "theis_analytical_drawdown",
    "hantush_jacob_analytical_drawdown",
    "solve_aquifer_2d",
    "AquitardLayerSpec",
    "MultiLayerStackResult",
    "MultiLayerGridResult",
    "simulate_multilayer_stack_1d",
    "simulate_multilayer_grid_2d",
    "CoupledBasin2DSolver",
    "CoupledBasin2DResult",
    "NeighborInterferenceResult",
    "compute_compaction_tilt_gradient",
]
