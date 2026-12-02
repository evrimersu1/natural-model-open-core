"""Frozen inter-module contracts so parallel builders never collide (Stages 1-3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PoroelasticPrediction:
    times_sec: np.ndarray
    u_z_total_m: np.ndarray
    u_z_elastic_m: np.ndarray
    u_z_plastic_m: np.ndarray
    max_plastic_violation: float


class SubsidencePredictor(Protocol):
    """Frozen interface implemented by physics/calibration.py and baselines.py."""

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "SubsidencePredictor": ...

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction: ...


@dataclass(frozen=True)
class InSARGradientEstimate:
    """Parcel-scale InSAR velocity and spatial differential shear gradient (mm/km/yr)."""

    lat: float
    lon: float
    v_disp_mm_yr: float
    grad_mag_mm_per_km_yr: float
    grad_e_mm_per_km_yr: float
    grad_n_mm_per_km_yr: float
    sigma_grad_mm_per_km_yr: float
    n_pixels: int
    radius_km: float
    mean_coherence: float
    modality: str
    frame_id: str


@dataclass(frozen=True)
class InSARGNSSAlignmentReport:
    """Cross-modal Sentinel-1 InSAR vs. 3D GNSS LOS/vertical validation summary."""

    basin_id: str
    modality: str
    frame_id: str
    n_stations: int
    rmse_mm_yr: float
    bias_mm_yr: float
    r_pearson: float
    per_station: list[dict[str, Any]] = field(default_factory=list)
