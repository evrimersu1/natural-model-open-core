"""Frozen ungridded observation & provenance schema (NGI Principles 1 & 2)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProvenanceClass(str, Enum):
    RAW_OBSERVED = "RAW_OBSERVED"
    CALIBRATED_RETRIEVAL = "CALIBRATED_RETRIEVAL"
    MODEL_ASSIMILATED = "MODEL_ASSIMILATED"
    PHYSICS_SIMULATED = "PHYSICS_SIMULATED"


class ObservationModality(str, Enum):
    WELL_HEAD = "WELL_HEAD"
    EXTENSOMETER = "EXTENSOMETER"
    INSAR_LOS = "INSAR_LOS"
    INSAR_VERTICAL = "INSAR_VERTICAL"
    GNSS_3D = "GNSS_3D"
    OPENET_ET = "OPENET_ET"
    WAPOR_ET = "WAPOR_ET"
    STREAMGAGE_Q = "STREAMGAGE_Q"
    SNOW_SWE = "SNOW_SWE"
    SWOT_WSE = "SWOT_WSE"
    GRACE_TWS = "GRACE_TWS"
    OBRUK_EVENT = "OBRUK_EVENT"


class EarthObservation(BaseModel):
    """Immutable native-resolution observation tuple — never gridded upstream."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    obs_id: str = Field(..., min_length=8)
    basin_id: str = Field(..., min_length=2)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    z_top_m: Optional[float] = None
    z_bot_m: Optional[float] = None
    t_start_utc: int = Field(..., ge=0)
    t_end_utc: int = Field(..., ge=0)
    modality: ObservationModality
    value: float
    unit: str = Field(..., min_length=1)
    sigma_obs: float = Field(..., gt=0.0)
    operator_id: str = Field(..., min_length=1)
    operator_meta: dict[str, Any] = Field(default_factory=dict)
    provenance_class: ProvenanceClass
    raw_source_sha256: str = Field(..., min_length=16)

    @model_validator(mode="after")
    def _validate_physical_and_provenance_invariants(self) -> "EarthObservation":
        if self.t_end_utc < self.t_start_utc:
            raise ValueError("t_end_utc must be >= t_start_utc")
        if self.z_top_m is not None and self.z_bot_m is not None:
            if self.z_bot_m > self.z_top_m:
                raise ValueError("z_bot_m (deeper elevation) must be <= z_top_m")
        # Structural guardrail: GRACE-FO can ONLY operate as a basin-scale kernel integral
        if self.modality == ObservationModality.GRACE_TWS:
            if self.operator_meta.get("scale") != "basin":
                raise ValueError(
                    "GRACE_TWS observations must set operator_meta['scale'] == 'basin'; "
                    "parcel-level GRACE downscaling is structurally forbidden."
                )
        return self


def validate_real_observation_batch(observations: list[EarthObservation]) -> None:
    """Enforces NGI Principle 1: forbids mixing PHYSICS_SIMULATED into real calibration batches."""
    for obs in observations:
        if obs.provenance_class == ProvenanceClass.PHYSICS_SIMULATED:
            raise ValueError(
                f"Provenance violation: obs_id={obs.obs_id} is PHYSICS_SIMULATED "
                "and cannot enter a real-world observation calibration table."
            )
