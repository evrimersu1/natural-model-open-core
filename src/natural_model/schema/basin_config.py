"""Declarative geography-agnostic BasinConfig schema."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GeomechanicalRegime(str, Enum):
    ALLUVIAL_CONSOLIDATION = "ALLUVIAL_CONSOLIDATION"
    ALLUVIAL_PLUS_KARST_OBRUK = "ALLUVIAL_PLUS_KARST_OBRUK"
    LACUSTRINE_CLAY_AQUITARD = "LACUSTRINE_CLAY_AQUITARD"


class BBoxWGS84(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    min_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)
    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "BBoxWGS84":
        if self.min_lon >= self.max_lon or self.min_lat >= self.max_lat:
            raise ValueError("Invalid bounding box: min must be strictly less than max.")
        return self


class PhysicalPriors(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    specific_yield_Sy: float = Field(..., gt=0.0, lt=0.5)
    biot_alpha: float = Field(1.0, gt=0.0, le=1.0)
    elastic_specific_storage_S_ske_m_inv: float = Field(..., gt=0.0)
    inelastic_specific_storage_S_skv_m_inv: float = Field(..., gt=0.0)
    aquitard_Kv_m_per_s: float = Field(..., gt=0.0)
    aquitard_thickness_m: float = Field(..., gt=0.0)
    water_density_kg_m3: float = Field(1000.0, gt=0.0)
    gravity_m_s2: float = Field(9.81, gt=0.0)

    @model_validator(mode="after")
    def _check_stiffness_cliff(self) -> "PhysicalPriors":
        if self.inelastic_specific_storage_S_skv_m_inv <= self.elastic_specific_storage_S_ske_m_inv:
            raise ValueError("Inelastic specific storage S_skv must strictly exceed elastic S_ske.")
        return self


class BasinConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    basin_id: str = Field(..., min_length=2)
    display_name: str
    country: str = Field(..., min_length=2, max_length=3)
    authority_code: str
    role: str
    geomechanical_regime: GeomechanicalRegime
    bbox_wgs84: BBoxWGS84
    buffer_km: float = Field(..., ge=0.0)
    area_km2: float = Field(..., gt=0.0)
    primary_confining_unit: str
    physical_priors: PhysicalPriors
    karst_adapter_priors: Optional[dict[str, Any]] = None
    data_sources: dict[str, str]
    holdout_anchors: dict[str, Any]
    judge_targets: dict[str, float]

    @model_validator(mode="after")
    def _check_karst_config(self) -> "BasinConfig":
        if self.geomechanical_regime == GeomechanicalRegime.ALLUVIAL_PLUS_KARST_OBRUK:
            if not self.karst_adapter_priors or not self.karst_adapter_priors.get("enabled"):
                raise ValueError(
                    "ALLUVIAL_PLUS_KARST_OBRUK regime requires enabled karst_adapter_priors."
                )
        return self


def load_basin_config(path: Path) -> BasinConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return BasinConfig.model_validate(data)
