"""Tests for BasinConfig, EarthObservation schema, and NGI Principles 1-2 invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from natural_model.schema import (
    EarthObservation,
    GeomechanicalRegime,
    ObservationModality,
    ProvenanceClass,
    load_basin_config,
    validate_real_observation_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dual_basin_configs_load_cleanly() -> None:
    tule = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")
    konya = load_basin_config(REPO_ROOT / "configs/basins/konya_kcb.json")

    assert tule.basin_id == "tule_5_022_13"
    assert tule.geomechanical_regime == GeomechanicalRegime.ALLUVIAL_CONSOLIDATION
    assert tule.physical_priors.inelastic_specific_storage_S_skv_m_inv > (
        tule.physical_priors.elastic_specific_storage_S_ske_m_inv
    )

    assert konya.basin_id == "konya_kcb"
    assert konya.geomechanical_regime == GeomechanicalRegime.ALLUVIAL_PLUS_KARST_OBRUK
    assert konya.karst_adapter_priors is not None and konya.karst_adapter_priors["enabled"] is True


def test_grace_parcel_downscaling_is_structurally_forbidden() -> None:
    with pytest.raises(ValueError, match="parcel-level GRACE downscaling"):
        EarthObservation(
            obs_id="grace_illegal_001",
            basin_id="tule_5_022_13",
            lat=36.0,
            lon=-119.2,
            t_start_utc=1700000000,
            t_end_utc=1702592000,
            modality=ObservationModality.GRACE_TWS,
            value=-0.12,
            unit="m_ewh",
            sigma_obs=0.02,
            operator_id="grace_mascon_v1",
            operator_meta={"scale": "parcel"},
            provenance_class=ProvenanceClass.CALIBRATED_RETRIEVAL,
            raw_source_sha256="a1b2c3d4e5f60718",
        )

    valid_grace = EarthObservation(
        obs_id="grace_basin_001",
        basin_id="tule_5_022_13",
        lat=36.0,
        lon=-119.2,
        t_start_utc=1700000000,
        t_end_utc=1702592000,
        modality=ObservationModality.GRACE_TWS,
        value=-0.12,
        unit="m_ewh",
        sigma_obs=0.02,
        operator_id="grace_mascon_v1",
        operator_meta={"scale": "basin"},
        provenance_class=ProvenanceClass.CALIBRATED_RETRIEVAL,
        raw_source_sha256="a1b2c3d4e5f60718",
    )
    validate_real_observation_batch([valid_grace])


def test_forbids_mixing_simulated_into_real_observation_batch() -> None:
    real_obs = EarthObservation(
        obs_id="well_real_0001",
        basin_id="tule_5_022_13",
        lat=35.97,
        lon=-119.29,
        z_top_m=-80.0,
        z_bot_m=-180.0,
        t_start_utc=1700000000,
        t_end_utc=1700000000,
        modality=ObservationModality.WELL_HEAD,
        value=42.5,
        unit="m_navd88",
        sigma_obs=0.05,
        operator_id="screen_weighted_head",
        provenance_class=ProvenanceClass.RAW_OBSERVED,
        raw_source_sha256="0123456789abcdef",
    )
    sim_obs = real_obs.model_copy(
        update={"obs_id": "well_sim_0002", "provenance_class": ProvenanceClass.PHYSICS_SIMULATED}
    )

    validate_real_observation_batch([real_obs])
    with pytest.raises(ValueError, match="PHYSICS_SIMULATED"):
        validate_real_observation_batch([real_obs, sim_obs])
