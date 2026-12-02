"""Ungridded ingestion adapters & curated provenance store."""

from .insar_licsar import (
    SENTINEL1_WAVELENGTH_M,
    load_licsar_frame_observations,
    sample_validate_insar_rows,
    solve_sbas_cumulative_los,
)
from .insar_opera import load_opera_disp_s1_nc
from .open_meteo import (
    infer_closed_basin_head_from_meteo,
    load_open_meteo_daily_json,
    sample_validate_open_meteo_rows,
)
from .onboarding import (
    STAGE3_PHYSICS_SHA256,
    build_staged_curated_and_fixture,
    derive_meteo_zones,
    fetch_basin_raw_archive,
    load_onboarding_spec,
    verify_onboarded_basin,
    verify_physics_unmodified,
)
from .store import audit_curated_parquet, build_curated_parquet_for_basin, build_offline_fixtures
from .unr_gnss import load_unr_tenv3_dataframe, normalize_lon_wgs84

__all__ = [
    "SENTINEL1_WAVELENGTH_M",
    "STAGE3_PHYSICS_SHA256",
    "audit_curated_parquet",
    "build_curated_parquet_for_basin",
    "build_offline_fixtures",
    "build_staged_curated_and_fixture",
    "derive_meteo_zones",
    "fetch_basin_raw_archive",
    "infer_closed_basin_head_from_meteo",
    "load_licsar_frame_observations",
    "load_onboarding_spec",
    "load_open_meteo_daily_json",
    "load_opera_disp_s1_nc",
    "load_unr_tenv3_dataframe",
    "normalize_lon_wgs84",
    "sample_validate_insar_rows",
    "sample_validate_open_meteo_rows",
    "solve_sbas_cumulative_los",
    "verify_onboarded_basin",
    "verify_physics_unmodified",
]
