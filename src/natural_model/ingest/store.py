"""Curated ungridded DuckDB/Parquet provenance store builder & auditor."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from natural_model.ingest.insar_licsar import (
    load_licsar_frame_observations,
    sample_validate_insar_rows,
)
from natural_model.ingest.insar_opera import load_opera_disp_s1_nc
from natural_model.ingest.open_meteo import (
    load_open_meteo_daily_json,
    sample_validate_open_meteo_rows,
)
from natural_model.ingest.unr_gnss import load_unr_tenv3_dataframe, sample_validate_gnss_rows
from natural_model.ingest.usgs_nwis import (
    CFS_TO_M3S,
    FT_TO_M,
    load_usgs_dv_json,
    load_usgs_ogc_field_gw_json,
)
from natural_model.schema import ObservationModality, ProvenanceClass


def build_curated_parquet_for_basin(repo_root: Path, basin_id: str) -> dict[str, Any]:
    raw_dir = repo_root / "data/raw" / basin_id
    curated_dir = repo_root / "data/curated"
    curated_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []

    gnss_dir = raw_dir / "gnss"
    if gnss_dir.exists():
        for p in sorted(gnss_dir.glob("*.tenv3")):
            df = load_unr_tenv3_dataframe(p, basin_id=basin_id, min_year=2014.0)
            if not df.empty:
                sample_validate_gnss_rows(df)
                frames.append(df)

    if basin_id == "tule_5_022_13":
        gw_dv = raw_dir / "usgs/tule_gw_extensometer_dv.json"
        if gw_dv.exists():
            frames.append(
                load_usgs_dv_json(
                    gw_dv,
                    basin_id=basin_id,
                    modality=ObservationModality.WELL_HEAD,
                    unit_out="m_rel_lsd",
                    scale_factor=-FT_TO_M,  # DTW ft -> negative m relative to land surface
                    sigma_obs=0.05,
                    operator_id="usgs_dv_72019_dtw",
                )
            )
        q_dv = raw_dir / "usgs/tule_streamgages_dv.json"
        if q_dv.exists():
            frames.append(
                load_usgs_dv_json(
                    q_dv,
                    basin_id=basin_id,
                    modality=ObservationModality.STREAMGAGE_Q,
                    unit_out="m3_per_s",
                    scale_factor=CFS_TO_M3S,
                    sigma_obs=0.08,
                    operator_id="usgs_dv_00060_discharge",
                )
            )
        field_gw = raw_dir / "usgs/tule_field_gw_2014_present.json"
        if field_gw.exists():
            frames.append(load_usgs_ogc_field_gw_json(field_gw, basin_id=basin_id))

    meteo_dir = raw_dir / "meteo"
    if meteo_dir.exists():
        for p in sorted(meteo_dir.glob("open_meteo_*.json")):
            df = load_open_meteo_daily_json(p, basin_id=basin_id)
            if not df.empty:
                sample_validate_open_meteo_rows(df)
                frames.append(df)

    insar_dir = raw_dir / "insar"
    if insar_dir.exists():
        # 1. COMET-LiCSAR frame directories (geography-agnostic: works for both Tule & Konya)
        for sub in sorted(insar_dir.iterdir()):
            if not sub.is_dir():
                continue
            if (sub / "metadata" / f"{sub.name}.geo.U.tif").exists() and (sub / "interferograms").is_dir():
                try:
                    df_insar = load_licsar_frame_observations(sub, basin_id=basin_id)
                except ValueError:
                    # Skip sparse/incomplete secondary frames gracefully while keeping valid frames
                    continue
                if not df_insar.empty:
                    sample_validate_insar_rows(df_insar)
                    frames.append(df_insar)
        # 2. Native NASA OPERA_L3_DISP-S1_V1 .nc granules if cached
        for nc_file in sorted(insar_dir.glob("OPERA_L3_DISP-S1_*.nc")):
            df_op = load_opera_disp_s1_nc(nc_file, basin_id=basin_id)
            if not df_op.empty:
                sample_validate_insar_rows(df_op)
                frames.append(df_op)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError(f"No raw observations found for basin {basin_id} in {raw_dir}")

    combined = pd.concat(non_empty, ignore_index=True).drop_duplicates(subset=["obs_id"])
    out_parquet = curated_dir / f"{basin_id}_observations.parquet"
    combined.to_parquet(out_parquet, index=False)

    by_modality = combined["modality"].value_counts().to_dict()
    return {
        "basin_id": basin_id,
        "parquet": str(out_parquet.relative_to(repo_root)),
        "rows": int(len(combined)),
        "bytes": int(out_parquet.stat().st_size),
        "by_modality": {str(k): int(v) for k, v in by_modality.items()},
    }


def audit_curated_parquet(parquet_path: Path) -> dict[str, Any]:
    """Run strict DuckDB SQL provenance, bounds, and zero-simulation-mixing checks."""
    con = duckdb.connect()
    q = f"""
    SELECT
        COUNT(*) AS n_rows,
        SUM(CASE WHEN provenance_class = '{ProvenanceClass.PHYSICS_SIMULATED.value}' THEN 1 ELSE 0 END) AS n_sim,
        SUM(CASE WHEN provenance_class IS NULL OR raw_source_sha256 IS NULL OR length(raw_source_sha256) < 16 THEN 1 ELSE 0 END) AS n_bad_prov,
        SUM(CASE WHEN sigma_obs <= 0 OR sigma_obs IS NULL THEN 1 ELSE 0 END) AS n_bad_sigma,
        SUM(CASE WHEN lat < -90 OR lat > 90 OR lon < -180 OR lon > 180 THEN 1 ELSE 0 END) AS n_bad_coords,
        SUM(CASE WHEN t_end_utc < t_start_utc THEN 1 ELSE 0 END) AS n_bad_time,
        COUNT(DISTINCT station_id) AS n_stations
    FROM read_parquet('{parquet_path.as_posix()}')
    """
    row = con.execute(q).fetchone()
    n_rows, n_sim, n_bad_prov, n_bad_sigma, n_bad_coords, n_bad_time, n_stations = [int(x) for x in row]
    violations = []
    if n_rows == 0:
        violations.append("EMPTY_PARQUET")
    if n_sim > 0:
        violations.append(f"SIMULATED_MIXED_INTO_REAL:{n_sim}")
    if n_bad_prov > 0:
        violations.append(f"BAD_PROVENANCE:{n_bad_prov}")
    if n_bad_sigma > 0:
        violations.append(f"BAD_SIGMA:{n_bad_sigma}")
    if n_bad_coords > 0:
        violations.append(f"BAD_COORDS:{n_bad_coords}")
    if n_bad_time > 0:
        violations.append(f"BAD_TIME:{n_bad_time}")
    return {
        "parquet": parquet_path.name,
        "n_rows": n_rows,
        "n_stations": n_stations,
        "violations": violations,
    }


def build_offline_fixtures(repo_root: Path) -> dict[str, Any]:
    """Materialize deterministic <5 MB real observation fixtures into data/fixtures/ for offline sprints."""
    curated_dir = repo_root / "data/curated"
    fix_dir = repo_root / "data/fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    cfg_dir = repo_root / "configs/basins"
    configured_ids = sorted(p.stem for p in cfg_dir.glob("*.json")) if cfg_dir.exists() else []
    basin_ids = [bid for bid in configured_ids if (curated_dir / f"{bid}_observations.parquet").exists()]
    if not basin_ids:
        basin_ids = ["tule_5_022_13", "konya_kcb"]
    for basin_id in basin_ids:
        src = curated_dir / f"{basin_id}_observations.parquet"
        df = pd.read_parquet(src)
        is_gnss = df["modality"] == ObservationModality.GNSS_3D.value
        is_open_meteo = df["operator_id"] == "open_meteo_era5_et0"
        is_insar_ifg = df["operator_id"] == "comet_licsar_ifg_los_disp"
        # Keep ALL wells, streamgages, and dense InSAR velocity grid rows (compact & needed for spatial gradients)
        other = df[~(is_gnss | is_open_meteo | is_insar_ifg)]

        gnss = df[is_gnss].sort_values(["station_id", "t_start_utc"])
        if not gnss.empty:
            counts = gnss.groupby("station_id")["station_id"].transform("count")
            pos = gnss.groupby("station_id").cumcount()
            gnss_fixture = gnss[(counts < 500) | (pos % 7 == 0) | (pos == counts - 1)]
        else:
            gnss_fixture = gnss

        meteo = df[is_open_meteo].sort_values(["station_id", "t_start_utc"])
        if not meteo.empty:
            m_counts = meteo.groupby("station_id")["station_id"].transform("count")
            m_pos = meteo.groupby("station_id").cumcount()
            meteo_fixture = meteo[(m_counts < 500) | (m_pos % 7 == 0) | (m_pos == m_counts - 1)]
        else:
            meteo_fixture = meteo

        insar_ifg = df[is_insar_ifg].sort_values(["station_id", "t_start_utc", "t_end_utc"])
        if not insar_ifg.empty:
            # Keep every 3rd spatial node PLUS all IFG nodes within 6 km of any basin GNSS monument
            # so offline fixture CI reproduces exact causal InSAR-PDE validation without radius widening
            unique_nodes = sorted(insar_ifg["station_id"].astype(str).unique().tolist())
            keep_nodes = set(unique_nodes[::3])
            if not gnss.empty:
                gnss_coords = gnss.groupby("station_id")[["lat", "lon"]].mean().to_numpy(dtype=float)
                node_coords = insar_ifg.groupby("station_id")[["lat", "lon"]].first()
                n_lats = node_coords["lat"].to_numpy(dtype=float)
                n_lons = node_coords["lon"].to_numpy(dtype=float)
                n_ids = node_coords.index.astype(str).tolist()
                for glat, glon in gnss_coords:
                    cos_l = max(1e-6, math.cos(math.radians(float(glat))))
                    dkm = ((n_lons - glon) * 111.32 * cos_l) ** 2 + ((n_lats - glat) * 111.32) ** 2
                    for nid, d2 in zip(n_ids, dkm):
                        if d2 <= 36.0:
                            keep_nodes.add(nid)
            insar_ifg_fixture = insar_ifg[insar_ifg["station_id"].astype(str).isin(keep_nodes)]
        else:
            insar_ifg_fixture = insar_ifg

        parts = [part for part in (other, gnss_fixture, meteo_fixture, insar_ifg_fixture) if not part.empty]
        fixture = pd.concat(parts, ignore_index=True)
        out = fix_dir / f"{basin_id}_fixture.parquet"
        fixture.to_parquet(out, index=False)
        summary[basin_id] = {
            "file": str(out.relative_to(repo_root)),
            "rows": int(len(fixture)),
            "bytes": int(out.stat().st_size),
        }

    total_bytes = sum(v["bytes"] for v in summary.values())
    assert total_bytes < 5 * 1024 * 1024, f"Fixtures exceed 5 MB cap: {total_bytes}"
    manifest = fix_dir / "fixtures_manifest.json"
    manifest.write_text(json.dumps({"total_bytes": total_bytes, "basins": summary}, indent=2) + "\n", encoding="utf-8")
    return {"total_bytes": total_bytes, "basins": summary}
