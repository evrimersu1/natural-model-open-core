"""Ungridded USGS NWIS / OGC groundwater and streamgage adapters."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from natural_model.schema import ObservationModality, ProvenanceClass

FT_TO_M = 0.3048
CFS_TO_M3S = 0.028316846592


def _parse_iso_epoch(ts: str) -> int:
    clean = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def load_usgs_dv_json(
    path: Path,
    basin_id: str,
    modality: ObservationModality,
    unit_out: str,
    scale_factor: float,
    sigma_obs: float,
    operator_id: str,
) -> pd.DataFrame:
    """Parse USGS WaterServices daily-value JSON into canonical ungridded rows."""
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    js = json.loads(raw_bytes.decode("utf-8"))

    rows = []
    for ts_idx, ts in enumerate(js.get("value", {}).get("timeSeries", [])):
        si = ts["sourceInfo"]
        site_code = str(si["siteCode"][0]["value"])
        loc = si["geoLocation"]["geogLocation"]
        lat = float(loc["latitude"])
        lon = float(loc["longitude"])
        var_code = str(ts["variable"]["variableCode"][0]["value"])

        for rec in ts["values"][0].get("value", []):
            val_str = rec.get("value")
            if val_str in (None, "", "-999999"):
                continue
            try:
                val = float(val_str) * scale_factor
            except ValueError:
                continue
            dt_str = str(rec["dateTime"])
            t_utc = _parse_iso_epoch(dt_str)
            rows.append(
                {
                    "obs_id": f"usgs_dv_{basin_id}_{site_code}_{var_code}_{ts_idx}_{t_utc}",
                    "basin_id": basin_id,
                    "station_id": site_code,
                    "lat": lat,
                    "lon": lon,
                    "z_top_m": None,
                    "z_bot_m": None,
                    "t_start_utc": t_utc,
                    "t_end_utc": t_utc + 86400,
                    "modality": modality.value,
                    "value": val,
                    "unit": unit_out,
                    "sigma_obs": sigma_obs,
                    "operator_id": operator_id,
                    "operator_meta_json": json.dumps(
                        {"site_code": site_code, "usgs_param": var_code, "series_idx": ts_idx}
                    ),
                    "provenance_class": ProvenanceClass.RAW_OBSERVED.value,
                    "raw_source_sha256": file_sha,
                }
            )
    return pd.DataFrame(rows)


def load_usgs_ogc_field_gw_json(path: Path, basin_id: str) -> pd.DataFrame:
    """Parse USGS OGC field-measurements GeoJSON (parameter_code=72019 DTW ft -> m)."""
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    js = json.loads(raw_bytes.decode("utf-8"))

    rows = []
    for idx, feat in enumerate(js.get("features", [])):
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        props = feat.get("properties") or {}
        val_raw = props.get("value")
        ts_raw = props.get("time")
        if val_raw is None or not ts_raw:
            continue
        try:
            dtw_m = float(val_raw) * FT_TO_M
            t_utc = _parse_iso_epoch(str(ts_raw))
        except (ValueError, TypeError):
            continue
        loc_id = str(props.get("monitoring_location_id") or f"unknown_{idx}")
        rows.append(
            {
                "obs_id": f"usgs_ogc_{basin_id}_{loc_id}_{t_utc}_{idx}",
                "basin_id": basin_id,
                "station_id": loc_id,
                "lat": lat,
                "lon": lon,
                "z_top_m": None,
                "z_bot_m": None,
                "t_start_utc": t_utc,
                "t_end_utc": t_utc,
                "modality": ObservationModality.WELL_HEAD.value,
                "value": -dtw_m,  # Negative DTW (m below land surface -> higher = shallower water)
                "unit": "m_rel_lsd",
                "sigma_obs": 0.10,
                "operator_id": "usgs_ogc_72019_dtw",
                "operator_meta_json": json.dumps({"monitoring_location_id": loc_id, "dtw_m": round(dtw_m, 4)}),
                "provenance_class": ProvenanceClass.RAW_OBSERVED.value,
                "raw_source_sha256": file_sha,
            }
        )
    return pd.DataFrame(rows)
