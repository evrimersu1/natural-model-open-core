"""Ungridded Open-Meteo ERA5 daily meteorology adapter & closed-basin head-proxy builder."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from natural_model.ingest.unr_gnss import normalize_lon_wgs84
from natural_model.physics.mass_balance import ControlVolumeMassBalance
from natural_model.schema import EarthObservation, ObservationModality, ProvenanceClass

_SECONDS_PER_DAY = 86400.0
_MM_PER_DAY_TO_M_PER_S = 1e-3 / _SECONDS_PER_DAY
_UNIT_ZONE_AREA_M2 = 1.0  # 1 m^2 unit vertical aquifer column (head is area-invariant)


def _district_name_from_path(path: Path) -> str:
    """Derive canonical Title-case district name from open_meteo_<district>_<years>.json."""
    stem = re.sub(r"^open_meteo_", "", path.stem, flags=re.IGNORECASE)
    stem = re.sub(r"_\d{4}(?:_\d{4})?$", "", stem)
    cleaned = stem.replace("_", " ").strip()
    if not cleaned:
        raise ValueError(f"Cannot derive district name from filename: {path.name}")
    return cleaned.title()


def _parse_date_utc_epoch(date_str: str) -> int:
    dt = datetime.fromisoformat(date_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def load_open_meteo_daily_json(path: Path, basin_id: str) -> pd.DataFrame:
    """Parse Open-Meteo daily archive JSON into canonical ungridded EarthObservation rows.

    Maps daily FAO-56 reference evapotranspiration (`et0_fao_evapotranspiration`, mm/day)
    to `ObservationModality.WAPOR_ET` with `provenance_class = CALIBRATED_RETRIEVAL`,
    preserving daily `precip_mm` and `temp_c` inside `operator_meta_json`.
    """
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    js: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))

    lat = float(js["latitude"])
    lon = normalize_lon_wgs84(float(js["longitude"]))
    elevation = js.get("elevation")
    elevation_m = float(elevation) if elevation is not None else None
    district = _district_name_from_path(path)
    district_slug = district.lower().replace(" ", "_")

    daily = js.get("daily") or {}
    times = daily.get("time") or []
    et0_list = daily.get("et0_fao_evapotranspiration") or []
    precip_list = daily.get("precipitation_sum") or []
    temp_list = daily.get("temperature_2m_mean") or []

    n = min(len(times), len(et0_list))
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        et0_raw = et0_list[idx]
        if et0_raw is None:
            continue
        et0_val = float(et0_raw)
        if not np.isfinite(et0_val):
            continue

        precip_raw = precip_list[idx] if idx < len(precip_list) else 0.0
        precip_val = 0.0 if precip_raw is None else float(precip_raw)

        temp_raw = temp_list[idx] if idx < len(temp_list) else None
        temp_val = None if temp_raw is None else float(temp_raw)

        date_str = str(times[idx])
        t_start = _parse_date_utc_epoch(date_str)
        meta: dict[str, Any] = {
            "district": district,
            "precip_mm": round(precip_val, 4),
            "temp_c": round(temp_val, 3) if temp_val is not None else None,
        }
        if elevation_m is not None:
            meta["elevation_m"] = round(elevation_m, 2)

        rows.append(
            {
                "obs_id": f"meteo_{basin_id}_{district_slug}_{date_str}",
                "basin_id": basin_id,
                "station_id": district,
                "lat": lat,
                "lon": lon,
                "z_top_m": None,
                "z_bot_m": None,
                "t_start_utc": t_start,
                "t_end_utc": t_start + int(_SECONDS_PER_DAY),
                "modality": ObservationModality.WAPOR_ET.value,
                "value": et0_val,
                "unit": "mm_per_day",
                "sigma_obs": 0.5,
                "operator_id": "open_meteo_era5_et0",
                "operator_meta_json": json.dumps(meta, separators=(",", ":")),
                "provenance_class": ProvenanceClass.CALIBRATED_RETRIEVAL.value,
                "raw_source_sha256": file_sha,
            }
        )

    return pd.DataFrame(rows)


def sample_validate_open_meteo_rows(df: pd.DataFrame, max_rows: int = 25) -> int:
    """Validate a deterministic stride sample through strict Pydantic EarthObservation."""
    if df.empty:
        return 0
    step = max(1, len(df) // max_rows)
    count = 0
    for row in df.iloc[::step].itertuples(index=False):
        meta = (
            json.loads(row.operator_meta_json)
            if isinstance(row.operator_meta_json, str)
            else dict(row.operator_meta_json)
        )
        EarthObservation(
            obs_id=str(row.obs_id),
            basin_id=str(row.basin_id),
            lat=float(row.lat),
            lon=float(row.lon),
            z_top_m=None,
            z_bot_m=None,
            t_start_utc=int(row.t_start_utc),
            t_end_utc=int(row.t_end_utc),
            modality=ObservationModality(row.modality),
            value=float(row.value),
            unit=str(row.unit),
            sigma_obs=float(row.sigma_obs),
            operator_id=str(row.operator_id),
            operator_meta=meta,
            provenance_class=ProvenanceClass(row.provenance_class),
            raw_source_sha256=str(row.raw_source_sha256),
        )
        count += 1
    return count


def _extract_meta_dict(raw_meta: Any) -> dict[str, Any]:
    if isinstance(raw_meta, dict):
        return raw_meta
    if isinstance(raw_meta, str) and raw_meta:
        return json.loads(raw_meta)
    return {}


def infer_closed_basin_head_from_meteo(
    df_meteo: pd.DataFrame,
    district_id: str,
    specific_yield: float = 0.10,
    recharge_coeff: float = 0.35,
    crop_coeff: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Infer a strictly mass-conserved closed-basin (`Q_out = 0`) head proxy from daily P and ET0.

    Integrates a 1-zone `ControlVolumeMassBalance` with:
        P_eff(t) = recharge_coeff * precipitation_sum(t)
        ET_a(t)  = crop_coeff * et0_fao_evapotranspiration(t)
        Q_out    = 0.0 (endorheic / closed basin)

    Returns:
        `(times_sec, h_inferred_m, mass_closure_residual)` where `times_sec` is UTC epoch
        seconds (strictly increasing), `h_inferred_m[0] == 0.0`, and
        `mass_closure_residual < 1e-12`.
    """
    if specific_yield <= 0.0:
        raise ValueError(f"specific_yield must be > 0, got {specific_yield}")
    if recharge_coeff < 0.0:
        raise ValueError(f"recharge_coeff must be >= 0, got {recharge_coeff}")
    if crop_coeff < 0.0:
        raise ValueError(f"crop_coeff must be >= 0, got {crop_coeff}")

    sub = df_meteo
    if "modality" in sub.columns:
        sub = sub[sub["modality"] == ObservationModality.WAPOR_ET.value]
    if "operator_id" in sub.columns:
        meteo_only = sub[sub["operator_id"] == "open_meteo_era5_et0"]
        if not meteo_only.empty:
            sub = meteo_only

    target = district_id.strip().lower()
    if "station_id" in sub.columns:
        mask = sub["station_id"].astype(str).str.strip().str.lower() == target
        sub = sub[mask]
    else:
        raise ValueError("df_meteo must contain a 'station_id' column")

    if sub.empty:
        available = sorted(df_meteo["station_id"].astype(str).unique().tolist())
        raise ValueError(
            f"District '{district_id}' not found in meteorological rows. Available: {available}"
        )

    sub = sub.sort_values("t_start_utc").drop_duplicates(subset=["t_start_utc"], keep="first")
    if len(sub) < 2:
        raise ValueError(f"Need at least 2 timestamps for district '{district_id}', got {len(sub)}")

    times_sec = sub["t_start_utc"].to_numpy(dtype=np.float64)
    dt_sec = np.diff(times_sec)
    if np.any(dt_sec <= 0.0):
        raise ValueError("times_sec must be strictly increasing")

    et0_mm_day = sub["value"].to_numpy(dtype=np.float64)
    precip_mm_day = np.array(
        [float(_extract_meta_dict(m).get("precip_mm", 0.0)) for m in sub["operator_meta_json"]],
        dtype=np.float64,
    )

    # Apply daily rates [mm/day] over each interval [t_k, t_{k+1}] in m^3/s
    p_eff_m3_per_s = _UNIT_ZONE_AREA_M2 * (recharge_coeff * precip_mm_day[:-1] * _MM_PER_DAY_TO_M_PER_S)
    et_a_m3_per_s = _UNIT_ZONE_AREA_M2 * (crop_coeff * et0_mm_day[:-1] * _MM_PER_DAY_TO_M_PER_S)

    mb = ControlVolumeMassBalance(
        n_zones=1,
        zone_areas_m2=np.array([_UNIT_ZONE_AREA_M2], dtype=np.float64),
        specific_yield=float(specific_yield),
        zone_names=[str(sub["station_id"].iloc[0])],
    )
    res = mb.run_balance(
        dt_sec=dt_sec,
        initial_storage_m3=0.0,
        P_eff=p_eff_m3_per_s,
        Q_in=0.0,
        Q_import=0.0,
        ET_a=et_a_m3_per_s,
        Q_out=0.0,
        Q_pump=0.0,
        initial_head_m=np.array([0.0], dtype=np.float64),
    )

    h_inferred_m = res.head_m[:, 0].astype(np.float64, copy=True)
    h_inferred_m[0] = 0.0
    mass_closure_residual = float(res.max_relative_residual)
    return times_sec, h_inferred_m, mass_closure_residual
