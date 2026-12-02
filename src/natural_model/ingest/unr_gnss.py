"""Ungridded UNR Nevada Geodetic Lab (.tenv3) continuous 3D GNSS adapter."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from natural_model.schema import EarthObservation, ObservationModality, ProvenanceClass

_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)


def normalize_lon_wgs84(lon_deg: float) -> float:
    """Wrap longitude into [-180, 180] (fixes UNR Eastern Hemisphere values like -327.49 -> +32.51)."""
    wrapped = ((lon_deg + 180.0) % 360.0) - 180.0
    return 180.0 if wrapped == -180.0 and lon_deg > 0 else wrapped


def load_unr_tenv3_dataframe(path: Path, basin_id: str, min_year: float = 2014.0) -> pd.DataFrame:
    """Parse raw .tenv3 into canonical ungridded EarthObservation rows (vertical component u_z)."""
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()

    df = pd.read_csv(path, sep=r"\s+")
    up_col = next(c for c in df.columns if "up(m)" in c)
    u0_col = next(c for c in df.columns if "u0(m)" in c)
    east_col = next(c for c in df.columns if "east(m)" in c)
    e0_col = next(c for c in df.columns if "e0(m)" in c)
    north_col = next(c for c in df.columns if "north(m)" in c)
    n0_col = next(c for c in df.columns if "n0(m)" in c)
    sig_u_col = next(c for c in df.columns if "sig_u" in c)
    lat_col = next(c for c in df.columns if "latitude" in c)
    lon_col = next(c for c in df.columns if "longitude" in c)
    mjd_col = next(c for c in df.columns if "MJD" in c)

    df = df[df["yyyy.yyyy"] >= min_year].copy()
    if df.empty:
        return pd.DataFrame()

    site = str(df["site"].iloc[0]).strip()
    frame_tag = path.stem.replace(f"{site}_", "")
    up_m = (df[u0_col].astype(float) + df[up_col].astype(float)).to_numpy()
    east_m = (df[e0_col].astype(float) + df[east_col].astype(float)).to_numpy()
    north_m = (df[n0_col].astype(float) + df[north_col].astype(float)).to_numpy()
    # Relative 3D displacement anchored to first valid epoch in window
    u_rel_m = up_m - up_m[0]
    e_rel_m = east_m - east_m[0]
    n_rel_m = north_m - north_m[0]
    sig_u = df[sig_u_col].astype(float).clip(lower=1e-4).to_numpy()
    lats = df[lat_col].astype(float).to_numpy()
    lons = [normalize_lon_wgs84(float(x)) for x in df[lon_col].astype(float).to_numpy()]
    mjds = df[mjd_col].astype(int).to_numpy()

    epoch_base = int(_MJD_EPOCH.timestamp())
    t_starts = [epoch_base + int(m) * 86400 for m in mjds]
    obs_ids = [f"gnss_{basin_id}_{site}_{m}" for m in mjds]

    return pd.DataFrame(
        {
            "obs_id": obs_ids,
            "basin_id": basin_id,
            "station_id": site,
            "lat": lats,
            "lon": lons,
            "z_top_m": None,
            "z_bot_m": None,
            "t_start_utc": t_starts,
            "t_end_utc": [t + 86400 for t in t_starts],
            "modality": ObservationModality.GNSS_3D.value,
            "value": u_rel_m,
            "unit": "m_up_rel",
            "sigma_obs": sig_u,
            "operator_id": f"unr_gnss_vertical_{frame_tag}",
            "operator_meta_json": [
                (
                    f'{{"station":"{site}","frame":"{frame_tag}",'
                    f'"u_abs_m":{u:.5f},"e_rel_m":{e:.5f},"n_rel_m":{n:.5f}}}'
                )
                for u, e, n in zip(up_m, e_rel_m, n_rel_m)
            ],
            "provenance_class": ProvenanceClass.RAW_OBSERVED.value,
            "raw_source_sha256": file_sha,
        }
    )


def sample_validate_gnss_rows(df: pd.DataFrame, max_rows: int = 25) -> int:
    """Validate a deterministic stride sample through strict Pydantic EarthObservation."""
    if df.empty:
        return 0
    step = max(1, len(df) // max_rows)
    count = 0
    for row in df.iloc[::step].itertuples(index=False):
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
            operator_meta={"station": str(row.station_id)},
            provenance_class=ProvenanceClass(row.provenance_class),
            raw_source_sha256=str(row.raw_source_sha256),
        )
        count += 1
    return count
