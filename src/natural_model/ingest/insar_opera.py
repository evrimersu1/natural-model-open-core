"""Native NASA JPL OPERA_L3_DISP-S1_V1 NetCDF4/HDF5 InSAR adapter (NGI Principles 1 & 2).

Parses validated OPERA Level-3 Sentinel-1 Surface Displacement granules
(`OPERA_L3_DISP-S1_IW_F*_VV_<t_ref>_<t_sec>_v1.0_*.nc`, North America coverage)
into canonical ungridded `EarthObservation` rows (`ObservationModality.INSAR_LOS`,
`ProvenanceClass.CALIBRATED_RETRIEVAL`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

from natural_model.schema import EarthObservation, ObservationModality, ProvenanceClass

_OPERA_NAME_RE = re.compile(
    r"OPERA_L3_DISP-S1_IW_(F\d+)_[A-Z]{2}_(\d{8}T\d{6}Z)_(\d{8}T\d{6}Z)_"
)


def _decode_attr(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, np.ndarray) and val.size == 1:
        return _decode_attr(val.item())
    return str(val).strip()


def _parse_iso_utc(ts: str) -> int:
    clean = ts.strip().replace("Z", "+00:00")
    if re.match(r"^\d{8}T\d{6}\+00:00$", clean):
        dt = datetime.strptime(clean[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _extract_epsg_from_opera_h5(f: h5py.File) -> int:
    if "spatial_ref" in f:
        sr = f["spatial_ref"]
        for key in ("epsg_code", "crs_wkt", "spatial_ref"):
            if key in sr.attrs:
                raw = _decode_attr(sr.attrs[key])
                if raw.isdigit():
                    return int(raw)
                try:
                    epsg = CRS.from_wkt(raw).to_epsg()
                    if epsg:
                        return int(epsg)
                except Exception:
                    pass
    return 4326


def load_opera_disp_s1_nc(
    nc_path: Path,
    basin_id: str,
    *,
    bbox_wgs84: tuple[float, float, float, float] | None = None,
    look_vec: tuple[float, float, float] = (-0.64, -0.11, 0.76),
    min_coherence: float = 0.5,
    stride: int = 20,
    max_pixels: int = 500,
) -> pd.DataFrame:
    """Parse an OPERA_L3_DISP-S1_V1 NetCDF4/HDF5 granule into ungridded EarthObservation rows."""
    nc_path = Path(nc_path)
    if not nc_path.exists():
        raise FileNotFoundError(f"OPERA DISP-S1 granule not found: {nc_path}")

    lv = np.asarray(look_vec, dtype=np.float64)
    lv_norm = float(np.linalg.norm(lv))
    if lv.shape != (3,) or lv_norm <= 0.0:
        raise ValueError("look_vec must be a non-zero 3-element vector.")
    lv_unit = [round(float(x / lv_norm), 6) for x in lv]

    file_sha = hashlib.sha256(nc_path.read_bytes()).hexdigest()

    m = _OPERA_NAME_RE.search(nc_path.name)
    frame_id = m.group(1) if m else nc_path.stem[:16]
    t_start_utc = _parse_iso_utc(m.group(2)) if m else 0
    t_end_utc = _parse_iso_utc(m.group(3)) if m else 0

    with h5py.File(nc_path, "r") as f:
        if "identification" in f:
            ident = f["identification"]
            if "frame_id" in ident:
                frame_id = f"F{_decode_attr(ident['frame_id'][()])}".replace("FF", "F")
            if "reference_zero_doppler_start_time" in ident:
                t_start_utc = _parse_iso_utc(_decode_attr(ident["reference_zero_doppler_start_time"][()]))
            if "secondary_zero_doppler_start_time" in ident:
                t_end_utc = _parse_iso_utc(_decode_attr(ident["secondary_zero_doppler_start_time"][()]))

        if t_end_utc < t_start_utc:
            raise ValueError(f"Invalid OPERA epoch order in {nc_path.name}: {t_start_utc} > {t_end_utc}")

        disp_ds_name = "displacement" if "displacement" in f else "short_wavelength_displacement"
        if disp_ds_name not in f:
            raise ValueError(f"OPERA granule {nc_path.name} missing displacement dataset.")

        disp = np.asarray(f[disp_ds_name][()], dtype=np.float64)
        x_coords = np.asarray(f["x"][()], dtype=np.float64)
        y_coords = np.asarray(f["y"][()], dtype=np.float64)
        coh = np.asarray(f["temporal_coherence"][()], dtype=np.float64) if "temporal_coherence" in f else np.ones_like(disp)
        rec_mask = np.asarray(f["recommended_mask"][()], dtype=np.int64) if "recommended_mask" in f else np.ones_like(disp, dtype=np.int64)
        epsg = _extract_epsg_from_opera_h5(f)

    transformer = Transformer.from_crs(CRS.from_epsg(epsg), CRS.from_epsg(4326), always_xy=True) if epsg != 4326 else None

    ny, nx = disp.shape
    step = max(1, int(stride))
    rows: list[dict[str, Any]] = []

    for r in range(0, ny, step):
        for c in range(0, nx, step):
            val = float(disp[r, c])
            cv = float(coh[r, c])
            if not (math.isfinite(val) and math.isfinite(cv)):
                continue
            if rec_mask[r, c] == 0 or cv < min_coherence:
                continue
            xv, yv = float(x_coords[c]), float(y_coords[r])
            if transformer is not None:
                lon, lat = transformer.transform(xv, yv)
            else:
                lon, lat = xv, yv
            if bbox_wgs84 is not None:
                min_lon, min_lat, max_lon, max_lat = bbox_wgs84
                if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                    continue

            sigma_m = float(max(0.003, 0.004 / max(0.2, cv)))
            pixel_id = f"OPERA_{frame_id}_r{r:04d}_c{c:04d}"
            meta = {
                "product": "OPERA_L3_DISP-S1_V1",
                "frame_id": frame_id,
                "dataset": disp_ds_name,
                "look_vec": lv_unit,
                "coherence": round(cv, 4),
                "epsg_native": epsg,
            }
            rows.append(
                {
                    "obs_id": f"opera_{basin_id}_{pixel_id}_{t_start_utc}_{t_end_utc}",
                    "basin_id": basin_id,
                    "station_id": pixel_id,
                    "lat": round(float(lat), 6),
                    "lon": round(float(lon), 6),
                    "z_top_m": None,
                    "z_bot_m": None,
                    "t_start_utc": int(t_start_utc),
                    "t_end_utc": int(t_end_utc),
                    "modality": ObservationModality.INSAR_LOS.value,
                    "value": float(round(val, 6)),
                    "unit": "m",
                    "sigma_obs": float(round(sigma_m, 6)),
                    "operator_id": "opera_l3_disp_s1_los",
                    "operator_meta_json": json.dumps(meta, separators=(",", ":")),
                    "provenance_class": ProvenanceClass.CALIBRATED_RETRIEVAL.value,
                    "raw_source_sha256": file_sha,
                }
            )
            if len(rows) >= max_pixels:
                return pd.DataFrame(rows)

    return pd.DataFrame(rows)
