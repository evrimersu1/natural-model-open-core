#!/usr/bin/env python3
"""One-shot raw data fueling script for Valley of Mexico / CDMX (mexico_cdmx, Mexico).

Fetches 100% REAL zero-auth public observations with SHA-256 sidecars:
  1. UNR NGL DataHoldings discovery inside Valley of Mexico + volcanic bedrock rim
     (lon -99.55..-98.65, lat 19.05..19.90) -> downloads every available IGS20/NA
     daily 3D .tenv3 GNSS time series (MMX1, ICMX, MXTX, UNVA, UTUL, MXAZ, TNGF, etc.).
  2. Open-Meteo ERA5 historical daily precipitation_sum & et0_fao_evapotranspiration
     (2015-2026) for 5 Valley of Mexico hydrogeologic zones spanning the lacustrine
     clay bowl and surrounding volcanic foothills.

Never synthesizes or mocks missing data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
CDMX_RAW = REPO_ROOT / "data/raw/mexico_cdmx"

# Valley of Mexico lacustrine basin + Pedregal/Guadalupe/Cruces rim (excludes Popocatepetl slopes)
CDMX_BBOX_EXACT = (-99.35, 19.15, -98.80, 19.70)  # min_lon, min_lat, max_lon, max_lat
CDMX_GNSS_SEARCH = (-99.35, 19.15, -98.80, 19.70)

ZONES = {
    "Texcoco_AICM": (19.4363, -99.0721),
    "Iztapalapa_Tlahuac": (19.3200, -99.0350),
    "Centro_Historico": (19.4326, -99.1332),
    "Chalco_Xochimilco": (19.2610, -98.9600),
    "Ecatepec_North": (19.5990, -99.0480),
}

HEADERS = {
    "User-Agent": "natural-model-cdmx-fetcher/0.1 (hydrogeomechanical research; mexico_cdmx)",
    "Accept": "application/json, text/plain, */*",
}


def normalize_lon(lon: float) -> float:
    w = ((lon + 180.0) % 360.0) - 180.0
    return 180.0 if w == -180.0 and lon > 0 else w


def write_raw(rel_path: str, data: bytes, source_url: str) -> dict[str, Any]:
    out_path = CDMX_RAW / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{digest}  {out_path.name}\n", encoding="utf-8"
    )
    return {
        "file": str(out_path.relative_to(REPO_ROOT)),
        "bytes": len(data),
        "sha256": digest,
        "source_url": source_url,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def fetch_unr_cdmx(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    cat_path = CDMX_RAW / "gnss/cdmx_unr_catalog.json"
    if cat_path.exists():
        candidates = json.loads(cat_path.read_text(encoding="utf-8"))
        print(f"[UNR] Using cached catalog ({len(candidates)} stations).")
        records.append(
            {
                "file": str(cat_path.relative_to(REPO_ROOT)),
                "bytes": cat_path.stat().st_size,
                "sha256": hashlib.sha256(cat_path.read_bytes()).hexdigest(),
                "source_url": "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt",
            }
        )
    else:
        holdings_url = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
        print(f"[UNR] Fetching station holdings from {holdings_url} ...")
        r = client.get(holdings_url, timeout=60.0)
        r.raise_for_status()

        min_lon, min_lat, max_lon, max_lat = CDMX_GNSS_SEARCH
        candidates = []
        for line in r.text.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 11:
                continue
            sta = parts[0].strip()
            try:
                lat = float(parts[1])
                lon = normalize_lon(float(parts[2]))
                dt_beg = parts[7]
                dt_end = parts[8]
                n_obs = int(parts[10])
            except ValueError:
                continue
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
            if dt_end < "2018-01-01" or n_obs < 300:
                continue
            candidates.append(
                {
                    "station_id": sta,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "beg": dt_beg,
                    "end": dt_end,
                    "n_obs": n_obs,
                }
            )

        candidates.sort(key=lambda x: x["station_id"])
        print(f"[UNR] Found {len(candidates)} candidate stations in Valley of Mexico + rim.")
        cat_bytes = (json.dumps(candidates, indent=2) + "\n").encode("utf-8")
        records.append(write_raw("gnss/cdmx_unr_catalog.json", cat_bytes, holdings_url))

    for c in candidates:
        sta = c["station_id"]
        cached = CDMX_RAW / f"gnss/{sta}.NA.tenv3"
        if cached.exists() and cached.stat().st_size > 500:
            records.append(
                {
                    "file": str(cached.relative_to(REPO_ROOT)),
                    "bytes": cached.stat().st_size,
                    "sha256": hashlib.sha256(cached.read_bytes()).hexdigest(),
                    "source_url": f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/NA/{sta}.NA.tenv3",
                    "station_meta": c,
                }
            )
            continue
        urls = [
            f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/NA/{sta}.NA.tenv3",
            f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{sta}.tenv3",
            f"https://geodesy.unr.edu/gps_timeseries/tenv3/NA/{sta}.NA.tenv3",
        ]
        downloaded = False
        for u in urls:
            resp = client.get(u, timeout=45.0)
            if resp.status_code == 200 and len(resp.content) > 500 and b"site" in resp.content[:120].lower():
                rec = write_raw(f"gnss/{sta}.NA.tenv3", resp.content, u)
                rec["station_meta"] = c
                records.append(rec)
                print(f"  [OK] {sta}: {len(resp.content):,} bytes ({c['beg']}..{c['end']}, n={c['n_obs']})")
                downloaded = True
                break
        if not downloaded:
            print(f"  [SKIP] {sta}: no accessible IGS20/NA tenv3")

    return records


def fetch_open_meteo_cdmx(client: httpx.Client) -> list[dict[str, Any]]:
    import time

    records: list[dict[str, Any]] = []
    for name, (lat, lon) in ZONES.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat:.4f}&longitude={lon:.4f}"
            "&start_date=2015-01-01&end_date=2025-12-31"
            "&daily=precipitation_sum,et0_fao_evapotranspiration,temperature_2m_mean"
            "&timezone=UTC"
        )
        cached = CDMX_RAW / f"meteo/open_meteo_{name.lower()}.json"
        if cached.exists() and cached.stat().st_size > 1000:
            records.append(
                {
                    "file": str(cached.relative_to(REPO_ROOT)),
                    "bytes": cached.stat().st_size,
                    "sha256": hashlib.sha256(cached.read_bytes()).hexdigest(),
                    "source_url": url,
                }
            )
            print(f"  [CACHED] {name}")
            continue
        print(f"[Open-Meteo] Fetching {name} ({lat:.4f}, {lon:.4f}) ...")
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                r = client.get(url, timeout=90.0)
                r.raise_for_status()
                payload = r.json()
                payload["district_name"] = name
                payload["basin_id"] = "mexico_cdmx"
                raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
                records.append(write_raw(f"meteo/open_meteo_{name.lower()}.json", raw_bytes, url))
                n_days = len(payload.get("daily", {}).get("time", []))
                print(f"  [OK] {name}: {n_days} daily ERA5 records")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                print(f"  [RETRY {attempt}/3] {name}: {exc}")
                time.sleep(2.0 * attempt)
        if last_exc is not None:
            raise last_exc
    return records


def main() -> int:
    CDMX_RAW.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=HEADERS, follow_redirects=True) as client:
        gnss_recs = fetch_unr_cdmx(client)
        meteo_recs = fetch_open_meteo_cdmx(client)

    manifest = {
        "basin_id": "mexico_cdmx",
        "bbox_wgs84": CDMX_BBOX_EXACT,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": gnss_recs + meteo_recs,
    }
    (CDMX_RAW / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"CDMX_RAW_FETCH_OK files={len(manifest['files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
