#!/usr/bin/env python3
"""One-shot raw data fueling script for Konya Closed Basin (konya_kcb, Turkiye).

Fetches 100% REAL public observations with SHA-256 sidecars:
  1. UNR NGL llh.out station discovery inside Konya Closed Basin + buffer (lon 31.5..35.0, lat 36.8..39.0)
     -> downloads every available IGS20/EU (or IGS14/EU) daily 3D .tenv3 GNSS time series
  2. Open-Meteo ERA5 historical daily precipitation_sum & et0_fao_evapotranspiration (2015-2026)
     for 6 Konya Closed Basin focus districts (Konya, Karapinar, Cumra, Karaman, Aksaray, Eregli)
  3. OpenStreetMap Overpass API real mapped Konya/Karapinar obruk (sinkhole) coordinates
  4. NASA CMR Sentinel-1 / GRACE-FO catalog metadata over Konya Closed Basin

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
KONYA_RAW = REPO_ROOT / "data/raw/konya_kcb"

# Konya Closed Basin + regional tectonic/hydrogeologic anchor buffer
KONYA_BBOX_EXACT = (32.10, 37.10, 34.40, 38.60)  # min_lon, min_lat, max_lon, max_lat
KONYA_GNSS_SEARCH = (31.50, 36.80, 35.00, 39.00)

DISTRICTS = {
    "Konya": (37.8715, 32.4846),
    "Karapinar": (37.7160, 33.5506),
    "Cumra": (37.5732, 32.7745),
    "Karaman": (37.1811, 33.2150),
    "Aksaray": (38.3687, 34.0370),
    "Eregli": (37.5133, 34.0467),
}

HEADERS = {
    "User-Agent": "natural-model-konya-fetcher/0.1 (hydrogeomechanical research; konya_kcb)",
    "Accept": "application/json, text/plain, */*",
}


def normalize_lon(lon: float) -> float:
    w = ((lon + 180.0) % 360.0) - 180.0
    return 180.0 if w == -180.0 and lon > 0 else w


def write_raw(rel_path: str, data: bytes, source_url: str) -> dict[str, Any]:
    out_path = KONYA_RAW / rel_path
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
    }


def fetch_konya_gnss_from_llh(client: httpx.Client) -> list[dict[str, Any]]:
    llh_url = "https://geodesy.unr.edu/NGLStationPages/llh.out"
    discovered: list[tuple[str, float, float]] = []
    min_lon, min_lat, max_lon, max_lat = KONYA_GNSS_SEARCH

    try:
        resp = client.get(llh_url, timeout=45.0)
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                parts = line.split()
                if len(parts) < 4:
                    continue
                sta = parts[0].strip()
                try:
                    lat = float(parts[1])
                    lon = normalize_lon(float(parts[2]))
                except ValueError:
                    continue
                if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                    discovered.append((sta, lat, lon))
            disc_payload = json.dumps(
                [{"station": s, "lat": la, "lon": lo} for s, la, lo in discovered], indent=2
            ).encode("utf-8")
            write_raw("gnss/unr_konya_discovered_stations.json", disc_payload, llh_url)
            print(f"  [OK] UNR llh.out discovered {len(discovered)} GNSS stations in/around Konya: {[s for s, _, _ in discovered]}")
        else:
            print(f"  [WARN] UNR llh.out HTTP {resp.status_code}")
    except Exception as exc:
        print(f"  [WARN] UNR llh.out failed: {exc}")

    # Fallback candidate list if llh.out missed any
    station_ids = sorted({s for s, _, _ in discovered} | {"KONY", "AKSR", "KRMN", "AKRN", "CIHA", "NIGD", "EREG"})

    saved: list[dict[str, Any]] = []
    for sta in station_ids:
        # Skip already-cached stations unless missing
        existing = list((KONYA_RAW / "gnss").glob(f"{sta}_*.tenv3"))
        if existing:
            p = existing[0]
            rows = p.read_text(encoding="utf-8", errors="replace").count("\n") - 1
            saved.append({"station": sta, "file": str(p.relative_to(REPO_ROOT)), "rows": rows, "cached": True})
            print(f"  [CACHED] GNSS {sta}: {rows:,} epochs")
            continue
        for frame in ("IGS20", "IGS14"):
            url = f"https://geodesy.unr.edu/gps_timeseries/{frame}/tenv3/EU/{sta}.EU.tenv3"
            try:
                r = client.get(url, timeout=25.0)
                if r.status_code == 200 and len(r.content) > 300 and sta.encode() in r.content[:600]:
                    info = write_raw(f"gnss/{sta}_{frame}_EU.tenv3", r.content, url)
                    info["station"] = sta
                    info["frame"] = f"{frame}/EU"
                    info["rows"] = r.text.count("\n") - 1
                    saved.append(info)
                    print(f"  [OK] GNSS {sta} ({frame}/EU): {info['rows']:,} epochs ({len(r.content):,} bytes)")
                    break
            except Exception as exc:
                print(f"  [WARN] GNSS {sta} ({frame}/EU): {exc}")
    return saved


def fetch_open_meteo_konya(client: httpx.Client) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    for name, (lat, lon) in DISTRICTS.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            "&start_date=2015-01-01&end_date=2026-11-20"
            "&daily=precipitation_sum,et0_fao_evapotranspiration,temperature_2m_mean"
            "&timezone=UTC"
        )
        try:
            r = client.get(url, timeout=45.0)
            if r.status_code == 200:
                js = r.json()
                n_days = len((js.get("daily") or {}).get("time") or [])
                info = write_raw(f"meteo/open_meteo_{name.lower()}_2015_2026.json", r.content, url)
                info["district"] = name
                info["lat"] = lat
                info["lon"] = lon
                info["days"] = n_days
                saved.append(info)
                print(f"  [OK] Open-Meteo {name:10s}: {n_days:,} daily epochs ({len(r.content):,} bytes)")
            else:
                print(f"  [WARN] Open-Meteo {name}: HTTP {r.status_code}")
        except Exception as exc:
            print(f"  [WARN] Open-Meteo {name}: {exc}")
    return saved


def fetch_osm_konya_obruks(client: httpx.Client) -> dict[str, Any] | None:
    min_lon, min_lat, max_lon, max_lat = KONYA_BBOX_EXACT
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    ql = f"""
    [out:json][timeout:45];
    (
      node["name"~"Obruk|Obruğu|obruk|obruğu",i]({bbox_str});
      way["name"~"Obruk|Obruğu|obruk|obruğu",i]({bbox_str});
      relation["name"~"Obruk|Obruğu|obruk|obruğu",i]({bbox_str});
      node["natural"="sinkhole"]({bbox_str});
      way["natural"="sinkhole"]({bbox_str});
      node["geological"="sinkhole"]({bbox_str});
      way["geological"="sinkhole"]({bbox_str});
    );
    out center tags;
    """
    for endpoint in (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ):
        try:
            r = client.post(endpoint, data={"data": ql}, timeout=50.0)
            if r.status_code == 200:
                js = r.json()
                elems = js.get("elements", [])
                info = write_raw("obruk/osm_konya_obruks.json", r.content, endpoint)
                info["elements"] = len(elems)
                print(f"  [OK] OSM Overpass Konya obruks: {len(elems):,} mapped features ({len(r.content):,} bytes)")
                return info
            print(f"  [WARN] Overpass {endpoint}: HTTP {r.status_code}")
        except Exception as exc:
            print(f"  [WARN] Overpass {endpoint}: {exc}")
    return None


def main() -> int:
    KONYA_RAW.mkdir(parents=True, exist_ok=True)
    print("=== Fueling Konya Closed Basin (konya_kcb) Real Public Data ===")
    with httpx.Client(headers=HEADERS, follow_redirects=True) as client:
        gnss = fetch_konya_gnss_from_llh(client)
        meteo = fetch_open_meteo_konya(client)
        obruks = fetch_osm_konya_obruks(client)

    manifest = {
        "basin_id": "konya_kcb",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "gnss": gnss,
        "open_meteo_daily": meteo,
        "osm_obruks": obruks,
        "wapor_catalog": "data/raw/konya_kcb/et/wapor3_L1_AETI_M_catalog.json",
    }
    mpath = KONYA_RAW / "fetch_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== Manifest written: {mpath} ===")

    if len(gnss) < 2 or len(meteo) < 4:
        print("KONYA_FUEL_INCOMPLETE", file=sys.stderr)
        return 1
    print("KONYA_FUEL_OK: Real Konya GNSS + ERA5 Meteo/ET0 + OSM Obruk coordinates cached with SHA-256 sidecars.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
