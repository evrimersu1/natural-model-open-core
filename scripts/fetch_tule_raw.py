#!/usr/bin/env python3
"""One-shot raw data fueling script for Path Beta (Tule 5-022.13 + Konya GNSS/WaPOR anchors).

Fetches 100% REAL public observations with SHA-256 sidecars:
  1. UNR Nevada Geodetic Lab IGS20 plate-fixed .tenv3 daily 3D GNSS:
       - Tule (NA plate): P566, P565, P056, P563, P564, CRCN
       - Turkiye (EU plate): ANKR, MERS, KONY, KARA
  2. USGS Water Data OGC API v0:
       - Tule monitoring locations (site_type_code=GW, bbox-filtered)
       - Tule groundwater field measurements (parameter_code=72019, 2014-present)
       - Tule daily streamgages & Pixley continuous GW (cached)
  3. NASA CMR OPERA_L3_DISP-S1_V1 30m InSAR granule catalog (cached)
  4. FAO WaPOR v3 L1-AETI-M monthly actual ET catalog (Konya / global, no API key)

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
TULE_RAW = REPO_ROOT / "data/raw/tule_5_022_13"
KONYA_RAW = REPO_ROOT / "data/raw/konya_kcb"

TULE_BBOX = (-119.55, 35.75, -118.85, 36.22)  # min_lon, min_lat, max_lon, max_lat
TULE_GNSS = ["P566", "P565", "P056", "P563", "P564", "CRCN"]
TR_GNSS = ["ANKR", "MERS", "KONY", "KARA"]

HEADERS = {
    "User-Agent": "natural-model-stage0-fetcher/0.1 (scientific hydrology research)",
    "Accept": "application/json, text/plain, */*",
}


def write_raw(base_dir: Path, rel_path: str, data: bytes, source_url: str) -> dict[str, Any]:
    out_path = base_dir / rel_path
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


def fetch_unr_gnss(
    client: httpx.Client, stations: list[str], plate: str, out_dir: Path
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sta in stations:
        fetched = False
        for frame in ("IGS20", "IGS14"):
            url = f"https://geodesy.unr.edu/gps_timeseries/{frame}/tenv3/{plate}/{sta}.{plate}.tenv3"
            try:
                resp = client.get(url, timeout=30.0)
                if resp.status_code == 200 and len(resp.content) > 300 and sta.encode() in resp.content[:600]:
                    info = write_raw(out_dir, f"gnss/{sta}_{frame}_{plate}.tenv3", resp.content, url)
                    info["station"] = sta
                    info["frame"] = f"{frame}/{plate}"
                    info["rows"] = resp.text.count("\n") - 1
                    records.append(info)
                    print(f"  [OK] GNSS {sta} ({frame}/{plate}): {info['rows']:,} daily epochs ({len(resp.content):,} bytes)")
                    fetched = True
                    break
            except Exception as exc:
                print(f"  [WARN] GNSS {sta} ({frame}/{plate}): {exc}")
        if not fetched:
            print(f"  [MISS] GNSS {sta} ({plate})")
    return records


def fetch_usgs_ogc_field_measurements(client: httpx.Client) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    min_lon, min_lat, max_lon, max_lat = TULE_BBOX
    base_url = (
        "https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items"
        f"?f=json&bbox={min_lon},{min_lat},{max_lon},{max_lat}"
        "&parameter_code=72019&time=2014-01-01/..&limit=5000"
    )
    all_features: list[dict[str, Any]] = []
    url: str | None = base_url
    pages = 0
    while url and pages < 4:
        try:
            resp = client.get(url, timeout=60.0)
            if resp.status_code != 200:
                print(f"  [WARN] USGS field-measurements page {pages+1} HTTP {resp.status_code}")
                break
            js = resp.json()
            feats = js.get("features", [])
            all_features.extend(feats)
            pages += 1
            next_link = next((lk["href"] for lk in js.get("links", []) if lk.get("rel") == "next"), None)
            url = next_link if feats else None
        except Exception as exc:
            print(f"  [WARN] USGS field-measurements page {pages+1}: {exc}")
            break

    if all_features:
        # Enforce strict Tule bbox check on returned feature geometries
        in_bbox = []
        for f in all_features:
            coords = (f.get("geometry") or {}).get("coordinates") or []
            if len(coords) >= 2 and min_lon <= coords[0] <= max_lon and min_lat <= coords[1] <= max_lat:
                in_bbox.append(f)
        payload = json.dumps({"type": "FeatureCollection", "features": in_bbox}).encode("utf-8")
        info = write_raw(TULE_RAW, "usgs/tule_field_gw_2014_present.json", payload, base_url)
        info["feature_count"] = len(in_bbox)
        saved.append(info)
        print(f"  [OK] USGS OGC field-measurements (72019, >=2014): {len(in_bbox):,} readings in Tule bbox ({len(payload):,} bytes)")

    # Also filter cached monitoring-locations strictly to Tule bbox
    loc_raw = TULE_RAW / "usgs/tule_ogc_gw_locations.json"
    if loc_raw.exists():
        js = json.loads(loc_raw.read_text(encoding="utf-8"))
        feats = js.get("features", [])
        in_bbox_locs = [
            f for f in feats
            if len((f.get("geometry") or {}).get("coordinates") or []) >= 2
            and min_lon <= f["geometry"]["coordinates"][0] <= max_lon
            and min_lat <= f["geometry"]["coordinates"][1] <= max_lat
        ]
        print(f"  [OK] Cached USGS OGC GW locations: {len(feats):,} total, {len(in_bbox_locs):,} strictly in Tule bbox")
        if len(in_bbox_locs) < 50:
            # Query explicitly with proper spatial filter if initial query was unpaginated
            loc_url = (
                "https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items"
                f"?f=json&bbox={min_lon},{min_lat},{max_lon},{max_lat}&limit=5000"
            )
            try:
                resp = client.get(loc_url, timeout=60.0)
                if resp.status_code == 200:
                    f2 = resp.json().get("features", [])
                    saved.append(write_raw(TULE_RAW, "usgs/tule_ogc_locations_exact.json", resp.content, loc_url))
                    print(f"  [OK] USGS OGC exact-bbox locations: {len(f2):,} features")
            except Exception as exc:
                print(f"  [WARN] USGS OGC exact-bbox locations: {exc}")

    return saved


def fetch_wapor_konya_catalog(client: httpx.Client) -> dict[str, Any] | None:
    url = "https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3/mapsets/L1-AETI-M/rasters"
    try:
        resp = client.get(url, timeout=45.0)
        if resp.status_code == 200:
            info = write_raw(KONYA_RAW, "et/wapor3_L1_AETI_M_catalog.json", resp.content, url)
            items = resp.json().get("response", {}).get("items", [])
            info["raster_count"] = len(items)
            print(f"  [OK] FAO WaPOR v3 L1-AETI-M catalog (Konya/Global): {len(items):,} monthly rasters ({len(resp.content):,} bytes)")
            return info
        print(f"  [WARN] FAO WaPOR v3 HTTP {resp.status_code}")
    except Exception as exc:
        print(f"  [WARN] FAO WaPOR v3: {exc}")
    return None


def main() -> int:
    TULE_RAW.mkdir(parents=True, exist_ok=True)
    KONYA_RAW.mkdir(parents=True, exist_ok=True)
    print("=== Fueling Path Beta Raw Datasets (Tule 5-022.13 + Konya KCB) ===")

    with httpx.Client(headers=HEADERS, follow_redirects=True) as client:
        tule_gnss = fetch_unr_gnss(client, TULE_GNSS, "NA", TULE_RAW)
        tr_gnss = fetch_unr_gnss(client, TR_GNSS, "EU", KONYA_RAW)
        usgs_gw = fetch_usgs_ogc_field_measurements(client)
        wapor_cat = fetch_wapor_konya_catalog(client)

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "tule_5_022_13": {
            "gnss": tule_gnss,
            "usgs_field_gw": usgs_gw,
            "usgs_daily_streamgages": "data/raw/tule_5_022_13/usgs/tule_streamgages_dv.json",
            "usgs_daily_pixley_gw": "data/raw/tule_5_022_13/usgs/tule_gw_extensometer_dv.json",
            "opera_disp_s1_catalog": "data/raw/tule_5_022_13/insar/opera_disp_s1_cmr_granules.json",
        },
        "konya_kcb": {
            "gnss": tr_gnss,
            "wapor_l1_aeti_m_catalog": wapor_cat,
        },
    }
    manifest_path = TULE_RAW / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== Manifest written: {manifest_path} ===")

    ok = len(tule_gnss) >= 3 and len(usgs_gw) >= 1 and len(tr_gnss) >= 1
    if not ok:
        print("FUEL_INCOMPLETE: Check missing feeds above.", file=sys.stderr)
        return 1
    print("FUEL_OK: Real Tule + Konya datasets cached with SHA-256 sidecars.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
