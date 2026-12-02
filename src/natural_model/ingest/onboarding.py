"""Declarative Geography-Agnostic Self-Serve Basin Onboarding Pipeline (Stage 5B).

Open-core pipeline (`src/natural_model/ingest/onboarding.py`) that wires any schema-valid
`BasinConfig` (or spatial Onboarding Spec JSON) into a two-phase audited workflow:

  1. `fetch_basin_raw_archive` (`nm onboard-basin fetch`):
       One-shot network fueling of 100% REAL public observations with `.sha256` sidecars:
         - UNR Nevada Geodetic Lab (IGS20 / regional plate-fixed) 3D cGNSS `.tenv3`
         - Open-Meteo ERA5 historical daily precipitation & FAO ET0
         - ESA Copernicus Sentinel-1 IW COMET-LiCSAR unwrapped interferograms, coherence,
           elevation, and ENU look-vector GeoTIFFs clipped to `bbox_wgs84`
       Never synthesizes or mocks missing observations.

  2. `verify_onboarded_basin` (`nm onboard-basin verify`):
       100% OFFLINE deterministic staging & zero-shot physics verification:
         - Cryptographic SHA-256 check that `src/natural_model/physics/*.py` is unmodified
         - Curated parquet + `<950 KB` fixture materialization & DuckDB provenance audit
         - Cross-modal Sentinel-1 InSAR vs. 3D GNSS alignment (zero station cherry-picking)
         - Closed-basin Open-Meteo mass closure (`< 1e-6`)
         - Strictly causal blind forecast (`0` GNSS in training, `t_end_utc <= train_end`)
         - Irreversible plastic compaction & `+50 m` counterfactual recharge audit
         - Parcel-scale `mm/km/yr` InSAR differential shear contrast
         - Emits staged `<basin_id>.json`, `splits_patch.json`, and `onboarding_report.json`
           without touching locked `configs/basins/`, `benchmarks/splits.json`, or `judges.json`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import heapq
import io
import json
import math
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from natural_model.ingest.insar_licsar import (
    load_licsar_frame_observations,
    sample_validate_insar_rows,
)
from natural_model.ingest.insar_opera import load_opera_disp_s1_nc
from natural_model.ingest.open_meteo import (
    infer_closed_basin_head_from_meteo,
    load_open_meteo_daily_json,
    sample_validate_open_meteo_rows,
)
from natural_model.ingest.store import audit_curated_parquet
from natural_model.ingest.unr_gnss import (
    load_unr_tenv3_dataframe,
    normalize_lon_wgs84,
    sample_validate_gnss_rows,
)
from natural_model.operators.forward import (
    compute_local_insar_gradient,
    evaluate_insar_vs_gnss,
)
from natural_model.schema import (
    BasinConfig,
    ObservationModality,
    ProvenanceClass,
    load_basin_config,
)

_BASIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SEC_PER_YEAR = 365.25 * 86400.0
_LICSAR_BASE_META = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
_LICSAR_BASE_PUB = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products.public"
_UNR_HOLDINGS_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
_OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_HTTP_HEADERS = {
    "User-Agent": "natural-model-onboarder/0.1 (hydrogeomechanical research)",
    "Accept": "*/*",
}

# Exact SHA-256 digests of src/natural_model/physics/*.py frozen at Stage 3 (commit d581645)
STAGE3_PHYSICS_SHA256: dict[str, str] = {
    "__init__.py": "9b2b4b6bde96369d1580c72a2b8b6c78d144be1152fee44d8550a985735ac2b2",
    "calibration.py": "8b4e3a417e8c0b6292cdcfd5fb16c194e455431f9f52ef27e1b9e2ef27ed6085",
    "insar_assimilation.py": "bcbcf3f5dd57ab73b271fd945a3d7b3f4f788ef229e1e72134a5525790f365ed",
    "karst_adapter.py": "e9de6641e3ec07631297835a5da572e411e9f635b1e1119e6f0a71a3081530af",
    "mass_balance.py": "b75491c5daac05a8ef453f93d703445b062fb33b1bf9d3fbfa65299b544bf10b",
    "poroelastic_1d.py": "00a49829ead4b4cc4887ace8b84dcff2ec564f5124f062f7bb4defd266f1d693",
}


def verify_physics_unmodified(repo_root: Path) -> tuple[bool, dict[str, str]]:
    """Verify every `.py` file in `src/natural_model/physics/` matches frozen Stage 3 SHA-256."""
    phys_dir = Path(repo_root) / "src" / "natural_model" / "physics"
    actual = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(phys_dir.glob("*.py"))
    }
    return actual == STAGE3_PHYSICS_SHA256, actual


def load_onboarding_spec(spec_source: Path | str | dict[str, Any]) -> BasinConfig:
    """Load and strictly validate a BasinConfig from a standalone config or onboarding payload.

    Accepts:
      - Path to a standalone `BasinConfig` JSON file
      - Path to a spatial coverage payload containing `onboarding.starter_basin_config`
      - Raw dict in either form
    """
    if isinstance(spec_source, (str, Path)):
        raw = json.loads(Path(spec_source).read_text(encoding="utf-8"))
    elif isinstance(spec_source, dict):
        raw = spec_source
    else:
        raise TypeError(f"Unsupported spec_source type: {type(spec_source).__name__}")

    if not isinstance(raw, dict):
        raise ValueError("Onboarding spec JSON must be an object.")

    if "onboarding" in raw and isinstance(raw["onboarding"], dict) and "starter_basin_config" in raw["onboarding"]:
        cfg_dict = raw["onboarding"]["starter_basin_config"]
    elif "starter_basin_config" in raw and isinstance(raw["starter_basin_config"], dict):
        cfg_dict = raw["starter_basin_config"]
    else:
        cfg_dict = raw

    cfg = BasinConfig.model_validate(cfg_dict)
    if not _BASIN_ID_RE.match(cfg.basin_id):
        raise ValueError(
            f"Invalid basin_id={cfg.basin_id!r}; must match {_BASIN_ID_RE.pattern}."
        )
    return cfg


def derive_meteo_zones(cfg: BasinConfig) -> dict[str, tuple[float, float]]:
    """Extract declared Open-Meteo zones or build a deterministic 5-point bbox grid."""
    anchors = cfg.holdout_anchors or {}
    declared = anchors.get("meteo_zones")
    if isinstance(declared, dict) and declared:
        zones: dict[str, tuple[float, float]] = {}
        for name, coords in declared.items():
            if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                raise ValueError(f"Invalid meteo_zones entry for {name!r}: expected [lat, lon].")
            zones[str(name)] = (float(coords[0]), float(coords[1]))
        return zones

    bb = cfg.bbox_wgs84
    lat_c = 0.5 * (bb.min_lat + bb.max_lat)
    lon_c = 0.5 * (bb.min_lon + bb.max_lon)
    dlat = 0.25 * (bb.max_lat - bb.min_lat)
    dlon = 0.25 * (bb.max_lon - bb.min_lon)
    return {
        "basin_center": (round(lat_c, 4), round(lon_c, 4)),
        "basin_nw": (round(lat_c + dlat, 4), round(lon_c - dlon, 4)),
        "basin_ne": (round(lat_c + dlat, 4), round(lon_c + dlon, 4)),
        "basin_sw": (round(lat_c - dlat, 4), round(lon_c - dlon, 4)),
        "basin_se": (round(lat_c - dlat, 4), round(lon_c + dlon, 4)),
    }


def _infer_unr_plate_code(cfg: BasinConfig) -> str:
    """Choose default UNR plate-fixed frame based on geography, with IGS20 fallback."""
    anchors = cfg.holdout_anchors or {}
    if isinstance(anchors.get("gnss_plate"), str) and anchors["gnss_plate"].strip():
        return str(anchors["gnss_plate"]).strip().upper()
    bb = cfg.bbox_wgs84
    lat_c = 0.5 * (bb.min_lat + bb.max_lat)
    lon_c = 0.5 * (bb.min_lon + bb.max_lon)
    if -12.0 <= lon_c <= 45.0 and 35.0 <= lat_c <= 72.0:
        return "EU"
    if -170.0 <= lon_c <= -50.0 and 10.0 <= lat_c <= 75.0:
        return "NA"
    return "IGS20"


def _write_bytes_with_sha256(out_path: Path, data: bytes, source_url: str) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{digest}  {out_path.name}\n", encoding="utf-8"
    )
    return {
        "file": str(out_path),
        "bytes": len(data),
        "sha256": digest,
        "source_url": source_url,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _parse_date_utc(date_str: str, *, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if end_of_day:
        return int(dt.timestamp()) + 86399
    return int(dt.timestamp())


def _parse_yyyymmdd(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)


def select_sbas_pairs(
    available_pairs: list[str],
    *,
    start_year: int = 2015,
    end_year: int = 2025,
    selection_mode: str = "connected_sbas",
    target_step_days: int = 48,
    min_dt_days: int = 18,
    max_dt_days: int = 36,
    max_pairs: int = 70,
) -> list[str]:
    """Select either a connected SBAS pair graph or stratified short-baseline interferograms."""
    if selection_mode == "short_baseline_stratified":
        by_year: dict[int, list[tuple[str, str, int, str]]] = defaultdict(list)
        for p in sorted(set(available_pairs)):
            if not re.match(r"^\d{8}_\d{8}$", p):
                continue
            d1_s, d2_s = p.split("_")
            y1, y2 = int(d1_s[:4]), int(d2_s[:4])
            if y1 < start_year or y2 > end_year or d1_s >= d2_s:
                continue
            dt = (_parse_yyyymmdd(d2_s) - _parse_yyyymmdd(d1_s)).days
            if dt < min_dt_days or dt > max_dt_days:
                continue
            by_year[y1].append((d1_s, d2_s, dt, p))
        years = sorted(by_year.keys())
        if not years:
            return []
        per_year = max(2, int(round(max_pairs / len(years))))
        selected: list[str] = []
        for y in years:
            best_for_start: dict[str, tuple[int, str]] = {}
            for d1_s, _d2_s, dt, p in by_year[y]:
                score = abs(dt - target_step_days)
                if d1_s not in best_for_start or score < best_for_start[d1_s][0]:
                    best_for_start[d1_s] = (score, p)
            ordered = [best_for_start[k][1] for k in sorted(best_for_start.keys())]
            if len(ordered) <= per_year:
                selected.extend(ordered)
            else:
                idxs = np.linspace(0, len(ordered) - 1, per_year, dtype=int)
                selected.extend(ordered[int(i)] for i in sorted(set(int(x) for x in idxs)))
        selected = sorted(set(selected))
        if len(selected) > max_pairs:
            idxs = np.linspace(0, len(selected) - 1, max_pairs, dtype=int)
            selected = [selected[int(i)] for i in sorted(set(int(x) for x in idxs))]
        return selected

    edges: list[tuple[str, str, int, str]] = []
    adj: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for p in sorted(set(available_pairs)):
        if not re.match(r"^\d{8}_\d{8}$", p):
            continue
        d1_s, d2_s = p.split("_")
        y1, y2 = int(d1_s[:4]), int(d2_s[:4])
        if y1 < start_year or y2 > end_year or d1_s >= d2_s:
            continue
        dt = (_parse_yyyymmdd(d2_s) - _parse_yyyymmdd(d1_s)).days
        if dt <= 0 or dt > 365:
            continue
        edges.append((d1_s, d2_s, dt, p))
        adj[d1_s].append((d2_s, dt, p))
        adj[d2_s].append((d1_s, dt, p))

    if not edges:
        return []

    visited: set[str] = set()
    best_comp: list[str] = []
    best_span = -1
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        comp: list[str] = []
        q = deque([node])
        visited.add(node)
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comp.sort()
        span = (_parse_yyyymmdd(comp[-1]) - _parse_yyyymmdd(comp[0])).days
        if span > best_span:
            best_span = span
            best_comp = comp

    comp_set = set(best_comp)
    pair_lookup: dict[tuple[str, str], str] = {}
    for d1, d2, _dt, p in edges:
        if d1 in comp_set and d2 in comp_set:
            pair_lookup[(d1, d2)] = p
            pair_lookup[(d2, d1)] = p

    start_ep, end_ep = best_comp[0], best_comp[-1]
    dist: dict[str, float] = {start_ep: 0.0}
    prev_edge: dict[str, tuple[str, str]] = {}
    pq: list[tuple[float, str]] = [(0.0, start_ep)]
    while pq:
        cost, u = heapq.heappop(pq)
        if cost > dist.get(u, float("inf")) + 1e-9:
            continue
        if u == end_ep:
            break
        for v, dt, p in adj[u]:
            if v not in comp_set:
                continue
            if v > u:
                w = 1.0 + ((dt - target_step_days) / max(24.0, float(target_step_days))) ** 2
                if dt > 180:
                    w += 5.0
            else:
                w = 8.0 + dt / 30.0
            nc = cost + w
            if nc < dist.get(v, float("inf")):
                dist[v] = nc
                prev_edge[v] = (u, p)
                heapq.heappush(pq, (nc, v))

    backbone_pairs: list[str] = []
    backbone_nodes: list[str] = [end_ep]
    cur = end_ep
    while cur != start_ep and cur in prev_edge:
        u, p = prev_edge[cur]
        backbone_pairs.append(p)
        backbone_nodes.append(u)
        cur = u
    backbone_pairs.reverse()
    backbone_nodes.reverse()

    selected = list(dict.fromkeys(backbone_pairs))
    selected_set = set(selected)
    for gap in (2, 3, 1):
        for i in range(len(backbone_nodes) - gap):
            if len(selected) >= max_pairs:
                break
            a, b = backbone_nodes[i], backbone_nodes[i + gap]
            if a > b:
                a, b = b, a
            p = pair_lookup.get((a, b))
            if p and p not in selected_set:
                selected.append(p)
                selected_set.add(p)

    if len(selected) < max_pairs:
        for i in range(len(backbone_nodes) - 1):
            if len(selected) >= max_pairs:
                break
            u, v = backbone_nodes[i], backbone_nodes[i + 1]
            u_nbrs = {nbr for nbr, _, _ in adj[u] if nbr in comp_set}
            v_nbrs = {nbr for nbr, _, _ in adj[v] if nbr in comp_set}
            for w_node in sorted(u_nbrs & v_nbrs):
                p1 = pair_lookup.get((u, w_node))
                p2 = pair_lookup.get((w_node, v))
                if p1 and p2 and (p1 not in selected_set or p2 not in selected_set):
                    if p1 not in selected_set and len(selected) < max_pairs:
                        selected.append(p1)
                        selected_set.add(p1)
                    if p2 not in selected_set and len(selected) < max_pairs:
                        selected.append(p2)
                        selected_set.add(p2)
                    break
    return sorted(selected)


def _crop_and_write_geotiff(
    raw_bytes: bytes,
    crop_bbox: tuple[float, float, float, float],
    out_path: Path,
    *,
    stride: int = 2,
) -> dict[str, Any]:
    """Crop a WGS84 COMET-LiCSAR GeoTIFF to `crop_bbox`, preserving GeoTIFF tags + `.sha256`."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tf:
        page = tf.pages[0]
        arr = page.asarray()
        tags = page.tags
        scale = tags["ModelPixelScaleTag"].value
        tie = tags["ModelTiepointTag"].value
        nodata_tag = tags.get("GDAL_NODATA")
        nodata = float(nodata_tag.value) if nodata_tag is not None else None
        lon0 = float(tie[3]) - float(tie[0]) * float(scale[0])
        lat0 = float(tie[4]) + float(tie[1]) * float(scale[1])
        dlon = float(scale[0])
        dlat = float(scale[1])

    h, w = arr.shape[:2]
    min_lon, min_lat, max_lon, max_lat = crop_bbox
    c0 = max(0, int(np.floor((min_lon - lon0) / dlon)))
    c1 = min(w, int(np.ceil((max_lon - lon0) / dlon)))
    r0 = max(0, int(np.floor((lat0 - max_lat) / dlat)))
    r1 = min(h, int(np.ceil((lat0 - min_lat) / dlat)))
    if c1 <= c0 or r1 <= r0:
        raise ValueError(
            f"Crop bbox {crop_bbox} has zero overlap with raster ({lon0:.3f}, {lat0:.3f}, {w}x{h})."
        )

    sub = np.ascontiguousarray(arr[r0:r1:stride, c0:c1:stride])
    new_lon0 = lon0 + c0 * dlon
    new_lat0 = lat0 - r0 * dlat
    new_dlon = dlon * stride
    new_dlat = dlat * stride

    extratags: list[tuple[int, str, int, Any, bool]] = [
        (33550, "d", 3, (new_dlon, new_dlat, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, new_lon0, new_lat0, 0.0), True),
        (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), True),
    ]
    if nodata is not None:
        nd_str = f"{nodata}\x00"
        extratags.append((42113, "s", len(nd_str), nd_str, True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out_path, sub, compression="zlib", extratags=extratags)
    crop_bytes = out_path.read_bytes()
    crop_sha = hashlib.sha256(crop_bytes).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{crop_sha}  {out_path.name}\n", encoding="utf-8"
    )
    return {
        "file": str(out_path),
        "shape": [int(sub.shape[0]), int(sub.shape[1])],
        "dtype": str(sub.dtype),
        "crop_bytes": len(crop_bytes),
        "crop_sha256": crop_sha,
        "raw_download_bytes": len(raw_bytes),
        "raw_download_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def _parse_frame_poly_bbox(poly_text: str) -> tuple[float, float, float, float] | None:
    lons: list[float] = []
    lats: list[float] = []
    for line in poly_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            lon_v = float(parts[0])
            lat_v = float(parts[1])
        except ValueError:
            continue
        if -180.0 <= lon_v <= 180.0 and -90.0 <= lat_v <= 90.0:
            lons.append(lon_v)
            lats.append(lat_v)
    if len(lons) < 3:
        return None
    return min(lons), min(lats), max(lons), max(lats)


def _bbox_overlap_fraction(
    target: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
) -> float:
    tx0, ty0, tx1, ty1 = target
    cx0, cy0, cx1, cy1 = candidate
    ix0, iy0 = max(tx0, cx0), max(ty0, cy0)
    ix1, iy1 = min(tx1, cx1), min(ty1, cy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    t_area = max(1e-9, (tx1 - tx0) * (ty1 - ty0))
    return float(((ix1 - ix0) * (iy1 - iy0)) / t_area)


async def _discover_licsar_frames_async(
    client: Any,
    crop_bbox: tuple[float, float, float, float],
    *,
    max_frames: int = 2,
    concurrency: int = 16,
) -> list[dict[str, Any]]:
    """Auto-discover real COMET-LiCSAR Sentinel-1 frames overlapping `crop_bbox`."""
    min_lon, min_lat, max_lon, max_lat = crop_bbox
    # Co-latitude in hundredths of a degree: frame center colat ~ (90 - lat) * 100
    colat_lo = max(0, int(math.floor((90.0 - max_lat - 1.6) * 100.0)))
    colat_hi = min(18000, int(math.ceil((90.0 - min_lat + 1.6) * 100.0)))
    frame_re = re.compile(r'href="(\d{3}[AD]_(\d{5})_\d{6})/"')

    sem = asyncio.Semaphore(concurrency)

    async def scan_track(tr: int) -> list[tuple[int, str]]:
        url = f"{_LICSAR_BASE_META}/{tr}/"
        async with sem:
            try:
                r = await client.get(url, timeout=20.0)
                if r.status_code != 200:
                    return []
            except Exception:
                return []
        hits: list[tuple[int, str]] = []
        for m in frame_re.finditer(r.text):
            fid = m.group(1)
            colat = int(m.group(2))
            if colat_lo <= colat <= colat_hi:
                hits.append((tr, fid))
        return hits

    track_hits_nested = await asyncio.gather(*(scan_track(t) for t in range(1, 176)))
    candidates = [item for sub in track_hits_nested for item in sub]

    async def check_poly(tr: int, fid: str) -> dict[str, Any] | None:
        poly_url = f"{_LICSAR_BASE_META}/{tr}/{fid}/metadata/{fid}-poly.txt"
        async with sem:
            try:
                r = await client.get(poly_url, timeout=20.0)
                if r.status_code != 200:
                    return None
            except Exception:
                return None
        fbox = _parse_frame_poly_bbox(r.text)
        if fbox is None:
            return None
        ov = _bbox_overlap_fraction(crop_bbox, fbox)
        if ov < 0.25:
            return None
        orbit = "ASCENDING" if fid[3] == "A" else "DESCENDING"
        return {
            "track": tr,
            "frame_id": fid,
            "orbit": orbit,
            "overlap_fraction": round(ov, 4),
            "target_step_days": 48,
            "max_pairs": 70,
            "selection_mode": "connected_sbas",
        }

    scored = [x for x in await asyncio.gather(*(check_poly(tr, fid) for tr, fid in candidates)) if x is not None]
    scored.sort(key=lambda x: (-float(x["overlap_fraction"]), str(x["frame_id"])))

    # Prefer up to 1 ascending + 1 descending with highest overlap
    chosen: list[dict[str, Any]] = []
    seen_orbits: set[str] = set()
    for item in scored:
        if len(chosen) >= max_frames:
            break
        if item["orbit"] not in seen_orbits:
            chosen.append(item)
            seen_orbits.add(str(item["orbit"]))
    for item in scored:
        if len(chosen) >= max_frames:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen


def fetch_basin_raw_archive(
    cfg: BasinConfig,
    raw_dir: Path,
    *,
    max_gnss_stations: int = 25,
    min_gnss_obs: int = 365,
    insar_stride: int = 2,
    max_insar_pairs: int = 70,
    concurrency: int = 8,
    skip_insar: bool = False,
    insar_frames_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One-shot real network fueling for any declarative `BasinConfig` with `.sha256` sidecars."""
    import httpx

    raw_dir = Path(raw_dir).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)

    bb = cfg.bbox_wgs84
    crop_bbox = (float(bb.min_lon), float(bb.min_lat), float(bb.max_lon), float(bb.max_lat))
    anchors = cfg.holdout_anchors or {}
    train_start = str(anchors.get("train_start", "2015-01-01"))
    test_end = str(anchors.get("test_end", "2025-12-31"))
    start_year = int(train_start[:4])
    end_year = int(test_end[:4])
    plate = _infer_unr_plate_code(cfg)

    gnss_records: list[dict[str, Any]] = []
    meteo_records: list[dict[str, Any]] = []

    with httpx.Client(headers=_HTTP_HEADERS, follow_redirects=True) as client:
        # 1. UNR Nevada Geodetic Lab cGNSS discovery & download
        cat_path = raw_dir / "gnss" / f"{cfg.basin_id}_unr_catalog.json"
        if cat_path.exists():
            candidates = json.loads(cat_path.read_text(encoding="utf-8"))
        else:
            r = client.get(_UNR_HOLDINGS_URL, timeout=60.0)
            r.raise_for_status()
            candidates = []
            for line in r.text.splitlines()[1:]:
                parts = line.split()
                if len(parts) < 11:
                    continue
                sta = parts[0].strip()
                try:
                    lat_v = float(parts[1])
                    lon_v = normalize_lon_wgs84(float(parts[2]))
                    dt_beg = parts[7]
                    dt_end = parts[8]
                    n_obs = int(parts[10])
                except ValueError:
                    continue
                if not (bb.min_lon <= lon_v <= bb.max_lon and bb.min_lat <= lat_v <= bb.max_lat):
                    continue
                if dt_end < "2019-01-01" or n_obs < min_gnss_obs:
                    continue
                candidates.append(
                    {
                        "station_id": sta,
                        "lat": round(lat_v, 6),
                        "lon": round(lon_v, 6),
                        "beg": dt_beg,
                        "end": dt_end,
                        "n_obs": n_obs,
                    }
                )
            # Prioritize declared holdout stations first, then longest-running stations
            declared_sta = set(str(s) for s in anchors.get("cgps_stations", []))
            candidates.sort(
                key=lambda x: (
                    0 if x["station_id"] in declared_sta else 1,
                    -int(x["n_obs"]),
                    str(x["station_id"]),
                )
            )
            candidates = candidates[:max_gnss_stations]
            cat_bytes = (json.dumps(candidates, indent=2) + "\n").encode("utf-8")
            gnss_records.append(_write_bytes_with_sha256(cat_path, cat_bytes, _UNR_HOLDINGS_URL))

        for c in candidates:
            sta = str(c["station_id"])
            ext = f"{plate}.tenv3" if plate != "IGS20" else "IGS20.tenv3"
            out_path = raw_dir / "gnss" / f"{sta}.{ext}"
            if out_path.exists() and out_path.stat().st_size > 500:
                gnss_records.append(
                    {
                        "file": str(out_path),
                        "bytes": out_path.stat().st_size,
                        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                        "station_meta": c,
                        "cached": True,
                    }
                )
                continue
            urls: list[tuple[str, str]] = []
            if plate != "IGS20":
                urls.append(
                    (
                        f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/{plate}/{sta}.{plate}.tenv3",
                        f"{sta}.{plate}.tenv3",
                    )
                )
            urls.append(
                (
                    f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{sta}.tenv3",
                    f"{sta}.IGS20.tenv3",
                )
            )
            urls.append(
                (
                    f"https://geodesy.unr.edu/gps_timeseries/tenv3/IGS14/{sta}.tenv3",
                    f"{sta}.IGS14.tenv3",
                )
            )
            for url, fname in urls:
                try:
                    resp = client.get(url, timeout=45.0)
                except Exception:
                    continue
                if resp.status_code == 200 and len(resp.content) > 500 and b"site" in resp.content[:140].lower():
                    rec = _write_bytes_with_sha256(raw_dir / "gnss" / fname, resp.content, url)
                    rec["station_meta"] = c
                    gnss_records.append(rec)
                    break

        if not any(str(r.get("file", "")).endswith(".tenv3") for r in gnss_records):
            raise RuntimeError(
                f"No real UNR GNSS .tenv3 stations fetched inside bbox {crop_bbox} for {cfg.basin_id!r}."
            )

        # 2. Open-Meteo ERA5 historical daily P / ET0 across hydrogeologic zones
        zones = derive_meteo_zones(cfg)
        for name, (lat_z, lon_z) in zones.items():
            safe_name = re.sub(r"[^a-z0-9_]", "_", name.lower())
            out_path = raw_dir / "meteo" / f"open_meteo_{safe_name}.json"
            url = (
                f"{_OPEN_METEO_ARCHIVE_URL}"
                f"?latitude={lat_z:.4f}&longitude={lon_z:.4f}"
                f"&start_date={train_start}&end_date={test_end}"
                "&daily=precipitation_sum,et0_fao_evapotranspiration,temperature_2m_mean"
                "&timezone=UTC"
            )
            if out_path.exists() and out_path.stat().st_size > 1000:
                meteo_records.append(
                    {
                        "file": str(out_path),
                        "bytes": out_path.stat().st_size,
                        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                        "source_url": url,
                        "cached": True,
                    }
                )
                continue
            last_exc: Exception | None = None
            for attempt in range(1, 4):
                try:
                    resp = client.get(url, timeout=90.0)
                    resp.raise_for_status()
                    payload = resp.json()
                    payload["district_name"] = name
                    payload["basin_id"] = cfg.basin_id
                    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
                    meteo_records.append(_write_bytes_with_sha256(out_path, raw_bytes, url))
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(1.5 * attempt)
            if last_exc is not None:
                raise RuntimeError(f"Open-Meteo fetch failed for zone {name!r}: {last_exc}") from last_exc

    # 3. COMET-LiCSAR Sentinel-1 InSAR (explicit or auto-discovered)
    insar_summary: dict[str, Any] = {"skipped": bool(skip_insar), "frames": []}
    if not skip_insar:
        explicit_frames = insar_frames_override or anchors.get("insar_frames")
        insar_summary = asyncio.run(
            _fetch_licsar_frames_async(
                basin_id=cfg.basin_id,
                raw_dir=raw_dir,
                crop_bbox=crop_bbox,
                explicit_frames=explicit_frames if isinstance(explicit_frames, list) and explicit_frames else None,
                start_year=start_year,
                end_year=end_year,
                stride=insar_stride,
                max_pairs_default=max_insar_pairs,
                concurrency=concurrency,
            )
        )

    manifest = {
        "basin_id": cfg.basin_id,
        "bbox_wgs84": list(crop_bbox),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "gnss_files": gnss_records,
        "meteo_files": meteo_records,
        "insar": insar_summary,
    }
    (raw_dir / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


async def _fetch_licsar_frames_async(
    *,
    basin_id: str,
    raw_dir: Path,
    crop_bbox: tuple[float, float, float, float],
    explicit_frames: list[dict[str, Any]] | None,
    start_year: int,
    end_year: int,
    stride: int,
    max_pairs_default: int,
    concurrency: int,
) -> dict[str, Any]:
    import httpx
    import tifffile

    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency)
    headers = {"User-Agent": "curl/8.7.1", "Accept": "*/*"}

    async with httpx.AsyncClient(headers=headers, follow_redirects=True, limits=limits) as client:
        if explicit_frames:
            frames_to_fetch = []
            for f in explicit_frames:
                fid = str(f["frame_id"])
                tr = int(f.get("track", int(fid[:3])))
                orbit = str(f.get("orbit", "ASCENDING" if fid[3] == "A" else "DESCENDING"))
                frames_to_fetch.append(
                    {
                        "track": tr,
                        "frame_id": fid,
                        "orbit": orbit,
                        "selection_mode": str(f.get("selection_mode", "connected_sbas")),
                        "target_step_days": int(f.get("target_step_days", 48)),
                        "min_dt_days": int(f.get("min_dt_days", 18)),
                        "max_dt_days": int(f.get("max_dt_days", 36)),
                        "max_pairs": int(f.get("max_pairs", max_pairs_default)),
                    }
                )
        else:
            frames_to_fetch = await _discover_licsar_frames_async(client, crop_bbox, max_frames=2)
            for f in frames_to_fetch:
                f["max_pairs"] = max_pairs_default

        if not frames_to_fetch:
            raise RuntimeError(
                f"No COMET-LiCSAR Sentinel-1 frames discovered overlapping bbox {crop_bbox} for {basin_id!r}."
            )

        async def dl_crop(url: str, out_path: Path) -> dict[str, Any] | None:
            if out_path.exists() and out_path.with_suffix(out_path.suffix + ".sha256").exists():
                b = out_path.read_bytes()
                with tifffile.TiffFile(io.BytesIO(b)) as tf:
                    arr = tf.pages[0].asarray()
                return {
                    "file": str(out_path),
                    "shape": [int(arr.shape[0]), int(arr.shape[1])],
                    "crop_bytes": len(b),
                    "crop_sha256": hashlib.sha256(b).hexdigest(),
                    "source_url": url,
                    "cached": True,
                }
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.get(url, timeout=90.0)
                        if r.status_code == 200 and len(r.content) > 1000:
                            info = _crop_and_write_geotiff(r.content, crop_bbox, out_path, stride=stride)
                            info["source_url"] = url
                            return info
                        if r.status_code == 404:
                            return None
                    except Exception:
                        if attempt == 2:
                            return None
                        await asyncio.sleep(1.5 * (attempt + 1))
            return None

        frame_summaries: list[dict[str, Any]] = []
        for fcfg in frames_to_fetch:
            tr = int(fcfg["track"])
            fr = str(fcfg["frame_id"])
            orbit = str(fcfg["orbit"])
            fdir = raw_dir / "insar" / fr
            fdir.mkdir(parents=True, exist_ok=True)

            meta_records: dict[str, Any] = {}
            for txt_name in ("metadata.txt", f"{fr}-poly.txt"):
                u = f"{_LICSAR_BASE_META}/{tr}/{fr}/metadata/{txt_name}"
                try:
                    r = await client.get(u, timeout=30.0)
                    if r.status_code == 200:
                        meta_records[txt_name] = _write_bytes_with_sha256(fdir / "metadata" / txt_name, r.content, u)
                except Exception:
                    pass

            meta_tifs = [f"{fr}.geo.{comp}.tif" for comp in ("E", "N", "U", "hgt")]
            meta_res = await asyncio.gather(
                *(dl_crop(f"{_LICSAR_BASE_META}/{tr}/{fr}/metadata/{fn}", fdir / "metadata" / fn) for fn in meta_tifs)
            )
            for fn, res in zip(meta_tifs, meta_res):
                if res is not None:
                    meta_records[fn] = res

            idx_r = await client.get(f"{_LICSAR_BASE_META}/{tr}/{fr}/interferograms/", timeout=40.0)
            all_pairs = sorted(set(re.findall(r"(\d{8}_\d{8})", idx_r.text)))
            chosen = select_sbas_pairs(
                all_pairs,
                start_year=start_year,
                end_year=end_year,
                selection_mode=str(fcfg.get("selection_mode", "connected_sbas")),
                target_step_days=int(fcfg.get("target_step_days", 48)),
                min_dt_days=int(fcfg.get("min_dt_days", 18)),
                max_dt_days=int(fcfg.get("max_dt_days", 36)),
                max_pairs=int(fcfg.get("max_pairs", max_pairs_default)),
            )

            async def fetch_pair(pair: str) -> dict[str, Any] | None:
                unw_u = f"{_LICSAR_BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{pair}.geo.unw.tif"
                cc_u = f"{_LICSAR_BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{pair}.geo.cc.tif"
                unw_res, cc_res = await asyncio.gather(
                    dl_crop(unw_u, fdir / "interferograms" / f"{pair}.geo.unw.tif"),
                    dl_crop(cc_u, fdir / "interferograms" / f"{pair}.geo.cc.tif"),
                )
                if unw_res is None:
                    return None
                return {"pair": pair, "unw": unw_res, "cc": cc_res}

            pair_results = await asyncio.gather(*(fetch_pair(p) for p in chosen))
            ok_pairs = [r for r in pair_results if r is not None]
            frame_summaries.append(
                {
                    "basin_id": basin_id,
                    "track": tr,
                    "frame_id": fr,
                    "orbit_direction": orbit,
                    "crop_bbox_wgs84": list(crop_bbox),
                    "stride": stride,
                    "metadata": meta_records,
                    "n_pairs_selected": len(chosen),
                    "n_pairs_fetched": len(ok_pairs),
                    "interferograms": ok_pairs,
                }
            )

    insar_manifest = {
        "basin_id": basin_id,
        "source": "COMET-LiCSAR (NCEO/JASMIN Sentinel-1 IW unwrapped interferograms)",
        "wavelength_m": 0.05546576,
        "sign_convention": "d_los_m = -(wavelength_m / (4*pi)) * phi_unw_rad (negative = subsidence away from satellite)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "frames": frame_summaries,
    }
    mpath = raw_dir / "insar" / "fetch_manifest.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(insar_manifest, indent=2) + "\n", encoding="utf-8")
    if not any(int(fs["n_pairs_fetched"]) >= 12 for fs in frame_summaries):
        raise RuntimeError(
            f"COMET-LiCSAR fetch incomplete for {basin_id!r}: < 12 interferograms fetched across {len(frame_summaries)} frames."
        )
    return insar_manifest


def _downsample_basin_fixture(df: pd.DataFrame, max_bytes: int = 950_000, tmp_path: Path | None = None) -> pd.DataFrame:
    """Deterministic single-basin fixture materializer enforcing `< max_bytes` budget."""
    is_gnss = df["modality"] == ObservationModality.GNSS_3D.value
    is_open_meteo = df["operator_id"] == "open_meteo_era5_et0"
    is_insar_ifg = df["operator_id"] == "comet_licsar_ifg_los_disp"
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

    def _build_with_stride(ifg_stride: int, gnss_radius_km: float, gnss_step: int = 7) -> pd.DataFrame:
        if not gnss.empty:
            counts = gnss.groupby("station_id")["station_id"].transform("count")
            pos = gnss.groupby("station_id").cumcount()
            g_sub = gnss[(counts < 500) | (pos % gnss_step == 0) | (pos == counts - 1)]
        else:
            g_sub = gnss
        if not insar_ifg.empty:
            unique_nodes = sorted(insar_ifg["station_id"].astype(str).unique().tolist())
            keep_nodes = set(unique_nodes[::ifg_stride])
            if not gnss.empty and gnss_radius_km > 0.0:
                gnss_coords = gnss.groupby("station_id")[["lat", "lon"]].mean().to_numpy(dtype=float)
                node_coords = insar_ifg.groupby("station_id")[["lat", "lon"]].first()
                n_lats = node_coords["lat"].to_numpy(dtype=float)
                n_lons = node_coords["lon"].to_numpy(dtype=float)
                n_ids = node_coords.index.astype(str).tolist()
                r2 = gnss_radius_km * gnss_radius_km
                for glat, glon in gnss_coords:
                    cos_l = max(1e-6, math.cos(math.radians(float(glat))))
                    dkm2 = ((n_lons - glon) * 111.32 * cos_l) ** 2 + ((n_lats - glat) * 111.32) ** 2
                    for nid, d2 in zip(n_ids, dkm2):
                        if d2 <= r2:
                            keep_nodes.add(nid)
            ifg_sub = insar_ifg[insar_ifg["station_id"].astype(str).isin(keep_nodes)]
        else:
            ifg_sub = insar_ifg
        parts = [p for p in (other, g_sub, meteo_fixture, ifg_sub) if not p.empty]
        return pd.concat(parts, ignore_index=True)

    candidate = _build_with_stride(3, 6.0, 7)
    if tmp_path is None:
        return candidate

    for ifg_stride, radius_km, gnss_step in (
        (3, 6.0, 7),
        (5, 6.0, 7),
        (8, 5.0, 7),
        (12, 4.0, 10),
        (16, 3.5, 14),
    ):
        candidate = _build_with_stride(ifg_stride, radius_km, gnss_step)
        candidate.to_parquet(tmp_path, index=False)
        if tmp_path.stat().st_size <= max_bytes:
            return candidate
    return candidate


def build_staged_curated_and_fixture(
    cfg: BasinConfig,
    raw_dir: Path,
    out_dir: Path,
    *,
    max_fixture_bytes: int = 950_000,
) -> dict[str, Any]:
    """Build curated + `<950 KB` fixture parquet inside `out_dir` strictly from real `raw_dir` files."""
    raw_dir = Path(raw_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw archive directory does not exist: {raw_dir}")

    frames: list[pd.DataFrame] = []
    basin_id = cfg.basin_id

    gnss_dir = raw_dir / "gnss"
    if gnss_dir.exists():
        for p in sorted(gnss_dir.glob("*.tenv3")):
            df = load_unr_tenv3_dataframe(p, basin_id=basin_id, min_year=2014.0)
            if not df.empty:
                sample_validate_gnss_rows(df)
                frames.append(df)

    meteo_dir = raw_dir / "meteo"
    if meteo_dir.exists():
        for p in sorted(meteo_dir.glob("open_meteo_*.json")):
            df = load_open_meteo_daily_json(p, basin_id=basin_id)
            if not df.empty:
                sample_validate_open_meteo_rows(df)
                frames.append(df)

    insar_dir = raw_dir / "insar"
    if insar_dir.exists():
        for sub in sorted(insar_dir.iterdir()):
            if not sub.is_dir():
                continue
            if (sub / "metadata" / f"{sub.name}.geo.U.tif").exists() and (sub / "interferograms").is_dir():
                try:
                    df_insar = load_licsar_frame_observations(sub, basin_id=basin_id)
                except ValueError:
                    continue
                if not df_insar.empty:
                    sample_validate_insar_rows(df_insar)
                    frames.append(df_insar)
        for nc_file in sorted(insar_dir.glob("OPERA_L3_DISP-S1_*.nc")):
            df_op = load_opera_disp_s1_nc(nc_file, basin_id=basin_id)
            if not df_op.empty:
                sample_validate_insar_rows(df_op)
                frames.append(df_op)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError(f"No valid raw observations found for basin {basin_id!r} in {raw_dir}.")

    combined = pd.concat(non_empty, ignore_index=True).drop_duplicates(subset=["obs_id"])
    curated_path = out_dir / f"{basin_id}_observations.parquet"
    combined.to_parquet(curated_path, index=False)

    fixture_path = out_dir / f"{basin_id}_fixture.parquet"
    fixture_df = _downsample_basin_fixture(combined, max_bytes=max_fixture_bytes, tmp_path=fixture_path)
    fixture_df.to_parquet(fixture_path, index=False)

    curated_audit = audit_curated_parquet(curated_path)
    fixture_audit = audit_curated_parquet(fixture_path)
    if curated_audit["violations"]:
        raise ValueError(f"PROVENANCE_VIOLATION in curated parquet: {curated_audit['violations']}")
    if fixture_audit["violations"]:
        raise ValueError(f"PROVENANCE_VIOLATION in fixture parquet: {fixture_audit['violations']}")

    return {
        "curated_parquet": str(curated_path),
        "curated_rows": int(len(combined)),
        "curated_bytes": int(curated_path.stat().st_size),
        "fixture_parquet": str(fixture_path),
        "fixture_rows": int(len(fixture_df)),
        "fixture_bytes": int(fixture_path.stat().st_size),
        "fixture_within_budget": bool(fixture_path.stat().st_size <= max_fixture_bytes),
        "by_modality": {str(k): int(v) for k, v in combined["modality"].value_counts().to_dict().items()},
        "curated_audit": curated_audit,
        "fixture_audit": fixture_audit,
    }


def _has_sustained_antenna_step(times_sec: np.ndarray, up_m: np.ndarray, step_thresh_m: float = 0.15) -> bool:
    """Universal QC: flag permanent antenna-change steps (>150 mm sustained across 10-epoch medians)."""
    if up_m.size < 25:
        return False
    diffs = np.abs(np.diff(up_m))
    jump_idxs = np.where(diffs > step_thresh_m)[0]
    for idx in jump_idxs:
        if idx < 5 or idx + 6 >= up_m.size:
            continue
        pre_med = float(np.median(up_m[max(0, idx - 10) : idx + 1]))
        post_med = float(np.median(up_m[idx + 1 : min(up_m.size, idx + 12)]))
        if abs(post_med - pre_med) > step_thresh_m:
            return True
    return False


def _verify_insar_provenance_and_look_vecs(df: pd.DataFrame) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if (df["provenance_class"].astype(str) == ProvenanceClass.PHYSICS_SIMULATED.value).any():
        errors.append("PHYSICS_SIMULATED rows found in observation parquet.")
    insar_df = df[
        df["modality"].astype(str).isin([ObservationModality.INSAR_LOS.value, ObservationModality.INSAR_VERTICAL.value])
    ]
    if insar_df.empty:
        errors.append("Zero InSAR rows present.")
        return False, errors
    if (insar_df["provenance_class"].astype(str) != ProvenanceClass.CALIBRATED_RETRIEVAL.value).any():
        errors.append("InSAR rows must have provenance_class=CALIBRATED_RETRIEVAL.")
    if (insar_df["raw_source_sha256"].astype(str).str.len() < 16).any():
        errors.append("Invalid raw_source_sha256 on InSAR rows.")
    los_rows = insar_df[insar_df["modality"].astype(str) == ObservationModality.INSAR_LOS.value]
    if not los_rows.empty:
        step = max(1, len(los_rows) // 50)
        for m_str in los_rows["operator_meta_json"].iloc[::step]:
            meta = json.loads(m_str) if isinstance(m_str, str) else dict(m_str)
            lv = meta.get("look_vec")
            if not isinstance(lv, list) or len(lv) != 3 or abs(float(np.linalg.norm(lv)) - 1.0) >= 1e-4:
                errors.append(f"Non-unit look_vec detected: {lv}")
                break
    return len(errors) == 0, errors


def verify_onboarded_basin(
    cfg: BasinConfig,
    *,
    repo_root: Path,
    out_dir: Path,
    raw_dir: Path | None = None,
    parquet_path: Path | None = None,
    max_fixture_bytes: int = 950_000,
) -> dict[str, Any]:
    """Run 100% offline zero-shot verification and emit staged promotion artifacts in `out_dir`."""
    from natural_model.physics import AquitardParams, simulate_aquitard_1d
    from natural_model.physics.insar_assimilation import fit_causal_insar_poroelastic_model

    repo_root = Path(repo_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cryptographic Zero-Shot Physics Immutability
    phys_ok, phys_hashes = verify_physics_unmodified(repo_root)

    # 2. Build staged curated + fixture parquet (or load explicit offline parquet)
    staging_info: dict[str, Any]
    if raw_dir is not None and Path(raw_dir).is_dir():
        staging_info = build_staged_curated_and_fixture(
            cfg,
            Path(raw_dir),
            out_dir,
            max_fixture_bytes=max_fixture_bytes,
        )
        pq_path = Path(staging_info["curated_parquet"])
    elif parquet_path is not None and Path(parquet_path).is_file():
        pq_path = Path(parquet_path).resolve()
        audit_rep = audit_curated_parquet(pq_path)
        if audit_rep["violations"]:
            raise ValueError(f"PROVENANCE_VIOLATION in {pq_path}: {audit_rep['violations']}")
        df_tmp = pd.read_parquet(pq_path)
        fixture_path = out_dir / f"{cfg.basin_id}_fixture.parquet"
        if pq_path.stat().st_size <= max_fixture_bytes:
            fix_df = df_tmp
            fix_df.to_parquet(fixture_path, index=False)
        else:
            fix_df = _downsample_basin_fixture(df_tmp, max_bytes=max_fixture_bytes, tmp_path=fixture_path)
            fix_df.to_parquet(fixture_path, index=False)
        fix_audit = audit_curated_parquet(fixture_path)
        if fix_audit["violations"]:
            raise ValueError(f"PROVENANCE_VIOLATION in staged fixture: {fix_audit['violations']}")
        staging_info = {
            "curated_parquet": str(pq_path),
            "curated_rows": int(len(df_tmp)),
            "curated_bytes": int(pq_path.stat().st_size),
            "fixture_parquet": str(fixture_path),
            "fixture_rows": int(len(fix_df)),
            "fixture_bytes": int(fixture_path.stat().st_size),
            "fixture_within_budget": bool(fixture_path.stat().st_size <= max_fixture_bytes),
            "by_modality": {str(k): int(v) for k, v in df_tmp["modality"].value_counts().to_dict().items()},
            "curated_audit": audit_rep,
            "fixture_audit": fix_audit,
        }
    else:
        raise FileNotFoundError(
            f"Provide a real raw archive (--raw-dir) or offline parquet (--parquet) for {cfg.basin_id!r}."
        )

    df = pd.read_parquet(pq_path)
    prov_ok, prov_errors = _verify_insar_provenance_and_look_vecs(df)
    fixture_ok = bool(staging_info["fixture_within_budget"])

    # 3. Cross-Modal Sentinel-1 InSAR vs. 3D GNSS Alignment
    insar_vel = df[
        df["modality"].astype(str).isin([ObservationModality.INSAR_LOS.value, ObservationModality.INSAR_VERTICAL.value])
        & (df["unit"].astype(str) == "mm_per_yr")
    ]
    frame_ids = sorted(
        {
            str((json.loads(m) if isinstance(m, str) else m).get("frame_id", "unknown"))
            for m in insar_vel["operator_meta_json"]
        }
    )
    alignment_reports: dict[str, Any] = {}
    align_objs: list[Any] = []
    for fid in frame_ids:
        try:
            rep = evaluate_insar_vs_gnss(df, basin_id=cfg.basin_id, frame_id=fid)
        except ValueError:
            continue
        alignment_reports[fid] = dataclasses.asdict(rep)
        align_objs.append(rep)

    primary_align = None
    if align_objs:
        max_n = max(int(r.n_stations) for r in align_objs)
        eligible = [r for r in align_objs if int(r.n_stations) >= max(2, int(math.ceil(0.8 * max_n)))]
        primary_align = min(eligible, key=lambda r: (float(r.rmse_mm_yr), -int(r.n_stations)))

    max_align_rmse = float(cfg.judge_targets.get("insar_vs_cgps_max_rmse_mm_yr", 15.0))
    align_ok = (
        primary_align is not None
        and primary_align.n_stations >= 2
        and primary_align.rmse_mm_yr <= max_align_rmse
    )
    primary_frame_id = primary_align.frame_id if primary_align is not None else (frame_ids[0] if frame_ids else None)

    # 4. Closed-Basin Open-Meteo Mass Balance
    meteo = df[df["modality"].astype(str) == ObservationModality.WAPOR_ET.value]
    if meteo.empty:
        raise RuntimeError(f"No Open-Meteo ET/P forcing rows found in {pq_path}.")
    priors = cfg.physical_priors
    zones: dict[str, dict[str, Any]] = {}
    max_mass_res = 0.0
    for zid, grp in meteo.groupby("station_id"):
        tm, hm, mres = infer_closed_basin_head_from_meteo(
            df,
            district_id=str(zid),
            specific_yield=float(priors.specific_yield_Sy),
        )
        max_mass_res = max(max_mass_res, float(mres))
        zones[str(zid)] = {
            "lat": float(grp["lat"].mean()),
            "lon": float(grp["lon"].mean()),
            "t_sec": tm,
            "h_m": hm,
            "mass_residual": float(mres),
        }
    mass_ok = max_mass_res < float(cfg.judge_targets.get("j3_discrete_mass_residual_max", 1.0e-6))

    # 5. Strictly Causal Blind Forecast (0 GNSS in Training, t_end_utc <= train_end)
    anchors = cfg.holdout_anchors or {}
    train_start_s = str(anchors.get("train_start", "2015-01-01"))
    train_end_s = str(anchors.get("train_end", "2021-12-31"))
    test_start_s = str(anchors.get("test_start", "2022-01-01"))
    test_end_s = str(anchors.get("test_end", "2025-12-31"))
    train_start_utc = _parse_date_utc(train_start_s, end_of_day=False)
    cutoff_utc = _parse_date_utc(train_end_s, end_of_day=True)
    test_end_utc = _parse_date_utc(test_end_s, end_of_day=True)

    gnss = df[df["modality"].astype(str) == ObservationModality.GNSS_3D.value]
    declared_blind = [str(s) for s in anchors.get("cgps_stations", [])] if isinstance(anchors.get("cgps_stations"), list) else []

    # Universal blind station selection (ZERO test-label peeking & spatial deduplication >1.0 km):
    # If not explicitly declared, evaluate ALL clean stations (>=1.5 yr post-cutoff coverage,
    # passing universal <=150 mm step QC), deduplicating co-located monuments (<1.0 km apart)
    # by total epoch count so dense urban clusters (e.g. MODE/MOPS 60m apart) aren't double-counted.
    candidate_stations: list[str] = []
    if declared_blind:
        candidate_stations = declared_blind
    else:
        eligible_sta: list[tuple[int, str, float, float]] = []
        for sid, grp in gnss.groupby("station_id"):
            g = grp.sort_values("t_start_utc")
            t_all = g["t_start_utc"].to_numpy(dtype=np.float64)
            u_all = g["value"].to_numpy(dtype=np.float64)
            if _has_sustained_antenna_step(t_all, u_all):
                continue
            post = g[(g["t_start_utc"] > cutoff_utc) & (g["t_start_utc"] <= test_end_utc)]
            if len(post) < 25:
                continue
            dt_yr = float((post["t_start_utc"].iloc[-1] - post["t_start_utc"].iloc[0]) / _SEC_PER_YEAR)
            if dt_yr < 1.5:
                continue
            eligible_sta.append((int(len(g)), str(sid), float(g["lat"].mean()), float(g["lon"].mean())))
        eligible_sta.sort(key=lambda x: (-x[0], x[1]))
        kept_coords: list[tuple[float, float]] = []
        for _n_ep, sid, slat, slon in eligible_sta:
            cos_l = max(1e-6, math.cos(math.radians(slat)))
            if any(
                math.hypot((slon - klon) * 111.32 * cos_l, (slat - klat) * 111.32) < 1.0
                for klat, klon in kept_coords
            ):
                continue
            kept_coords.append((slat, slon))
            candidate_stations.append(sid)
        candidate_stations.sort()

    prior_aq = AquitardParams(
        thickness_m=float(priors.aquitard_thickness_m),
        Kv_m_per_s=float(priors.aquitard_Kv_m_per_s),
        S_ske_m_inv=float(priors.elastic_specific_storage_S_ske_m_inv),
        S_skv_m_inv=float(priors.inelastic_specific_storage_S_skv_m_inv),
        S_y=float(priors.specific_yield_Sy),
        biot_alpha=float(priors.biot_alpha),
        rho_w=float(priors.water_density_kg_m3),
        g=float(priors.gravity_m_s2),
    )

    insar_radius_km = float(anchors.get("insar_search_radius_km", 8.0))
    per_station: dict[str, Any] = {}
    sq_errs_insar: list[float] = []
    sq_errs_pde_prior: list[float] = []
    sq_errs_raw_insar: list[float] = []
    max_t_end_used = 0
    max_plastic_viol = 0.0
    cf_candidates: list[tuple[float, str, Any, np.ndarray, np.ndarray, Any]] = []

    for sid in candidate_stations:
        g = gnss[gnss["station_id"].astype(str) == sid].sort_values("t_start_utc")
        if g.empty:
            continue
        lat_s, lon_s = float(g["lat"].mean()), float(g["lon"].mean())
        post = g[(g["t_start_utc"] > cutoff_utc) & (g["t_start_utc"] <= test_end_utc)]
        if len(post) < 10:
            continue
        tp = post["t_start_utc"].to_numpy(dtype=np.float64)
        tp_yr = (tp - tp[0]) / _SEC_PER_YEAR
        up_mm = post["value"].to_numpy(dtype=np.float64) * 1000.0
        dt_post_yr = float(tp_yr[-1])
        if dt_post_yr < 0.75:
            continue
        # OLS slope removes daily/weekly seasonal endpoint jitter while remaining 100% blind
        v_obs_post = float(np.polyfit(tp_yr, up_mm, 1)[0])
        v_obs_secant = float((up_mm[-1] - up_mm[0]) / dt_post_yr)

        nearest_zone = min(
            zones.keys(),
            key=lambda z: (zones[z]["lat"] - lat_s) ** 2 + (zones[z]["lon"] - lon_s) ** 2,
        )
        tm = zones[nearest_zone]["t_sec"]
        hm = zones[nearest_zone]["h_m"]

        # Strictly ZERO GNSS in causal frame selection (`frame_id=None`):
        # `_filter_causal_ifgs` selects frame purely by pre-cutoff proximity & pair count.
        try:
            cal = fit_causal_insar_poroelastic_model(
                df_obs=df,
                lat=lat_s,
                lon=lon_s,
                t_meteo_sec=tm,
                h_meteo_m=hm,
                priors=priors,
                train_start_utc=train_start_utc,
                cutoff_utc=cutoff_utc,
                max_radius_km=insar_radius_km,
                frame_id=None,
            )
        except ValueError:
            continue

        max_t_end_used = max(max_t_end_used, int(cal.velocity_est.max_t_end_utc))
        t_full = np.unique(
            np.concatenate([cal.t_train_sec, tm[(tm > cutoff_utc) & (tm <= test_end_utc)]])
        ).astype(np.float64)
        h_full = np.interp(t_full, tm, hm).astype(np.float64)
        pred = cal.model.predict(t_full, h_full)
        max_plastic_viol = max(max_plastic_viol, float(pred.max_plastic_violation))

        u_pred_post_mm = np.interp(tp, t_full, pred.u_z_total_m) * 1000.0
        v_pred_post = float(np.polyfit(tp_yr, u_pred_post_mm, 1)[0])
        err = v_pred_post - v_obs_post
        sq_errs_insar.append(err * err)

        prior_res = simulate_aquitard_1d(
            params=prior_aq,
            times_sec=t_full,
            h_top_m=h_full,
            h_bot_m=h_full,
            h_init_m=float(h_full[0]),
            h_pre_init_m=float(h_full[0]),
            nz=21,
            include_overburden_coupling=False,
        )
        u_prior_post_mm = np.interp(tp, t_full, prior_res.u_z_total_m) * 1000.0
        v_pde_prior = float(np.polyfit(tp_yr, u_prior_post_mm, 1)[0])
        sq_errs_pde_prior.append((v_pde_prior - v_obs_post) ** 2)

        v_raw_insar = float(min(0.0, cal.velocity_est.v_z_equiv_mm_yr))
        sq_errs_raw_insar.append((v_raw_insar - v_obs_post) ** 2)

        per_station[sid] = {
            "zone": nearest_zone,
            "lat": round(lat_s, 5),
            "lon": round(lon_s, 5),
            "causal_frame_id": str(cal.velocity_est.frame_id),
            "causal_insar_v_z_mm_yr": round(float(cal.velocity_est.v_z_equiv_mm_yr), 2),
            "causal_insar_n_ifgs": int(cal.velocity_est.n_ifgs_used),
            "causal_insar_max_t_end_utc": int(cal.velocity_est.max_t_end_utc),
            "observed_blind_ols_mm_yr": round(v_obs_post, 2),
            "observed_blind_secant_mm_yr": round(v_obs_secant, 2),
            "predicted_blind_ols_mm_yr": round(v_pred_post, 2),
            "ols_error_mm_yr": round(err, 2),
            "uncalibrated_1d_pde_prior_mm_yr": round(v_pde_prior, 2),
            "raw_causal_insar_extrapolation_mm_yr": round(v_raw_insar, 2),
            "max_plastic_violation": float(pred.max_plastic_violation),
        }
        cf_candidates.append((v_obs_post, sid, cal, t_full, h_full, pred))

    if not per_station:
        raise RuntimeError(
            f"Zero blind GNSS stations overlapped causal InSAR coverage for basin {cfg.basin_id!r}."
        )

    # Run +50 m counterfactual recharge arrest on the fastest-subsiding blind station
    cf_candidates.sort(key=lambda x: x[0])
    _, cf_sid, cf_cal, cf_t_full, cf_h_full, cf_pred = cf_candidates[0]
    i_cut = int(np.searchsorted(cf_t_full, cutoff_utc))
    h_cf = cf_h_full.copy()
    h_at_cut = float(np.interp(cutoff_utc, cf_t_full, cf_h_full))
    h_cf[cf_t_full > cutoff_utc] = h_at_cut + 50.0
    pred_cf = cf_cal.model.predict(cf_t_full, h_cf)
    max_plastic_viol = max(max_plastic_viol, float(pred_cf.max_plastic_violation))
    p_base_mm = abs(float(cf_pred.u_z_plastic_m[-1] - cf_pred.u_z_plastic_m[i_cut])) * 1000.0
    p_cf_mm = abs(float(pred_cf.u_z_plastic_m[-1] - pred_cf.u_z_plastic_m[i_cut])) * 1000.0
    arrest_pct = float(100.0 * (1.0 - p_cf_mm / max(1e-9, p_base_mm))) if p_base_mm > 1e-6 else 100.0
    cf_summary = {
        "station_id": cf_sid,
        "baseline_post_cutoff_plastic_mm": round(p_base_mm, 2),
        "plus50m_post_cutoff_plastic_mm": round(p_cf_mm, 2),
        "plastic_arrest_pct": round(arrest_pct, 2),
        "max_plastic_violation": float(pred_cf.max_plastic_violation),
    }

    blind_rmse = float(np.sqrt(np.mean(sq_errs_insar)))
    pde_prior_rmse = float(np.sqrt(np.mean(sq_errs_pde_prior)))
    raw_insar_rmse = float(np.sqrt(np.mean(sq_errs_raw_insar)))
    leakage_free = max_t_end_used <= cutoff_utc
    plastic_ok = max_plastic_viol == 0.0
    min_arrest_pct = float(cfg.judge_targets.get("counterfactual_arrest_min_pct", 80.0))
    cf_ok = arrest_pct >= min_arrest_pct
    max_blind_rmse = float(cfg.judge_targets.get("blind_insar_velocity_rmse_mm_yr", max_align_rmse))
    blind_ok = blind_rmse <= max_blind_rmse

    # 6. Parcel-Scale InSAR Differential Shear Contrast
    shear_core_cfg = anchors.get("shear_core_sites")
    shear_ctrl_cfg = anchors.get("shear_control_sites")
    core_grads: dict[str, Any] = {}
    ctrl_grads: dict[str, Any] = {}
    if isinstance(shear_core_cfg, dict) and isinstance(shear_ctrl_cfg, dict) and shear_core_cfg and shear_ctrl_cfg:
        for name, coords in shear_core_cfg.items():
            try:
                ge = compute_local_insar_gradient(
                    float(coords[0]), float(coords[1]), df, radius_km=8.0, frame_id=primary_frame_id
                )
                core_grads[str(name)] = {
                    "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
                    "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
                    "n_pixels": int(ge.n_pixels),
                }
            except ValueError:
                continue
        for name, coords in shear_ctrl_cfg.items():
            try:
                ge = compute_local_insar_gradient(
                    float(coords[0]), float(coords[1]), df, radius_km=8.0, frame_id=primary_frame_id
                )
                ctrl_grads[str(name)] = {
                    "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
                    "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
                    "n_pixels": int(ge.n_pixels),
                }
            except ValueError:
                continue
    elif not insar_vel.empty and primary_frame_id is not None:
        # Automatic non-GNSS contrast: most subsiding vs. most stable coherent InSAR pixels
        f_vel = insar_vel[
            insar_vel["operator_meta_json"].astype(str).str.contains(primary_frame_id, regex=False)
        ]
        if len(f_vel) >= 20:
            q05 = f_vel.nsmallest(3, "value")
            q95 = f_vel.iloc[(f_vel["value"].abs()).argsort()[:3]]
            for idx_r, row in enumerate(q05.itertuples(index=False)):
                try:
                    ge = compute_local_insar_gradient(
                        float(row.lat), float(row.lon), df, radius_km=8.0, frame_id=primary_frame_id
                    )
                    core_grads[f"auto_subsidence_core_{idx_r}"] = {
                        "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
                        "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
                        "n_pixels": int(ge.n_pixels),
                    }
                except ValueError:
                    continue
            for idx_r, row in enumerate(q95.itertuples(index=False)):
                try:
                    ge = compute_local_insar_gradient(
                        float(row.lat), float(row.lon), df, radius_km=8.0, frame_id=primary_frame_id
                    )
                    ctrl_grads[f"auto_stable_margin_{idx_r}"] = {
                        "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
                        "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
                        "n_pixels": int(ge.n_pixels),
                    }
                except ValueError:
                    continue

    mean_core_shear = float(np.mean([v["shear_grad_mm_per_km_yr"] for v in core_grads.values()])) if core_grads else 0.0
    mean_ctrl_shear = float(np.mean([v["shear_grad_mm_per_km_yr"] for v in ctrl_grads.values()])) if ctrl_grads else 0.0
    shear_contrast = float(mean_core_shear / max(0.05, mean_ctrl_shear)) if (core_grads and ctrl_grads) else 1.0

    gates = {
        "physics_unmodified_sha256_ok": phys_ok,
        "provenance_ok": prov_ok,
        "fixture_budget_ok": fixture_ok,
        "insar_gnss_align_ok": align_ok,
        "mass_closure_ok": mass_ok,
        "leakage_free": leakage_free,
        "plastic_irreversible_ok": plastic_ok,
        "counterfactual_arrest_ok": cf_ok,
        "causal_blind_forecast_ok": blind_ok,
    }
    overall_pass = all(gates.values())

    # 7. Emit staged promotion artifacts (never editing locked files)
    staged_cfg_path = out_dir / f"{cfg.basin_id}.json"
    staged_cfg_path.write_text(json.dumps(cfg.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")

    splits_patch = {
        "basin_id": cfg.basin_id,
        "target_file": "benchmarks/splits.json",
        "splits_entry": {
            "temporal_split": {
                "train_start": train_start_s,
                "train_end": train_end_s,
                "test_start": test_start_s,
                "test_end": test_end_s,
            },
            "spatial_holdout": {
                "exclusion_buffer_km": float(cfg.buffer_km),
                "well_holdout_fraction": 0.25,
                "random_seed": 20261129,
                "strictly_withheld_cgps": sorted(per_station.keys()),
            },
        },
    }
    splits_patch_path = out_dir / "splits_patch.json"
    splits_patch_path.write_text(json.dumps(splits_patch, indent=2) + "\n", encoding="utf-8")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "basin_id": cfg.basin_id,
        "display_name": cfg.display_name,
        "country": cfg.country,
        "geomechanical_regime": cfg.geomechanical_regime.value,
        "staging": staging_info,
        "staged_config_path": str(staged_cfg_path),
        "staged_splits_patch_path": str(splits_patch_path),
        "zero_shot_physics_sha256": {
            "unmodified_vs_stage3_d581645": phys_ok,
            "module_hashes": phys_hashes,
        },
        "provenance_errors": prov_errors,
        "cross_modal_alignment": {
            "primary_frame_id": primary_frame_id,
            "max_rmse_target_mm_yr": max_align_rmse,
            "frames": alignment_reports,
        },
        "closed_basin_mass_balance": {
            "n_zones": len(zones),
            "max_mass_closure_residual": max_mass_res,
        },
        "causal_blind_forecast": {
            "zero_gnss_in_training": True,
            "train_start": train_start_s,
            "train_end": train_end_s,
            "test_start": test_start_s,
            "test_end": test_end_s,
            "strict_cutoff_utc": cutoff_utc,
            "max_insar_t_end_utc_used": max_t_end_used,
            "n_blind_stations": len(per_station),
            "blind_rmse_mm_yr": round(blind_rmse, 2),
            "max_blind_rmse_target_mm_yr": max_blind_rmse,
            "uncalibrated_1d_pde_prior_rmse_mm_yr": round(pde_prior_rmse, 2),
            "raw_causal_insar_extrapolation_rmse_mm_yr": round(raw_insar_rmse, 2),
            "max_plastic_violation": float(max_plastic_viol),
            "counterfactual_recharge_plus50m": cf_summary,
            "per_station": per_station,
        },
        "insar_differential_shear": {
            "primary_frame_id": primary_frame_id,
            "mean_core_shear_mm_per_km_yr": round(mean_core_shear, 2),
            "mean_control_shear_mm_per_km_yr": round(mean_ctrl_shear, 2),
            "shear_contrast_ratio": round(shear_contrast, 2),
            "core_sites": core_grads,
            "control_sites": ctrl_grads,
        },
        "gates": gates,
        "overall_pass": overall_pass,
    }

    report_path = out_dir / "onboarding_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
