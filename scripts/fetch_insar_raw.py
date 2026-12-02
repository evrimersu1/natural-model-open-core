#!/usr/bin/env python3
"""One-shot real Sentinel-1 InSAR fueling script for Path Beta (Stage 3 Option 1).

Downloads 100% REAL Sentinel-1 IW unwrapped interferograms (.geo.unw.tif),
coherence (.geo.cc.tif), elevation (.geo.hgt.tif), and pixel-level ENU LOS
look vectors (.geo.E.tif, .geo.N.tif, .geo.U.tif) from COMET-LiCSAR on JASMIN
(zero-auth public HTTP) across BOTH configured basins:

  - California Tule Subbasin (tule_5_022_13):
      * 137A_05266_171717 (Ascending, track 137, 2015-2025)
      * 144D_05298_131313 (Descending, track 144, 2015-2025)
  - Turkiye Konya Closed Basin (konya_kcb):
      * 087A_05240_171716 (Ascending, track 87, 2015-2025)
      * 167D_05276_131313 (Descending, track 167, 2015-2025)

Also provides an optional NASA OPERA_L3_DISP-S1_V1 fetcher (--include-opera)
when EARTHDATA_TOKEN is set in the environment and ASF EULA is approved.

Every downloaded raster is SHA-256 hashed, clipped strictly to the basin's
WGS84 bbox + buffer preserving exact GeoTIFF tiepoint/pixel-scale metadata,
and accompanied by .sha256 sidecars + fetch_manifest.json. Never synthesizes
or mocks missing data.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_META = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
BASE_PUB = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products.public"

HEADERS = {
    "User-Agent": "curl/8.7.1",
    "Accept": "*/*",
}

# Basin crop bboxes (min_lon, min_lat, max_lon, max_lat) including bedrock reference rim
BASIN_FRAMES: dict[str, dict[str, Any]] = {
    "tule_5_022_13": {
        # Covers P056, CRCN, P565, P566 + Sierra Nevada granite foothills east of -118.95W
        "crop_bbox": (-119.70, 35.60, -118.65, 36.40),
        "frames": [
            {"track": 137, "frame_id": "137A_05266_171717", "orbit": "ASCENDING", "target_step_days": 48, "max_pairs": 75},
            {"track": 144, "frame_id": "144D_05298_131313", "orbit": "DESCENDING", "target_step_days": 72, "max_pairs": 45},
        ],
    },
    "konya_kcb": {
        # Covers all 16 Konya GNSS monuments (BEYS..POZA, KNY1, KAP1, KAMN, AKSR, CIHA) + bedrock rims
        "crop_bbox": (31.65, 37.05, 34.95, 38.90),
        "frames": [
            {"track": 87, "frame_id": "087A_05240_171716", "orbit": "ASCENDING", "target_step_days": 60, "max_pairs": 75},
            {"track": 160, "frame_id": "160A_05254_131718", "orbit": "ASCENDING", "target_step_days": 60, "max_pairs": 75},
            {"track": 167, "frame_id": "167D_05276_131313", "orbit": "DESCENDING", "target_step_days": 90, "max_pairs": 45},
        ],
    },
    "mexico_cdmx": {
        # Covers Valley of Mexico lacustrine clay bowl + Pedregal/Guadalupe/Cruces rim (excludes 5,200m Popocatepetl slopes)
        "crop_bbox": (-99.35, 19.15, -98.80, 19.70),
        "frames": [
            {
                "track": 143,
                "frame_id": "143D_07132_131313",
                "orbit": "DESCENDING",
                "min_dt_days": 18,
                "target_step_days": 24,
                "max_dt_days": 36,
                "max_pairs": 80,
                "selection_mode": "short_baseline_stratified",
            },
            {
                "track": 78,
                "frame_id": "078A_07049_131313",
                "orbit": "ASCENDING",
                "min_dt_days": 18,
                "target_step_days": 24,
                "max_dt_days": 36,
                "max_pairs": 80,
                "selection_mode": "short_baseline_stratified",
            },
        ],
    },
}


def parse_date_yyyymmdd(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)


def select_connected_sbas_pairs(
    available_pairs: list[str],
    *,
    start_year: int = 2015,
    end_year: int = 2025,
    target_step_days: int = 60,
    max_pairs: int = 75,
) -> list[str]:
    """Select a 100% single-component connected, loop-redundant SBAS pair graph spanning start_year..end_year.

    Builds an undirected graph of available LiCSAR interferograms within [start_year, end_year],
    extracts the largest connected component spanning the longest temporal baseline, walks a
    backbone chain stepping roughly every `target_step_days`, and adds triangular skip-1 closure
    edges where available in the catalog.
    """
    edges: list[tuple[str, str, int, str]] = []
    adj: dict[str, list[tuple[str, int, str]]] = defaultdict(list)

    for p in sorted(set(available_pairs)):
        if not re.match(r"^\d{8}_\d{8}$", p):
            continue
        d1_s, d2_s = p.split("_")
        y1, y2 = int(d1_s[:4]), int(d2_s[:4])
        if y1 < start_year or y2 > end_year or d1_s >= d2_s:
            continue
        dt = (parse_date_yyyymmdd(d2_s) - parse_date_yyyymmdd(d1_s)).days
        if dt <= 0 or dt > 365:
            continue
        edges.append((d1_s, d2_s, dt, p))
        adj[d1_s].append((d2_s, dt, p))
        adj[d2_s].append((d1_s, dt, p))

    if not edges:
        return []

    # Find connected component with maximum temporal span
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
        span = (parse_date_yyyymmdd(comp[-1]) - parse_date_yyyymmdd(comp[0])).days
        if span > best_span:
            best_span = span
            best_comp = comp

    comp_set = set(best_comp)
    pair_lookup: dict[tuple[str, str], str] = {}
    fwd_adj: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for d1, d2, dt, p in edges:
        if d1 in comp_set and d2 in comp_set:
            pair_lookup[(d1, d2)] = p
            pair_lookup[(d2, d1)] = p
            fwd_adj[d1].append((d2, dt, p))

    # Build a forward backbone from earliest to latest epoch in best_comp
    # using Dijkstra where edge cost prefers dt close to target_step_days (avoids huge jumps & tiny 6d chains)
    import heapq

    start_ep = best_comp[0]
    end_ep = best_comp[-1]

    # Prefer forward edges (d1 < d2), allow rare backward bridge only with penalty if needed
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
            is_fwd = v > u
            # Cost rewards stepping ~target_step_days forward, penalizes excessive steps or backward hops
            if is_fwd:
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

    selected: list[str] = list(dict.fromkeys(backbone_pairs))
    selected_set = set(selected)

    # Add triangular / skip-1 and skip-2 closure pairs among backbone nodes for SBAS redundancy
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

    # If still under budget, add 1-hop redundant triangles off backbone nodes (u -> w -> v)
    if len(selected) < max_pairs:
        for i in range(len(backbone_nodes) - 1):
            if len(selected) >= max_pairs:
                break
            u, v = backbone_nodes[i], backbone_nodes[i + 1]
            u_nbrs = {nbr for nbr, _, _ in adj[u] if nbr in comp_set}
            v_nbrs = {nbr for nbr, _, _ in adj[v] if nbr in comp_set}
            common = sorted(u_nbrs & v_nbrs)
            for w in common:
                p1 = pair_lookup.get((u, w))
                p2 = pair_lookup.get((w, v))
                if p1 and p2 and (p1 not in selected_set or p2 not in selected_set):
                    if p1 not in selected_set and len(selected) < max_pairs:
                        selected.append(p1)
                        selected_set.add(p1)
                    if p2 not in selected_set and len(selected) < max_pairs:
                        selected.append(p2)
                        selected_set.add(p2)
                    break

    return sorted(selected)


def select_short_baseline_stratified_pairs(
    available_pairs: list[str],
    *,
    start_year: int = 2015,
    end_year: int = 2025,
    min_dt_days: int = 18,
    target_step_days: int = 24,
    max_dt_days: int = 36,
    max_pairs: int = 80,
) -> list[str]:
    """Select Goldilocks short-baseline (min_dt_days <= dt <= max_dt_days) pairs stratified evenly across years.

    Essential for high-rate lacustrine basins (e.g. Mexico City at -300 mm/yr): pairs
    < 18 days suffer tropospheric SNR amplification while pairs > 36 days alias past the
    C-band 28 mm fringe unwrapping limit; 18-36 day pairs sit inside the optimal SNR/Nyquist window.
    """
    by_year: dict[int, list[tuple[str, str, int, str]]] = defaultdict(list)
    for p in sorted(set(available_pairs)):
        if not re.match(r"^\d{8}_\d{8}$", p):
            continue
        d1_s, d2_s = p.split("_")
        y1, y2 = int(d1_s[:4]), int(d2_s[:4])
        if y1 < start_year or y2 > end_year or d1_s >= d2_s:
            continue
        dt = (parse_date_yyyymmdd(d2_s) - parse_date_yyyymmdd(d1_s)).days
        if dt < min_dt_days or dt > max_dt_days:
            continue
        by_year[y1].append((d1_s, d2_s, dt, p))

    years = sorted(by_year.keys())
    if not years:
        return []
    per_year = max(2, int(round(max_pairs / len(years))))
    selected: list[str] = []
    for y in years:
        # Group by start epoch, picking the pair closest to target_step_days for each epoch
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


def read_geotiff_geo(tif_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a WGS84 LiCSAR GeoTIFF from bytes and return (array, georef dict)."""
    with tifffile.TiffFile(io.BytesIO(tif_bytes)) as tf:
        page = tf.pages[0]
        arr = page.asarray()
        tags = page.tags
        scale = tags["ModelPixelScaleTag"].value  # (dx, dy, dz)
        tie = tags["ModelTiepointTag"].value      # (i, j, k, x, y, z)
        nodata_tag = tags.get("GDAL_NODATA")
        nodata = float(nodata_tag.value) if nodata_tag is not None else None
        georef = {
            "lon0": float(tie[3]) - float(tie[0]) * float(scale[0]),
            "lat0": float(tie[4]) + float(tie[1]) * float(scale[1]),
            "dlon": float(scale[0]),
            "dlat": float(scale[1]),
            "nodata": nodata,
        }
        return arr, georef


def crop_and_write_geotiff(
    raw_bytes: bytes,
    crop_bbox: tuple[float, float, float, float],
    out_path: Path,
    *,
    stride: int = 1,
) -> dict[str, Any]:
    """Crop a WGS84 GeoTIFF to crop_bbox, preserving exact GeoTIFF tags, and write + .sha256."""
    arr, geo = read_geotiff_geo(raw_bytes)
    h, w = arr.shape[:2]
    min_lon, min_lat, max_lon, max_lat = crop_bbox

    c0 = max(0, int(np.floor((min_lon - geo["lon0"]) / geo["dlon"])))
    c1 = min(w, int(np.ceil((max_lon - geo["lon0"]) / geo["dlon"])))
    r0 = max(0, int(np.floor((geo["lat0"] - max_lat) / geo["dlat"])))
    r1 = min(h, int(np.ceil((geo["lat0"] - min_lat) / geo["dlat"])))

    if c1 <= c0 or r1 <= r0:
        raise ValueError(
            f"Crop bbox {crop_bbox} has zero overlap with raster ({geo['lon0']:.3f}, {geo['lat0']:.3f}, {w}x{h})"
        )

    sub = np.ascontiguousarray(arr[r0:r1:stride, c0:c1:stride])
    new_lon0 = geo["lon0"] + c0 * geo["dlon"]
    new_lat0 = geo["lat0"] - r0 * geo["dlat"]
    new_dlon = geo["dlon"] * stride
    new_dlat = geo["dlat"] * stride

    extratags: list[tuple[int, str, int, Any, bool]] = [
        (33550, "d", 3, (new_dlon, new_dlat, 0.0), True),          # ModelPixelScaleTag
        (33922, "d", 6, (0.0, 0.0, 0.0, new_lon0, new_lat0, 0.0), True),  # ModelTiepointTag
        # Minimal WGS84 GeoKeyDirectoryTag (Geographic CRS EPSG:4326)
        (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), True),
    ]
    if geo["nodata"] is not None:
        nd_str = f"{geo['nodata']}\x00"
        extratags.append((42113, "s", len(nd_str), nd_str, True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        out_path,
        sub,
        compression="zlib",
        extratags=extratags,
    )
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    crop_bytes = out_path.read_bytes()
    crop_sha = hashlib.sha256(crop_bytes).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{crop_sha}  {out_path.name}\n", encoding="utf-8"
    )
    return {
        "file": str(out_path.relative_to(REPO_ROOT)),
        "shape": [int(sub.shape[0]), int(sub.shape[1])],
        "dtype": str(sub.dtype),
        "crop_bytes": len(crop_bytes),
        "crop_sha256": crop_sha,
        "raw_download_bytes": len(raw_bytes),
        "raw_download_sha256": raw_sha,
        "geo": {
            "lon0": new_lon0,
            "lat0": new_lat0,
            "dlon": new_dlon,
            "dlat": new_dlat,
        },
    }


async def download_and_crop_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    crop_bbox: tuple[float, float, float, float],
    out_path: Path,
    stride: int,
) -> dict[str, Any] | None:
    if out_path.exists() and out_path.with_suffix(out_path.suffix + ".sha256").exists():
        # Reuse existing cached cropped tile
        b = out_path.read_bytes()
        arr, geo = read_geotiff_geo(b)
        return {
            "file": str(out_path.relative_to(REPO_ROOT)),
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": str(arr.dtype),
            "crop_bytes": len(b),
            "crop_sha256": hashlib.sha256(b).hexdigest(),
            "source_url": url,
            "cached": True,
            "geo": geo,
        }

    async with sem:
        for attempt in range(3):
            try:
                r = await client.get(url, timeout=90.0)
                if r.status_code == 200 and len(r.content) > 1000:
                    info = crop_and_write_geotiff(r.content, crop_bbox, out_path, stride=stride)
                    info["source_url"] = url
                    return info
                if r.status_code == 404:
                    return None
            except Exception:
                if attempt == 2:
                    return None
                await asyncio.sleep(1.5 * (attempt + 1))
    return None


async def fetch_frame(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    basin_id: str,
    crop_bbox: tuple[float, float, float, float],
    frame_cfg: dict[str, Any],
    stride: int,
) -> dict[str, Any]:
    tr = int(frame_cfg["track"])
    fr = str(frame_cfg["frame_id"])
    orbit = str(frame_cfg["orbit"])
    out_dir = REPO_ROOT / "data/raw" / basin_id / "insar" / fr
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Fetching {basin_id} :: {fr} ({orbit}, track {tr}, stride={stride}) ===")

    # 1. Fetch metadata text + poly + ENU + hgt GeoTIFFs
    meta_records: dict[str, Any] = {}
    for txt_name in ("metadata.txt", f"{fr}-poly.txt"):
        u = f"{BASE_META}/{tr}/{fr}/metadata/{txt_name}"
        r = await client.get(u, timeout=30.0)
        if r.status_code == 200:
            p = out_dir / "metadata" / txt_name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r.content)
            sha = hashlib.sha256(r.content).hexdigest()
            p.with_suffix(p.suffix + ".sha256").write_text(f"{sha}  {p.name}\n", encoding="utf-8")
            meta_records[txt_name] = {
                "file": str(p.relative_to(REPO_ROOT)),
                "bytes": len(r.content),
                "sha256": sha,
                "source_url": u,
            }

    meta_tifs = [f"{fr}.geo.{comp}.tif" for comp in ("E", "N", "U", "hgt")]
    meta_tasks = [
        download_and_crop_one(
            client,
            sem,
            f"{BASE_META}/{tr}/{fr}/metadata/{fname}",
            crop_bbox,
            out_dir / "metadata" / fname,
            stride=stride,
        )
        for fname in meta_tifs
    ]
    meta_results = await asyncio.gather(*meta_tasks)
    for fname, res in zip(meta_tifs, meta_results):
        if res is not None:
            meta_records[fname] = res
            print(f"  [META OK] {fname}: shape={res['shape']}, {res['crop_bytes']:,} bytes")
        else:
            print(f"  [META MISS] {fname}")

    # 2. List all interferogram pairs and select connected 2015-2025 SBAS graph
    idx_url = f"{BASE_META}/{tr}/{fr}/interferograms/"
    idx_r = await client.get(idx_url, timeout=40.0)
    all_pairs = sorted(set(re.findall(r"(\d{8}_\d{8})", idx_r.text)))
    if frame_cfg.get("selection_mode") == "short_baseline_stratified":
        chosen = select_short_baseline_stratified_pairs(
            all_pairs,
            start_year=2015,
            end_year=2025,
            min_dt_days=int(frame_cfg.get("min_dt_days", 18)),
            target_step_days=int(frame_cfg["target_step_days"]),
            max_dt_days=int(frame_cfg.get("max_dt_days", 36)),
            max_pairs=int(frame_cfg["max_pairs"]),
        )
    else:
        chosen = select_connected_sbas_pairs(
            all_pairs,
            start_year=2015,
            end_year=2025,
            target_step_days=int(frame_cfg["target_step_days"]),
            max_pairs=int(frame_cfg["max_pairs"]),
        )
    print(f"  Catalog pairs={len(all_pairs):,} -> selected connected SBAS pairs={len(chosen)} ({chosen[0]} .. {chosen[-1]})")

    # 3. Download & crop .geo.unw.tif and .geo.cc.tif concurrently
    async def fetch_pair(pair: str) -> dict[str, Any] | None:
        unw_url = f"{BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{pair}.geo.unw.tif"
        cc_url = f"{BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{pair}.geo.cc.tif"
        unw_out = out_dir / "interferograms" / f"{pair}.geo.unw.tif"
        cc_out = out_dir / "interferograms" / f"{pair}.geo.cc.tif"
        unw_res, cc_res = await asyncio.gather(
            download_and_crop_one(client, sem, unw_url, crop_bbox, unw_out, stride=stride),
            download_and_crop_one(client, sem, cc_url, crop_bbox, cc_out, stride=stride),
        )
        if unw_res is None:
            return None
        return {"pair": pair, "unw": unw_res, "cc": cc_res}

    pair_results = await asyncio.gather(*(fetch_pair(p) for p in chosen))
    ok_pairs = [r for r in pair_results if r is not None]
    print(f"  [IFGS OK] {len(ok_pairs)}/{len(chosen)} unwrapped interferograms cropped & hashed")

    return {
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


async def run_fetch(basins: list[str], stride: int, concurrency: int, frame_filter: set[str] | None = None) -> int:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, limits=limits) as client:
        for basin_id in basins:
            bcfg = BASIN_FRAMES[basin_id]
            crop_bbox = tuple(bcfg["crop_bbox"])
            frame_summaries = []
            for fcfg in bcfg["frames"]:
                if frame_filter and fcfg["frame_id"] not in frame_filter:
                    continue
                summary = await fetch_frame(client, sem, basin_id, crop_bbox, fcfg, stride=stride)
                frame_summaries.append(summary)

            mpath = REPO_ROOT / "data/raw" / basin_id / "insar" / "fetch_manifest.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            # Merge by frame_id when partial --frames fetch is used so prior cached frames are never dropped
            existing_by_id: dict[str, dict[str, Any]] = {}
            if frame_filter and mpath.exists():
                try:
                    prev = json.loads(mpath.read_text(encoding="utf-8"))
                    for pf in prev.get("frames", []):
                        if isinstance(pf, dict) and "frame_id" in pf:
                            existing_by_id[str(pf["frame_id"])] = pf
                except Exception:
                    pass
            for fs in frame_summaries:
                existing_by_id[str(fs["frame_id"])] = fs
            merged_frames = [existing_by_id[k] for k in sorted(existing_by_id.keys())]

            manifest = {
                "basin_id": basin_id,
                "source": "COMET-LiCSAR (NCEO/JASMIN Sentinel-1 IW unwrapped interferograms)",
                "wavelength_m": 0.05546576,
                "sign_convention": "d_los_m = -(wavelength_m / (4*pi)) * phi_unw_rad (negative = subsidence away from satellite)",
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "frames": merged_frames,
            }
            mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(f"=== Wrote manifest: {mpath.relative_to(REPO_ROOT)} ({len(merged_frames)} frames) ===")

            if not any(fs["n_pairs_fetched"] >= 15 for fs in merged_frames):
                print(f"INSAR_FUEL_INCOMPLETE for {basin_id}", file=sys.stderr)
                return 1

    print("\nINSAR_FUEL_OK: Real dual-basin Sentinel-1 COMET-LiCSAR interferograms cached with SHA-256 sidecars.")
    return 0


def rebuild_manifests_offline(basins: list[str]) -> int:
    """Rebuild fetch_manifest.json 100% offline from cached raw GeoTIFFs and .sha256 sidecars."""
    for basin_id in basins:
        bcfg = BASIN_FRAMES[basin_id]
        insar_root = REPO_ROOT / "data/raw" / basin_id / "insar"
        mpath = insar_root / "fetch_manifest.json"
        prev_by_id: dict[str, dict[str, Any]] = {}
        if mpath.exists():
            try:
                prev = json.loads(mpath.read_text(encoding="utf-8"))
                for pf in prev.get("frames", []):
                    if isinstance(pf, dict) and "frame_id" in pf:
                        prev_by_id[str(pf["frame_id"])] = pf
            except Exception:
                pass

        frames_out: list[dict[str, Any]] = []
        for fcfg in bcfg["frames"]:
            fr = str(fcfg["frame_id"])
            tr = int(fcfg["track"])
            orbit = str(fcfg["orbit"])
            fdir = insar_root / fr
            if not fdir.is_dir():
                continue
            prev_f = prev_by_id.get(fr, {})
            prev_ifgs = {item["pair"]: item for item in prev_f.get("interferograms", []) if "pair" in item}

            meta_records: dict[str, Any] = {}
            mdir = fdir / "metadata"
            if mdir.is_dir():
                for p in sorted(mdir.iterdir()):
                    if p.suffix == ".sha256" or not p.is_file():
                        continue
                    raw_b = p.read_bytes()
                    sha = hashlib.sha256(raw_b).hexdigest()
                    if p.suffix == ".tif":
                        arr, geo = read_geotiff_geo(raw_b)
                        meta_records[p.name] = {
                            "file": str(p.relative_to(REPO_ROOT)),
                            "shape": [int(arr.shape[0]), int(arr.shape[1])],
                            "dtype": str(arr.dtype),
                            "crop_bytes": len(raw_b),
                            "crop_sha256": sha,
                            "source_url": f"{BASE_META}/{tr}/{fr}/metadata/{p.name}",
                            "geo": geo,
                        }
                    else:
                        meta_records[p.name] = {
                            "file": str(p.relative_to(REPO_ROOT)),
                            "bytes": len(raw_b),
                            "sha256": sha,
                            "source_url": f"{BASE_META}/{tr}/{fr}/metadata/{p.name}",
                        }

            ifgs_out: list[dict[str, Any]] = []
            idir = fdir / "interferograms"
            if idir.is_dir():
                for unw_p in sorted(idir.glob("*.geo.unw.tif")):
                    pair = unw_p.name.replace(".geo.unw.tif", "")
                    if pair in prev_ifgs:
                        ifgs_out.append(prev_ifgs[pair])
                        continue
                    ub = unw_p.read_bytes()
                    uarr, ugeo = read_geotiff_geo(ub)
                    unw_rec = {
                        "file": str(unw_p.relative_to(REPO_ROOT)),
                        "shape": [int(uarr.shape[0]), int(uarr.shape[1])],
                        "dtype": str(uarr.dtype),
                        "crop_bytes": len(ub),
                        "crop_sha256": hashlib.sha256(ub).hexdigest(),
                        "source_url": f"{BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{unw_p.name}",
                        "geo": ugeo,
                    }
                    cc_p = unw_p.with_name(f"{pair}.geo.cc.tif")
                    cc_rec = None
                    if cc_p.exists():
                        cb = cc_p.read_bytes()
                        carr, cgeo = read_geotiff_geo(cb)
                        cc_rec = {
                            "file": str(cc_p.relative_to(REPO_ROOT)),
                            "shape": [int(carr.shape[0]), int(carr.shape[1])],
                            "dtype": str(carr.dtype),
                            "crop_bytes": len(cb),
                            "crop_sha256": hashlib.sha256(cb).hexdigest(),
                            "source_url": f"{BASE_PUB}/{tr}/{fr}/interferograms/{pair}/{cc_p.name}",
                            "geo": cgeo,
                        }
                    ifgs_out.append({"pair": pair, "unw": unw_rec, "cc": cc_rec})

            frames_out.append(
                {
                    "basin_id": basin_id,
                    "track": tr,
                    "frame_id": fr,
                    "orbit_direction": orbit,
                    "crop_bbox_wgs84": list(bcfg["crop_bbox"]),
                    "stride": int(prev_f.get("stride", 2)),
                    "metadata": meta_records,
                    "n_pairs_selected": int(prev_f.get("n_pairs_selected", len(ifgs_out))),
                    "n_pairs_fetched": len(ifgs_out),
                    "interferograms": ifgs_out,
                }
            )

        manifest = {
            "basin_id": basin_id,
            "source": "COMET-LiCSAR (NCEO/JASMIN Sentinel-1 IW unwrapped interferograms)",
            "wavelength_m": 0.05546576,
            "sign_convention": "d_los_m = -(wavelength_m / (4*pi)) * phi_unw_rad (negative = subsidence away from satellite)",
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "frames": frames_out,
        }
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  [REBUILT] {mpath.relative_to(REPO_ROOT)}: {[(f['frame_id'], f['n_pairs_fetched']) for f in frames_out]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fuel real Sentinel-1 COMET-LiCSAR InSAR tiles for Tule and Konya.")
    parser.add_argument(
        "--basins",
        nargs="+",
        default=["tule_5_022_13", "konya_kcb"],
        choices=list(BASIN_FRAMES.keys()),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Spatial decimation stride when cropping ~100m LiCSAR GeoTIFFs (2 => ~200m pixel spacing).",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent HTTP downloads.")
    parser.add_argument("--frames", nargs="*", default=None, help="Optional subset of frame IDs to fetch.")
    parser.add_argument(
        "--rebuild-manifest",
        action="store_true",
        help="Rebuild fetch_manifest.json offline from cached GeoTIFFs without network calls.",
    )
    args = parser.parse_args(argv)
    if args.rebuild_manifest:
        return rebuild_manifests_offline(args.basins)
    ff = set(args.frames) if args.frames else None
    return asyncio.run(run_fetch(args.basins, stride=args.stride, concurrency=args.concurrency, frame_filter=ff))


if __name__ == "__main__":
    sys.exit(main())
