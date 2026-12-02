"""Ungridded COMET-LiCSAR Sentinel-1 IW InSAR adapter (NGI Principles 1 & 2).

Ingests cached, SHA-256-verified COMET-LiCSAR unwrapped interferograms
(`*.geo.unw.tif`), coherence maps (`*.geo.cc.tif`), elevation (`*.geo.hgt.tif`),
and pixel-level ENU LOS unit vectors (`*.geo.{E,N,U}.tif`) into canonical
ungridded `EarthObservation` rows (`ObservationModality.INSAR_LOS`,
`ProvenanceClass.CALIBRATED_RETRIEVAL`).

Geography-agnostic design:
  - Zero basin-specific hardcoding or GNSS station coordinates.
  - References each unwrapped interferogram to the frame's natural upland
    bedrock elevation collar (`[q70, q95]` of valid swath elevation with
    coherence >= 0.35), eliminating arbitrary per-pair unwrapping offsets with
    ZERO GNSS circularity.
  - Emits two complementary native-resolution InSAR record types:
      1. `comet_licsar_los_velocity` (`mm_per_yr`): dense coherent pixel grid
         for parcel-scale `mm/km/yr` differential shear gradients.
      2. `comet_licsar_ifg_los_disp` (`m`): native pairwise interferometric LOS
         displacement increments `[t_start_utc, t_end_utc]` so downstream SBAS
         and causal assimilation filter strictly by `t_end_utc <= cutoff_utc`
         with zero temporal leakage.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from natural_model.schema import EarthObservation, ObservationModality, ProvenanceClass

logging.getLogger("tifffile").setLevel(logging.ERROR)

SENTINEL1_WAVELENGTH_M = 0.05546576
_SECONDS_PER_YEAR = 365.25 * 86400.0
_PAIR_RE = re.compile(r"^(\d{8})_(\d{8})\.geo\.unw\.tif$")


def _read_geotiff_with_geo(path: Path) -> tuple[np.ndarray, float, float, float, float]:
    """Read a WGS84 GeoTIFF returning (array, lon0, lat0, dlon, dlat)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            arr = page.asarray()
            tags = page.tags
            scale = tags["ModelPixelScaleTag"].value
            tie = tags["ModelTiepointTag"].value
            dlon = float(scale[0])
            dlat = float(scale[1])
            lon0 = float(tie[3]) - float(tie[0]) * dlon
            lat0 = float(tie[4]) + float(tie[1]) * dlat
            return arr, lon0, lat0, dlon, dlat


def _parse_yyyymmdd_utc(s: str) -> int:
    return int(datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp())


def _parse_orbit_from_frame(frame_id: str) -> tuple[int, str]:
    m = re.match(r"^(\d{3})([AD])_", frame_id)
    if not m:
        return 0, "UNKNOWN"
    return int(m.group(1)), ("ASCENDING" if m.group(2) == "A" else "DESCENDING")


def _robust_huber_velocity(
    dt_yr: np.ndarray,
    d_mm: np.ndarray,
    weights: np.ndarray,
    n_iter: int = 5,
    delta_mm: float = 18.0,
) -> tuple[float, float]:
    """Coherence-weighted IRLS Huber zero-intercept velocity (mm/yr) and sigma (mm/yr)."""
    w = np.asarray(weights, dtype=np.float64).copy()
    dt = np.asarray(dt_yr, dtype=np.float64)
    y = np.asarray(d_mm, dtype=np.float64)
    denom = float(np.sum(w * dt * dt))
    if denom <= 1e-12:
        return 0.0, 25.0
    v = float(np.sum(w * dt * y) / denom)
    for _ in range(n_iter):
        resid = y - v * dt
        abs_r = np.abs(resid)
        huber = np.where(abs_r <= delta_mm, 1.0, delta_mm / np.maximum(abs_r, 1e-9))
        w_eff = w * huber
        denom = float(np.sum(w_eff * dt * dt))
        if denom <= 1e-12:
            break
        v = float(np.sum(w_eff * dt * y) / denom)

    resid = y - v * dt
    # Weighted RMS residual propagated to velocity standard error
    w_sum = float(np.sum(w))
    dof = max(1.0, float(dt.size) - 1.0)
    sigma_d_sq = float(np.sum(w * resid * resid) / max(1e-12, w_sum)) * (float(dt.size) / dof)
    var_v = sigma_d_sq / max(1e-12, float(np.sum(w * dt * dt)) / max(1e-12, w_sum) * float(dt.size))
    sigma_v = float(max(1.5, math.sqrt(max(0.0, var_v))))
    return float(v), sigma_v


def solve_sbas_cumulative_los(
    t_start_utc: np.ndarray,
    t_end_utc: np.ndarray,
    d_los_m: np.ndarray,
    sigma_m: np.ndarray | None = None,
    reg_weight: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert pairwise LOS interferograms [t1, t2] -> cumulative LOS displacement u(t_k) (m).

    Anchors u(t_0) = 0 and solves weighted damped least-squares strictly over the
    supplied interferograms (no future pairs if caller slices t_end_utc <= cutoff_utc).
    Returns `(epochs_utc, u_los_m, sigma_u_m)` strictly sorted by epoch.
    """
    t1 = np.asarray(t_start_utc, dtype=np.int64).ravel()
    t2 = np.asarray(t_end_utc, dtype=np.int64).ravel()
    d = np.asarray(d_los_m, dtype=np.float64).ravel()
    if t1.size == 0 or not (t1.size == t2.size == d.size):
        raise ValueError("Interferogram arrays must be non-empty 1D arrays of matching length.")
    if np.any(t2 <= t1):
        raise ValueError("Every interferogram must satisfy t_end_utc > t_start_utc.")

    if sigma_m is None:
        sig = np.full_like(d, 0.012, dtype=np.float64)
    else:
        sig = np.clip(np.asarray(sigma_m, dtype=np.float64).ravel(), 1e-4, 1.0)

    epochs = np.unique(np.concatenate([t1, t2]))
    n_ep = int(epochs.size)
    if n_ep < 2:
        raise ValueError("Need at least 2 distinct acquisition epochs for SBAS inversion.")

    ep_idx = {int(e): i for i, e in enumerate(epochs)}
    m = int(t1.size)
    n_unknown = n_ep - 1  # u[0] = 0 fixed

    A = np.zeros((m, n_unknown), dtype=np.float64)
    for k in range(m):
        i1 = ep_idx[int(t1[k])]
        i2 = ep_idx[int(t2[k])]
        if i1 > 0:
            A[k, i1 - 1] = -1.0
        if i2 > 0:
            A[k, i2 - 1] = 1.0

    inv_sig = 1.0 / sig
    Aw = A * inv_sig[:, None]
    dw = d * inv_sig

    # Regularize second temporal derivative (velocity smoothness) so disconnected
    # sub-components bridge smoothly without distorting well-constrained velocities
    dt_yr = np.diff(epochs.astype(np.float64)) / _SECONDS_PER_YEAR
    dt_yr = np.maximum(dt_yr, 1.0 / 365.25)

    reg_rows: list[np.ndarray] = []
    if n_unknown >= 2:
        for k in range(n_unknown - 1):
            row = np.zeros(n_unknown, dtype=np.float64)
            # (u_{k+2} - u_{k+1})/dt_{k+1} - (u_{k+1} - u_k)/dt_k = 0
            if k > 0:
                row[k - 1] = 1.0 / dt_yr[k]
            row[k] = -(1.0 / dt_yr[k] + 1.0 / dt_yr[k + 1])
            row[k + 1] = 1.0 / dt_yr[k + 1]
            reg_rows.append(row)

    # Small ridge on first differences for numerical rank guarantee
    ridge = np.eye(n_unknown, dtype=np.float64) * (1e-4 / max(1.0, float(n_unknown)))
    ata = Aw.T @ Aw + ridge
    if reg_rows:
        R = np.vstack(reg_rows)
        ata = ata + (reg_weight * 100.0) * (R.T @ R)
    atb = Aw.T @ dw

    u_free = np.linalg.solve(ata, atb)
    u_full = np.concatenate([[0.0], u_free])

    # Formal posterior standard error
    resid = A @ u_free - d
    dof = max(1.0, float(m - n_unknown))
    chi2_red = max(1.0, float(np.sum((resid / sig) ** 2)) / dof)
    cov = np.linalg.inv(ata) * chi2_red
    sig_free = np.sqrt(np.clip(np.diag(cov), 1e-8, 1.0))
    sig_full = np.concatenate([[float(np.min(sig))], sig_free])

    return epochs.astype(np.int64), u_full.astype(np.float64), sig_full.astype(np.float64)


def load_licsar_frame_observations(
    frame_dir: Path,
    basin_id: str,
    *,
    min_coherence: float = 0.25,
    ref_min_coherence: float = 0.35,
    min_valid_ifgs_per_pixel: int = 8,
    max_velocity_nodes: int = 1600,
    max_ifg_series_nodes: int = 180,
) -> pd.DataFrame:
    """Ingest a cached COMET-LiCSAR frame directory into canonical ungridded EarthObservation rows.

    Returns a DataFrame matching the exact curated Parquet schema with
    `modality = "INSAR_LOS"` and `provenance_class = "CALIBRATED_RETRIEVAL"`.
    """
    frame_dir = Path(frame_dir)
    frame_id = frame_dir.name
    meta_dir = frame_dir / "metadata"
    ifg_dir = frame_dir / "interferograms"

    e_path = meta_dir / f"{frame_id}.geo.E.tif"
    n_path = meta_dir / f"{frame_id}.geo.N.tif"
    u_path = meta_dir / f"{frame_id}.geo.U.tif"
    h_path = meta_dir / f"{frame_id}.geo.hgt.tif"
    for req_p in (e_path, n_path, u_path, h_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required LiCSAR metadata GeoTIFF: {req_p}")

    E_arr, lon0, lat0, dlon, dlat = _read_geotiff_with_geo(e_path)
    N_arr, *_ = _read_geotiff_with_geo(n_path)
    U_arr, *_ = _read_geotiff_with_geo(u_path)
    hgt_arr, *_ = _read_geotiff_with_geo(h_path)

    E = E_arr.astype(np.float64)
    N = N_arr.astype(np.float64)
    U = U_arr.astype(np.float64)
    hgt = hgt_arr.astype(np.float64)
    ny, nx = E.shape

    enu_norm = np.sqrt(E * E + N * N + U * U)
    enu_ok = np.isfinite(enu_norm) & (enu_norm > 0.9) & (enu_norm < 1.1) & np.isfinite(hgt) & (hgt > 0.0)
    if int(enu_ok.sum()) < 100:
        raise ValueError(f"LiCSAR frame {frame_id} has fewer than 100 valid ENU pixels.")

    # Natural upland bedrock collar ([q70, q95] of valid swath elevation) — zero GNSS circularity
    valid_hgt = hgt[enu_ok]
    h_lo, h_hi = float(np.percentile(valid_hgt, 70.0)), float(np.percentile(valid_hgt, 95.0))
    if h_hi <= h_lo + 10.0:
        h_lo, h_hi = float(np.percentile(valid_hgt, 60.0)), float(np.percentile(valid_hgt, 98.0))
    bedrock_mask = enu_ok & (hgt >= h_lo) & (hgt <= h_hi)

    # Normalized coordinates for per-interferogram bedrock-collar 2D orbital + tropospheric ramp removal
    yy_norm = np.linspace(-1.0, 1.0, ny, dtype=np.float64)[:, None] * np.ones((1, nx), dtype=np.float64)
    xx_norm = np.ones((ny, 1), dtype=np.float64) * np.linspace(-1.0, 1.0, nx, dtype=np.float64)[None, :]
    hh_norm = (hgt - float(np.median(valid_hgt))) / max(100.0, float(np.std(valid_hgt)))

    # Universal out-of-sample leverage guard (ZERO GNSS circularity):
    # If the upland bedrock collar sits on only one side of a foreland basin (e.g. Apennine
    # or Sierra Nevada mountain front), extrapolating unconstrained 2D spatial slopes (x, y)
    # 100+ km across the flat alluvial plain amplifies atmospheric noise. Check p95 leverage
    # x^T (X_ref^T X_ref / n)^(-1) x; fall back to pure bedrock-collar median when p95 > 40.
    bm_y, bm_x = np.where(bedrock_mask)
    collar_plane_well_conditioned = False
    if bm_y.size >= 200:
        bstep = max(1, bm_y.size // 4000)
        X_bm = np.column_stack(
            [
                np.ones(bm_y[::bstep].size, dtype=np.float64),
                xx_norm[bm_y[::bstep], bm_x[::bstep]],
                yy_norm[bm_y[::bstep], bm_x[::bstep]],
                hh_norm[bm_y[::bstep], bm_x[::bstep]],
            ]
        )
        cov_inv = np.linalg.pinv((X_bm.T @ X_bm) / float(X_bm.shape[0]))
        ay, ax = np.where(enu_ok)
        astep = max(1, ay.size // 4000)
        X_all = np.column_stack(
            [
                np.ones(ay[::astep].size, dtype=np.float64),
                xx_norm[ay[::astep], ax[::astep]],
                yy_norm[ay[::astep], ax[::astep]],
                hh_norm[ay[::astep], ax[::astep]],
            ]
        )
        p95_lev = float(np.percentile(np.einsum("ij,jk,ik->i", X_all, cov_inv, X_all), 95.0))
        collar_plane_well_conditioned = p95_lev <= 40.0

    unw_paths = sorted(ifg_dir.glob("*.geo.unw.tif"))
    if not unw_paths:
        raise FileNotFoundError(f"No unwrapped interferograms (*.geo.unw.tif) found in {ifg_dir}")

    track_num, orbit_dir = _parse_orbit_from_frame(frame_id)

    # Choose uniform spatial stride targeting <= max_velocity_nodes valid pixels
    valid_area_ratio = float(enu_ok.mean())
    eff_stride = max(2, int(math.ceil(math.sqrt(max(1.0, (ny * nx * valid_area_ratio) / max(1, max_velocity_nodes))))))
    cand_rows = np.arange(eff_stride // 2, ny, eff_stride)
    cand_cols = np.arange(eff_stride // 2, nx, eff_stride)

    vel_nodes: list[tuple[int, int]] = []
    for r in cand_rows:
        for c in cand_cols:
            if enu_ok[r, c]:
                vel_nodes.append((int(r), int(c)))

    if not vel_nodes:
        raise ValueError(f"No valid ENU sample nodes found in LiCSAR frame {frame_id}.")

    # Coarse subset of velocity nodes for native pairwise interferogram series
    ts_step = max(1, int(math.ceil(len(vel_nodes) / max(1, max_ifg_series_nodes))))
    ts_node_indices = list(range(0, len(vel_nodes), ts_step))

    n_nodes = len(vel_nodes)
    pair_meta: list[dict[str, Any]] = []
    node_d_los_m_list: list[np.ndarray] = []
    node_coh_list: list[np.ndarray] = []

    half_patch = max(1, min(2, eff_stride // 3))

    for unw_p in unw_paths:
        m = _PAIR_RE.match(unw_p.name)
        if not m:
            continue
        d1_s, d2_s = m.group(1), m.group(2)
        t1_utc = _parse_yyyymmdd_utc(d1_s)
        t2_utc = _parse_yyyymmdd_utc(d2_s)
        if t2_utc <= t1_utc:
            continue

        unw_raw, u_lon0, u_lat0, u_dlon, u_dlat = _read_geotiff_with_geo(unw_p)
        if abs(u_dlon - dlon) > 1e-6 or abs(u_dlat - dlat) > 1e-6:
            continue
        dr = int(round((lat0 - u_lat0) / dlat))
        dc = int(round((u_lon0 - lon0) / dlon))
        unw = np.full((ny, nx), np.nan, dtype=np.float64)
        uh, uw = unw_raw.shape
        r_dst0, r_src0 = max(0, dr), max(0, -dr)
        c_dst0, c_src0 = max(0, dc), max(0, -dc)
        r_len = min(ny - r_dst0, uh - r_src0)
        c_len = min(nx - c_dst0, uw - c_src0)
        if r_len <= 10 or c_len <= 10:
            continue
        unw[r_dst0 : r_dst0 + r_len, c_dst0 : c_dst0 + c_len] = unw_raw[
            r_src0 : r_src0 + r_len, c_src0 : c_src0 + c_len
        ].astype(np.float64)
        unw[(~np.isfinite(unw)) | (unw == 0.0)] = np.nan

        cc_p = unw_p.with_name(f"{d1_s}_{d2_s}.geo.cc.tif")
        if cc_p.exists():
            cc_raw, c_lon0, c_lat0, *_ = _read_geotiff_with_geo(cc_p)
            cc = np.zeros((ny, nx), dtype=np.float64)
            cdr = int(round((lat0 - c_lat0) / dlat))
            cdc = int(round((c_lon0 - lon0) / dlon))
            ch, cw = cc_raw.shape
            cr_d0, cr_s0 = max(0, cdr), max(0, -cdr)
            cc_d0, cc_s0 = max(0, cdc), max(0, -cdc)
            cr_len = min(ny - cr_d0, ch - cr_s0)
            cc_len = min(nx - cc_d0, cw - cc_s0)
            if cr_len > 0 and cc_len > 0:
                cc[cr_d0 : cr_d0 + cr_len, cc_d0 : cc_d0 + cc_len] = (
                    cc_raw[cr_s0 : cr_s0 + cr_len, cc_s0 : cc_s0 + cc_len].astype(np.float64) / 255.0
                )
        else:
            cc = np.where(np.isfinite(unw), 0.5, 0.0)

        ref_ok = bedrock_mask & np.isfinite(unw) & (cc >= ref_min_coherence)
        if int(ref_ok.sum()) < 150:
            ref_ok = bedrock_mask & np.isfinite(unw) & (cc >= min_coherence)
        if int(ref_ok.sum()) < 50:
            continue

        # Robust IRLS 2D orbital + stratified-tropospheric elevation ramp fitted STRICTLY
        # on the upland bedrock collar (ZERO GNSS inputs!), gated by out-of-sample leverage.
        ry, rx = np.where(ref_ok)
        if collar_plane_well_conditioned and ry.size >= 200:
            rstep = max(1, ry.size // 4000)
            ry_s, rx_s = ry[::rstep], rx[::rstep]
            X_ref = np.column_stack(
                [np.ones(ry_s.size, dtype=np.float64), xx_norm[ry_s, rx_s], yy_norm[ry_s, rx_s], hh_norm[ry_s, rx_s]]
            )
            y_ref = unw[ry_s, rx_s]
            w_ref = np.clip(cc[ry_s, rx_s], 0.2, 1.0) ** 2
            w_sq = np.sqrt(w_ref)
            beta = np.linalg.lstsq(X_ref * w_sq[:, None], y_ref * w_sq, rcond=None)[0]
            for _ in range(3):
                res = y_ref - X_ref @ beta
                mad = max(0.2, 1.4826 * float(np.median(np.abs(res))))
                hw = np.where(np.abs(res) <= 2.5 * mad, 1.0, (2.5 * mad) / np.maximum(np.abs(res), 1e-6))
                we = np.sqrt(w_ref * hw)
                beta = np.linalg.lstsq(X_ref * we[:, None], y_ref * we, rcond=None)[0]
            phi_ramp = beta[0] + beta[1] * xx_norm + beta[2] * yy_norm + beta[3] * hh_norm
        else:
            # One-sided mountain front (p95 leverage > 40): avoid extrapolating x/y slopes
            # across the flat foreland plain; anchor directly to the bedrock collar median.
            phi_ramp = float(np.median(unw[ref_ok]))

        # Sign convention verified empirically against real Tule & Konya GNSS:
        # d_los_m = -(lambda / 4*pi) * (phi_unw - phi_ramp)  (negative = subsidence)
        d_los_grid = -(SENTINEL1_WAVELENGTH_M / (4.0 * math.pi)) * (unw - phi_ramp)

        file_sha = hashlib.sha256(unw_p.read_bytes()).hexdigest()
        d_vec = np.full(n_nodes, np.nan, dtype=np.float64)
        c_vec = np.zeros(n_nodes, dtype=np.float64)

        for idx, (r, c) in enumerate(vel_nodes):
            r0, r1 = max(0, r - half_patch), min(ny, r + half_patch + 1)
            c0, c1 = max(0, c - half_patch), min(nx, c + half_patch + 1)
            dp = d_los_grid[r0:r1, c0:c1]
            cp = cc[r0:r1, c0:c1]
            ok = np.isfinite(dp) & (cp >= min_coherence)
            if int(ok.sum()) >= 2:
                d_vec[idx] = float(np.median(dp[ok]))
                c_vec[idx] = float(np.median(cp[ok]))

        if int(np.isfinite(d_vec).sum()) < max(10, int(0.1 * n_nodes)):
            continue

        pair_meta.append(
            {
                "pair": f"{d1_s}_{d2_s}",
                "t_start_utc": t1_utc,
                "t_end_utc": t2_utc,
                "dt_yr": (t2_utc - t1_utc) / _SECONDS_PER_YEAR,
                "sha256": file_sha,
            }
        )
        node_d_los_m_list.append(d_vec)
        node_coh_list.append(c_vec)

    if len(pair_meta) < min_valid_ifgs_per_pixel:
        raise ValueError(
            f"LiCSAR frame {frame_id} has only {len(pair_meta)} usable interferograms "
            f"(minimum required: {min_valid_ifgs_per_pixel})."
        )

    D_mat = np.vstack(node_d_los_m_list)  # (n_pairs, n_nodes), meters
    C_mat = np.vstack(node_coh_list)      # (n_pairs, n_nodes), [0, 1]
    dt_yr_arr = np.array([p["dt_yr"] for p in pair_meta], dtype=np.float64)
    t_first_utc = min(p["t_start_utc"] for p in pair_meta)
    t_last_utc = max(p["t_end_utc"] for p in pair_meta)

    # Frame-level combined SHA-256 over constituent interferogram digests
    frame_sha = hashlib.sha256(
        "|".join(p["sha256"] for p in pair_meta).encode("utf-8")
    ).hexdigest()

    out_rows: list[dict[str, Any]] = []
    ts_node_set = set(ts_node_indices)

    # Universal cumulative interferometric baseline guard (ZERO GNSS inputs):
    # Under one-sided collar-median referencing, short-baseline winter-only farmland pixels
    # (<2.5 yr cumulative baseline) amplify seasonal tropospheric screens into +/-100 mm/yr
    # bias; well-conditioned closed-rim collars use a lighter 0.75 yr floor preserving arid sites.
    valid_mat = np.isfinite(D_mat) & (C_mat >= min_coherence)
    n_valid_per_node = np.sum(valid_mat, axis=0)
    sum_dt_per_node = valid_mat.T @ dt_yr_arr
    total_stack_dt = float(np.sum(dt_yr_arr))
    min_cum_dt_yr = 2.5 if (not collar_plane_well_conditioned and total_stack_dt >= 6.0) else 0.75
    if int(np.sum((n_valid_per_node >= int(min_valid_ifgs_per_pixel)) & (sum_dt_per_node >= min_cum_dt_yr))) < 40:
        min_cum_dt_yr = 0.0

    for idx, (r, c) in enumerate(vel_nodes):
        col_d = D_mat[:, idx]
        col_c = C_mat[:, idx]
        valid = valid_mat[:, idx]
        n_valid = int(n_valid_per_node[idx])
        if n_valid < min_valid_ifgs_per_pixel:
            continue
        if float(sum_dt_per_node[idx]) < min_cum_dt_yr:
            continue

        lat = float(lat0 - r * dlat)
        lon = float(lon0 + c * dlon)
        nrm = float(enu_norm[r, c])
        look_vec = [round(float(E[r, c] / nrm), 6), round(float(N[r, c] / nrm), 6), round(float(U[r, c] / nrm), 6)]
        mean_coh = float(np.mean(col_c[valid]))
        elev_m = float(hgt[r, c])

        # Robust IRLS Huber coherence-weighted LOS velocity (mm/yr)
        w_coh = np.clip(col_c[valid], 0.2, 1.0) ** 2
        v_los_mm_yr, sigma_v_mm_yr = _robust_huber_velocity(
            dt_yr_arr[valid],
            col_d[valid] * 1000.0,
            w_coh,
        )

        pixel_id = f"{frame_id}_r{r:04d}_c{c:04d}"
        vel_meta = {
            "product": "COMET_LiCSAR_IW",
            "frame_id": frame_id,
            "track": track_num,
            "orbit_direction": orbit_dir,
            "look_vec": look_vec,
            "coherence": round(mean_coh, 4),
            "elevation_m": round(elev_m, 1),
            "n_ifgs": n_valid,
            "ref_collar_m": [round(h_lo, 1), round(h_hi, 1)],
        }
        out_rows.append(
            {
                "obs_id": f"insar_vel_{basin_id}_{pixel_id}",
                "basin_id": basin_id,
                "station_id": pixel_id,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "z_top_m": None,
                "z_bot_m": None,
                "t_start_utc": int(t_first_utc),
                "t_end_utc": int(t_last_utc),
                "modality": ObservationModality.INSAR_LOS.value,
                "value": float(round(v_los_mm_yr, 4)),
                "unit": "mm_per_yr",
                "sigma_obs": float(round(sigma_v_mm_yr, 4)),
                "operator_id": "comet_licsar_los_velocity",
                "operator_meta_json": json.dumps(vel_meta, separators=(",", ":")),
                "provenance_class": ProvenanceClass.CALIBRATED_RETRIEVAL.value,
                "raw_source_sha256": frame_sha,
            }
        )

        # Also emit native pairwise interferograms on the coarser time-series grid
        # so downstream SBAS / causal assimilation filters strictly on t_end_utc <= cutoff_utc
        if idx in ts_node_set:
            for p_idx, pm in enumerate(pair_meta):
                if not valid[p_idx]:
                    continue
                coh_val = float(col_c[p_idx])
                # Coherence-scaled phase uncertainty (m): ~6 mm at coh=0.8, ~18 mm at coh=0.3
                sigma_disp_m = float(max(0.005, 0.005 / max(0.15, coh_val)))
                ifg_meta = {
                    "product": "COMET_LiCSAR_IW",
                    "frame_id": frame_id,
                    "track": track_num,
                    "orbit_direction": orbit_dir,
                    "pair": pm["pair"],
                    "look_vec": look_vec,
                    "coherence": round(coh_val, 4),
                    "elevation_m": round(elev_m, 1),
                }
                out_rows.append(
                    {
                        "obs_id": f"insar_ifg_{basin_id}_{pixel_id}_{pm['pair']}",
                        "basin_id": basin_id,
                        "station_id": pixel_id,
                        "lat": round(lat, 6),
                        "lon": round(lon, 6),
                        "z_top_m": None,
                        "z_bot_m": None,
                        "t_start_utc": int(pm["t_start_utc"]),
                        "t_end_utc": int(pm["t_end_utc"]),
                        "modality": ObservationModality.INSAR_LOS.value,
                        "value": float(round(float(col_d[p_idx]), 6)),
                        "unit": "m",
                        "sigma_obs": float(round(sigma_disp_m, 6)),
                        "operator_id": "comet_licsar_ifg_los_disp",
                        "operator_meta_json": json.dumps(ifg_meta, separators=(",", ":")),
                        "provenance_class": ProvenanceClass.CALIBRATED_RETRIEVAL.value,
                        "raw_source_sha256": pm["sha256"],
                    }
                )

    return pd.DataFrame(out_rows)


def sample_validate_insar_rows(df: pd.DataFrame, max_rows: int = 30) -> int:
    """Validate a deterministic stride sample through strict Pydantic EarthObservation + look_vec norm."""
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
        if row.modality == ObservationModality.INSAR_LOS.value:
            lv = meta.get("look_vec")
            if not isinstance(lv, list) or len(lv) != 3:
                raise ValueError(f"INSAR_LOS row {row.obs_id} missing 3-element look_vec in operator_meta.")
            norm = float(np.linalg.norm(np.asarray(lv, dtype=np.float64)))
            if abs(norm - 1.0) >= 1e-4:
                raise ValueError(f"INSAR_LOS row {row.obs_id} look_vec not unit norm: {norm:.6f}")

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
