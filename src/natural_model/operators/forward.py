"""Forward observation operators and ungridded multimodal alignment.

Implements native-resolution observation operators (NGI Principles 1 & 2):
  - Transmissivity-weighted multi-layer well screen head integration
  - InSAR line-of-sight (LOS) 3D displacement projection
  - Basin-scale GRACE-FO averaging kernel (structurally blocking parcel downscaling)
  - Ungridded temporal alignment of irregular well head and GNSS vertical series
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from natural_model.contracts import InSARGNSSAlignmentReport, InSARGradientEstimate

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_YEAR = 365.25 * _SECONDS_PER_DAY
_MIN_GRACE_BASIN_AREA_KM2 = 500.0
_REQUIRED_OBS_COLUMNS = frozenset(
    {"provenance_class", "modality", "station_id", "t_start_utc", "value", "sigma_obs"}
)


def screen_weighted_head(
    h_layers: np.ndarray,
    k_layers: np.ndarray,
    layer_z_top: np.ndarray,
    layer_z_bot: np.ndarray,
    screen_top: float,
    screen_bot: float,
) -> float:
    """Compute exact transmissivity-weighted head across a well screen interval.

    The observed composite hydraulic head in a well screened over
    ``[screen_bot, screen_top]`` is the transmissivity-weighted vertical average:

        h_obs = sum_i (K_i * overlap_i * h_i) / sum_i (K_i * overlap_i)

    where ``overlap_i = max(0, min(layer_z_top_i, screen_top) - max(layer_z_bot_i, screen_bot))``.

    Raises
    ------
    ValueError
        If array shapes mismatch, any conductivity is non-positive, intervals are
        inverted, values are non-finite, or the screen has zero overlap with all layers.
    """
    h = np.asarray(h_layers, dtype=np.float64)
    k = np.asarray(k_layers, dtype=np.float64)
    z_top = np.asarray(layer_z_top, dtype=np.float64)
    z_bot = np.asarray(layer_z_bot, dtype=np.float64)

    if h.ndim != 1 or h.size == 0:
        raise ValueError("h_layers must be a non-empty 1D array.")
    if not (h.shape == k.shape == z_top.shape == z_bot.shape):
        raise ValueError(
            "h_layers, k_layers, layer_z_top, and layer_z_bot must have identical 1D shapes."
        )
    if not (
        np.all(np.isfinite(h))
        and np.all(np.isfinite(k))
        and np.all(np.isfinite(z_top))
        and np.all(np.isfinite(z_bot))
    ):
        raise ValueError("All layer arrays must contain finite values.")

    s_top = float(screen_top)
    s_bot = float(screen_bot)
    if not (np.isfinite(s_top) and np.isfinite(s_bot)):
        raise ValueError("screen_top and screen_bot must be finite.")
    if s_top <= s_bot:
        raise ValueError(f"screen_top ({s_top}) must be strictly greater than screen_bot ({s_bot}).")
    if np.any(z_top <= z_bot):
        raise ValueError("Every layer must satisfy layer_z_top > layer_z_bot.")
    if np.any(k <= 0.0):
        raise ValueError("All hydraulic conductivities k_layers must be strictly positive.")

    overlap = np.maximum(0.0, np.minimum(z_top, s_top) - np.maximum(z_bot, s_bot))
    if float(np.sum(overlap)) <= 0.0:
        raise ValueError(
            f"Well screen [{s_bot}, {s_top}] has zero overlap with aquifer layers."
        )

    transmissivity = k * overlap
    t_total = float(np.sum(transmissivity))
    if t_total <= 0.0:
        raise ValueError("Total overlapping transmissivity must be strictly positive.")

    return float(np.dot(transmissivity, h) / t_total)


def insar_los_project(
    u_e: np.ndarray,
    u_n: np.ndarray,
    u_z: np.ndarray,
    look_vec: tuple[float, float, float],
) -> np.ndarray:
    """Project 3D surface displacement (East, North, Up) onto an InSAR LOS unit vector.

    Validates ``abs(||e_LOS|| - 1) < 1e-4`` and returns ``e_LOS^T u``.
    """
    e = np.asarray(look_vec, dtype=np.float64)
    if e.shape != (3,) or not np.all(np.isfinite(e)):
        raise ValueError("look_vec must be a finite 3-element (e_E, e_N, e_Z) vector.")

    norm = float(np.linalg.norm(e))
    if abs(norm - 1.0) >= 1e-4:
        raise ValueError(
            f"look_vec must be a unit vector with |norm - 1| < 1e-4; got norm={norm:.6f}."
        )

    ue = np.asarray(u_e, dtype=np.float64)
    un = np.asarray(u_n, dtype=np.float64)
    uz = np.asarray(u_z, dtype=np.float64)
    if not (ue.shape == un.shape == uz.shape):
        raise ValueError(
            f"Displacement arrays must have matching shapes; got {ue.shape}, {un.shape}, {uz.shape}."
        )

    return np.asarray(e[0] * ue + e[1] * un + e[2] * uz, dtype=np.float64)


def grace_basin_kernel(
    delta_s_cells: np.ndarray,
    cell_areas_m2: np.ndarray,
    kernel_weights: np.ndarray,
    min_basin_area_km2: float = 500.0,
) -> float:
    """Compute basin-scale kernel-weighted equivalent water height (GRACE-FO operator).

    Structurally blocks parcel-scale GRACE downscaling by enforcing:
      1. Hard floor ``min_basin_area_km2 >= 500.0`` km^2 (callers cannot weaken the guard).
      2. Total domain area and positively weighted support area are at least
         ``min_basin_area_km2``.
      3. Kish effective support area
         ``A_eff = (sum(w_i * a_i))^2 / sum(w_i^2 * a_i)`` (over ``w_i > 0``)
         is at least ``min_basin_area_km2``, preventing concentrated-weight parcel
         downscaling loopholes.
    """
    ds = np.asarray(delta_s_cells, dtype=np.float64)
    areas = np.asarray(cell_areas_m2, dtype=np.float64)
    weights = np.asarray(kernel_weights, dtype=np.float64)

    if ds.ndim != 1 or ds.size == 0:
        raise ValueError("delta_s_cells must be a non-empty 1D array.")
    if not (ds.shape == areas.shape == weights.shape):
        raise ValueError(
            "delta_s_cells, cell_areas_m2, and kernel_weights must have identical 1D shapes."
        )
    if not (np.all(np.isfinite(ds)) and np.all(np.isfinite(areas)) and np.all(np.isfinite(weights))):
        raise ValueError("All GRACE kernel inputs must be finite.")
    if np.any(areas <= 0.0):
        raise ValueError("All cell_areas_m2 must be strictly positive.")
    if np.any(weights < 0.0):
        raise ValueError("All kernel_weights must be non-negative.")

    min_area = float(min_basin_area_km2)
    if not np.isfinite(min_area) or min_area < _MIN_GRACE_BASIN_AREA_KM2:
        raise ValueError(
            f"min_basin_area_km2 must be finite and >= {_MIN_GRACE_BASIN_AREA_KM2:.1f} km^2; "
            f"got {min_basin_area_km2!r}. Basin-scale guard cannot be weakened."
        )

    total_area_km2 = float(np.sum(areas)) / 1e6
    if total_area_km2 < min_area:
        raise ValueError(
            f"GRACE basin area {total_area_km2:.2f} km^2 is below min_basin_area_km2="
            f"{min_area:.2f} km^2; parcel-scale GRACE downscaling is structurally forbidden."
        )

    pos_mask = weights > 0.0
    support_area_km2 = float(np.sum(areas[pos_mask])) / 1e6
    if support_area_km2 < min_area:
        raise ValueError(
            f"GRACE active kernel support area {support_area_km2:.2f} km^2 is below "
            f"min_basin_area_km2={min_area:.2f} km^2; parcel-scale GRACE downscaling is forbidden."
        )

    w_pos = weights[pos_mask]
    a_pos = areas[pos_mask]
    # Scale positive weights by max weight to avoid overflow/underflow in w^2 while
    # preserving the exact Kish effective support area ratio.
    w_max = float(np.max(w_pos))
    w_scaled = w_pos / w_max
    wa = w_scaled * a_pos
    wa_sum = float(np.sum(wa))
    w2a_sum = float(np.sum((w_scaled ** 2) * a_pos))
    if wa_sum <= 0.0 or w2a_sum <= 0.0:
        raise ValueError("Sum of kernel_weights * cell_areas_m2 must be strictly positive.")

    a_eff_m2 = (wa_sum ** 2) / w2a_sum
    a_eff_km2 = a_eff_m2 / 1e6
    if a_eff_km2 < min_area:
        raise ValueError(
            f"GRACE Kish effective support area {a_eff_km2:.2f} km^2 is below "
            f"min_basin_area_km2={min_area:.2f} km^2; parcel-scale GRACE downscaling is forbidden."
        )

    return float(np.dot(wa, ds[pos_mask]) / wa_sum)


def _deduplicate_time_series(
    times_sec: np.ndarray,
    values: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort strictly ascending in time and combine exact-timestamp duplicates.

    When multiple raw records share an identical timestamp (e.g. overlapping USGS
    parameter series), combine values via inverse-variance weighting so the output
    timestamps are strictly increasing (required by ODE/PDE time steppers).
    """
    order = np.argsort(times_sec, kind="mergesort")
    t_sorted = times_sec[order]
    v_sorted = values[order]
    s_sorted = sigmas[order]

    unique_t, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    if unique_t.size == t_sorted.size:
        return t_sorted, v_sorted, s_sorted

    v_out = np.empty(unique_t.size, dtype=np.float64)
    s_out = np.empty(unique_t.size, dtype=np.float64)
    for idx, (start, count) in enumerate(zip(first_idx, counts)):
        if count == 1:
            v_out[idx] = v_sorted[start]
            s_out[idx] = s_sorted[start]
        else:
            sl = slice(start, start + count)
            inv_var = 1.0 / (s_sorted[sl] ** 2)
            inv_var_sum = float(np.sum(inv_var))
            v_out[idx] = float(np.dot(inv_var, v_sorted[sl]) / inv_var_sum)
            s_out[idx] = float(1.0 / np.sqrt(inv_var_sum))

    return unique_t, v_out, s_out


def _align_partition(
    t_w: np.ndarray,
    h_w: np.ndarray,
    t_g: np.ndarray,
    u_g: np.ndarray,
    s_g: np.ndarray,
    max_gap_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate GNSS onto well epochs strictly within a single time partition."""
    empty = np.empty(0, dtype=np.float64)
    if t_w.size == 0 or t_g.size == 0:
        return empty, empty.copy(), empty.copy(), empty.copy()

    in_span = (t_w >= t_g[0]) & (t_w <= t_g[-1])
    if not np.any(in_span):
        return empty, empty.copy(), empty.copy(), empty.copy()

    t_cand = t_w[in_span]
    h_cand = h_w[in_span]

    idx_right = np.searchsorted(t_g, t_cand, side="left")
    # Handle exact match at t_g[0] where idx_right == 0
    idx_left = np.maximum(idx_right - 1, 0)

    dt_left = np.abs(t_cand - t_g[idx_left])
    dt_right = np.abs(t_g[idx_right] - t_cand)
    nearest_gap = np.minimum(dt_left, dt_right)

    keep = nearest_gap <= max_gap_sec
    if not np.any(keep):
        return empty, empty.copy(), empty.copy(), empty.copy()

    times_seg = t_cand[keep].astype(np.float64, copy=True)
    h_seg = h_cand[keep].astype(np.float64, copy=True)
    u_seg = np.interp(times_seg, t_g, u_g).astype(np.float64)
    s_seg = np.interp(times_seg, t_g, s_g).astype(np.float64)
    return times_seg, h_seg, u_seg, s_seg


def align_ungridded_well_gnss(
    df_obs: pd.DataFrame,
    well_id: str,
    gnss_id: str,
    max_gap_days: float = 10.0,
    split_boundary_utc: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align irregular native-resolution WELL_HEAD and GNSS_3D observations in time.

    Enforces NGI Principle 1 by raising ``ValueError`` if ANY row in ``df_obs`` has
    ``provenance_class == "PHYSICS_SIMULATED"``. Performs zero spatial gridding:
    linearly interpolates GNSS vertical displacement onto well timestamps strictly
    within the GNSS observation span where the nearest GNSS epoch is within
    ``max_gap_days``.

    When ``split_boundary_utc`` is provided, both well and GNSS epochs are strictly
    partitioned into ``left (<= split_boundary_utc)`` and ``right (> split_boundary_utc)``
    and interpolated independently before concatenation so no post-boundary GNSS epoch
    can ever leak into a pre-boundary training label. Relative displacement
    ``u_gnss_rel_m`` is anchored strictly to the first valid pre-boundary epoch
    (``u_gnss_rel_m[0] == 0.0``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(times_sec, h_well_m, u_gnss_rel_m, sigma_u_m)`` strictly sorted in time,
        with ``u_gnss_rel_m[0] == 0.0``.
    """
    missing = _REQUIRED_OBS_COLUMNS.difference(df_obs.columns)
    if missing:
        raise ValueError(f"df_obs is missing required columns: {sorted(missing)}")

    # Strict provenance guardrail (NGI Principle 1): reject any PHYSICS_SIMULATED rows.
    prov_series = df_obs["provenance_class"].astype(str)
    if (prov_series == "PHYSICS_SIMULATED").any():
        bad_count = int((prov_series == "PHYSICS_SIMULATED").sum())
        raise ValueError(
            f"Provenance violation: found {bad_count} PHYSICS_SIMULATED row(s) in df_obs; "
            "simulated observations cannot enter real-world calibration alignment."
        )

    max_gap = float(max_gap_days)
    if not np.isfinite(max_gap) or max_gap < 0.0:
        raise ValueError("max_gap_days must be finite and non-negative.")
    max_gap_sec = max_gap * _SECONDS_PER_DAY

    boundary: float | None = None
    if split_boundary_utc is not None:
        boundary = float(split_boundary_utc)
        if not np.isfinite(boundary):
            raise ValueError("split_boundary_utc must be finite when provided.")

    modality_str = df_obs["modality"].astype(str)
    station_str = df_obs["station_id"].astype(str)

    well_df = df_obs[(modality_str == "WELL_HEAD") & (station_str == str(well_id))]
    gnss_df = df_obs[(modality_str == "GNSS_3D") & (station_str == str(gnss_id))]

    if well_df.empty:
        raise ValueError(f"No WELL_HEAD observations found for well_id={well_id!r}.")
    if gnss_df.empty:
        raise ValueError(f"No GNSS_3D observations found for gnss_id={gnss_id!r}.")

    t_w_raw = well_df["t_start_utc"].to_numpy(dtype=np.float64)
    h_w_raw = well_df["value"].to_numpy(dtype=np.float64)
    s_w_raw = well_df["sigma_obs"].to_numpy(dtype=np.float64)
    w_valid = np.isfinite(t_w_raw) & np.isfinite(h_w_raw) & np.isfinite(s_w_raw) & (s_w_raw > 0.0)

    t_g_raw = gnss_df["t_start_utc"].to_numpy(dtype=np.float64)
    u_g_raw = gnss_df["value"].to_numpy(dtype=np.float64)
    s_g_raw = gnss_df["sigma_obs"].to_numpy(dtype=np.float64)
    g_valid = np.isfinite(t_g_raw) & np.isfinite(u_g_raw) & np.isfinite(s_g_raw) & (s_g_raw > 0.0)

    if not np.any(w_valid) or not np.any(g_valid):
        raise ValueError("Insufficient finite well or GNSS observations after validity filtering.")

    t_w, h_w, _ = _deduplicate_time_series(t_w_raw[w_valid], h_w_raw[w_valid], s_w_raw[w_valid])
    t_g, u_g, s_g = _deduplicate_time_series(t_g_raw[g_valid], u_g_raw[g_valid], s_g_raw[g_valid])

    if t_g.size < 2:
        raise ValueError(f"GNSS station {gnss_id!r} requires at least 2 distinct epochs for interpolation.")

    if boundary is None:
        # Restrict strictly to GNSS time span (no temporal extrapolation) and enforce max_gap_sec.
        in_span = (t_w >= t_g[0]) & (t_w <= t_g[-1])
        if not np.any(in_span):
            raise ValueError(
                f"No temporal overlap between WELL_HEAD ({well_id!r}) and GNSS_3D ({gnss_id!r})."
            )

        times_sec, h_well_m, u_interp, sigma_u_m = _align_partition(
            t_w, h_w, t_g, u_g, s_g, max_gap_sec
        )
        if times_sec.size < 2:
            raise ValueError(
                f"Fewer than 2 aligned epochs found for well={well_id!r}, gnss={gnss_id!r} "
                f"within max_gap_days={max_gap_days}."
            )

        u_gnss_rel_m = u_interp - u_interp[0]
        u_gnss_rel_m[0] = 0.0
        return times_sec, h_well_m, u_gnss_rel_m, sigma_u_m

    # Strictly causal split alignment: interpolate left (<= boundary) and right (> boundary)
    # completely independently so no post-boundary GNSS epoch can bleed across the split.
    w_left_mask = t_w <= boundary
    w_right_mask = t_w > boundary
    g_left_mask = t_g <= boundary
    g_right_mask = t_g > boundary

    t_left, h_left, u_left, s_left = _align_partition(
        t_w[w_left_mask],
        h_w[w_left_mask],
        t_g[g_left_mask],
        u_g[g_left_mask],
        s_g[g_left_mask],
        max_gap_sec,
    )
    t_right, h_right, u_right, s_right = _align_partition(
        t_w[w_right_mask],
        h_w[w_right_mask],
        t_g[g_right_mask],
        u_g[g_right_mask],
        s_g[g_right_mask],
        max_gap_sec,
    )

    if t_left.size == 0:
        raise ValueError(
            f"No valid pre-boundary aligned epochs found for well={well_id!r}, "
            f"gnss={gnss_id!r} at split_boundary_utc={split_boundary_utc}; "
            "cannot anchor u_gnss_rel_m without a pre-boundary epoch."
        )

    times_sec = np.concatenate([t_left, t_right])
    h_well_m = np.concatenate([h_left, h_right])
    u_interp = np.concatenate([u_left, u_right])
    sigma_u_m = np.concatenate([s_left, s_right])

    if times_sec.size < 2:
        raise ValueError(
            f"Fewer than 2 aligned epochs found for well={well_id!r}, gnss={gnss_id!r} "
            f"within max_gap_days={max_gap_days} under split_boundary_utc={split_boundary_utc}."
        )

    # Anchor strictly to the first valid pre-boundary epoch
    u_anchor = float(u_left[0])
    u_gnss_rel_m = u_interp - u_anchor
    u_gnss_rel_m[0] = 0.0

    return times_sec, h_well_m, u_gnss_rel_m, sigma_u_m


def _parse_meta_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        return json.loads(raw)
    return {}


def _assert_no_simulated_rows(df: pd.DataFrame) -> None:
    if "provenance_class" not in df.columns:
        raise ValueError("Observation table missing mandatory 'provenance_class' column.")
    prov = df["provenance_class"].astype(str)
    if (prov == "PHYSICS_SIMULATED").any():
        bad = int((prov == "PHYSICS_SIMULATED").sum())
        raise ValueError(
            f"Provenance violation: found {bad} PHYSICS_SIMULATED row(s); "
            "simulated rows cannot enter real InSAR observation operators."
        )


def compute_local_insar_gradient(
    lat: float,
    lon: float,
    df_obs: pd.DataFrame,
    *,
    radius_km: float = 12.0,
    min_pixels: int = 6,
    frame_id: str | None = None,
) -> InSARGradientEstimate:
    """Compute parcel-scale InSAR velocity (mm/yr) and spatial differential shear gradient (mm/km/yr).

    Operates strictly on real `CALIBRATED_RETRIEVAL` InSAR velocity pixels (`INSAR_LOS` or
    `INSAR_VERTICAL`, unit `mm_per_yr`), using ZERO GNSS observations. Projects nearby pixels
    into local tangent-plane ENU km coordinates `(dx_km, dy_km)` and fits a weighted plane
    ``v(x, y) = v0 + g_E * x + g_N * y`` to obtain ``||grad v|| = sqrt(g_E^2 + g_N^2)``
    with formal covariance uncertainty propagation.
    """
    _assert_no_simulated_rows(df_obs)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("lat and lon must be finite.")
    if radius_km <= 0.0:
        raise ValueError("radius_km must be > 0.")

    mod_mask = df_obs["modality"].astype(str).isin(["INSAR_LOS", "INSAR_VERTICAL"])
    unit_mask = df_obs["unit"].astype(str) == "mm_per_yr"
    sub = df_obs[mod_mask & unit_mask].copy()
    if sub.empty:
        raise ValueError("No InSAR velocity rows (unit='mm_per_yr') available in observation table.")

    metas = [_parse_meta_json(m) for m in sub["operator_meta_json"]]
    sub["_frame_id"] = [str(m.get("frame_id", "unknown")) for m in metas]
    sub["_coherence"] = [float(m.get("coherence", 0.5)) for m in metas]

    if frame_id is not None:
        sub = sub[sub["_frame_id"] == frame_id]
        if sub.empty:
            raise ValueError(f"No InSAR velocity rows found for frame_id={frame_id!r}.")
    else:
        # Select the frame with the highest number of nearby pixels within 2 * radius_km
        cos_lat_all = max(1e-6, math.cos(math.radians(lat)))
        dx_all = (sub["lon"].to_numpy(dtype=np.float64) - lon) * 111.32 * cos_lat_all
        dy_all = (sub["lat"].to_numpy(dtype=np.float64) - lat) * 111.32
        dist_all = np.hypot(dx_all, dy_all)
        sub["_dist_km"] = dist_all
        near_counts = (
            sub[sub["_dist_km"] <= 2.0 * radius_km]
            .groupby("_frame_id")
            .size()
        )
        chosen_frame = (
            str(near_counts.idxmax())
            if not near_counts.empty
            else str(sub.groupby("_frame_id").size().idxmax())
        )
        sub = sub[sub["_frame_id"] == chosen_frame]

    chosen_frame_id = str(sub["_frame_id"].iloc[0])
    chosen_mod = str(sub["modality"].iloc[0])

    cos_lat = max(1e-6, math.cos(math.radians(lat)))
    dx_km = (sub["lon"].to_numpy(dtype=np.float64) - lon) * 111.32 * cos_lat
    dy_km = (sub["lat"].to_numpy(dtype=np.float64) - lat) * 111.32
    dist_km = np.hypot(dx_km, dy_km)

    eff_radius = float(radius_km)
    mask = dist_km <= eff_radius
    if int(mask.sum()) < min_pixels:
        eff_radius = float(radius_km) * 2.0
        mask = dist_km <= eff_radius
    if int(mask.sum()) < min_pixels:
        # Take nearest min_pixels only if within 35 km (never extrapolate across empty basins)
        order = np.argsort(dist_km)
        if order.size >= min_pixels and float(dist_km[order[min_pixels - 1]]) <= 35.0:
            sel_idx = order[:min_pixels]
            eff_radius = float(dist_km[sel_idx[-1]])
            mask = np.zeros(dist_km.size, dtype=bool)
            mask[sel_idx] = True
        else:
            raise ValueError(
                f"Insufficient InSAR velocity pixels near ({lat:.4f}, {lon:.4f}) "
                f"(found {int(mask.sum())} within {eff_radius:.1f} km; need >= {min_pixels})."
            )

    x = dx_km[mask]
    y = dy_km[mask]
    v = sub["value"].to_numpy(dtype=np.float64)[mask]
    sig = np.clip(sub["sigma_obs"].to_numpy(dtype=np.float64)[mask], 1.0, 100.0)
    coh = sub["_coherence"].to_numpy(dtype=np.float64)[mask]
    d = dist_km[mask]

    # Gaussian spatial localization + inverse-variance weights
    sigma_spatial = max(2.0, 0.55 * eff_radius)
    w_spatial = np.exp(-0.5 * (d / sigma_spatial) ** 2)
    w = w_spatial / (sig * sig)

    X = np.column_stack([np.ones_like(x), x, y])
    W_sqrt = np.sqrt(w)
    Xw = X * W_sqrt[:, None]
    vw = v * W_sqrt

    # Small Tikhonov stabilizer on gradient slopes to handle nearly collinear edge pixels
    xtx = Xw.T @ Xw + np.diag([1e-12, 1e-6, 1e-6])
    beta = np.linalg.solve(xtx, Xw.T @ vw)
    v0, g_e, g_n = float(beta[0]), float(beta[1]), float(beta[2])
    grad_mag = float(math.hypot(g_e, g_n))

    resid = v - (X @ beta)
    dof = max(1.0, float(x.size - 3))
    s2 = max(1.0, float(np.sum(w * resid * resid)) / dof)
    cov_beta = np.linalg.inv(xtx) * s2
    var_ge = max(0.0, float(cov_beta[1, 1]))
    var_gn = max(0.0, float(cov_beta[2, 2]))
    if grad_mag > 1e-6:
        cov_en = float(cov_beta[1, 2])
        var_g = (g_e * g_e * var_ge + g_n * g_n * var_gn + 2.0 * g_e * g_n * cov_en) / (grad_mag * grad_mag)
        sigma_grad = float(math.sqrt(max(0.0, var_g)))
    else:
        sigma_grad = float(math.sqrt(var_ge + var_gn))

    return InSARGradientEstimate(
        lat=float(lat),
        lon=float(lon),
        v_disp_mm_yr=round(v0, 4),
        grad_mag_mm_per_km_yr=round(grad_mag, 4),
        grad_e_mm_per_km_yr=round(g_e, 4),
        grad_n_mm_per_km_yr=round(g_n, 4),
        sigma_grad_mm_per_km_yr=round(max(0.1, sigma_grad), 4),
        n_pixels=int(x.size),
        radius_km=round(eff_radius, 3),
        mean_coherence=round(float(np.mean(coh)), 4),
        modality=chosen_mod,
        frame_id=chosen_frame_id,
    )


def evaluate_insar_vs_gnss(
    df_obs: pd.DataFrame,
    basin_id: str,
    *,
    max_radius_km: float = 6.0,
    min_gnss_epochs: int = 80,
    frame_id: str | None = None,
) -> InSARGNSSAlignmentReport:
    """Validate real InSAR LOS/vertical velocity against 3D GNSS projected onto the exact LOS vector.

    Projects each GNSS station's 3D velocity `(v_E, v_N, v_U)` onto the local InSAR pixel's
    unit `look_vec` via `insar_los_project` over the overlapping temporal window, removes the
    single common frame-datum offset (median residual across stations), and returns RMSE (mm/yr).
    """
    _assert_no_simulated_rows(df_obs)
    insar_vel = df_obs[
        df_obs["modality"].astype(str).isin(["INSAR_LOS", "INSAR_VERTICAL"])
        & (df_obs["unit"].astype(str) == "mm_per_yr")
    ].copy()
    gnss_df = df_obs[df_obs["modality"].astype(str) == "GNSS_3D"].copy()
    if insar_vel.empty:
        raise ValueError(f"No InSAR velocity rows found for basin {basin_id!r}.")
    if gnss_df.empty:
        raise ValueError(f"No GNSS_3D rows found for basin {basin_id!r}.")

    metas = [_parse_meta_json(m) for m in insar_vel["operator_meta_json"]]
    insar_vel["_frame_id"] = [str(m.get("frame_id", "unknown")) for m in metas]
    insar_vel["_look_vec"] = [m.get("look_vec") for m in metas]
    insar_vel["_coherence"] = [float(m.get("coherence", 0.5)) for m in metas]

    if frame_id is not None:
        insar_vel = insar_vel[insar_vel["_frame_id"] == frame_id]
        if insar_vel.empty:
            raise ValueError(f"Frame {frame_id!r} not found in InSAR velocity rows.")
    else:
        best_frame = str(insar_vel.groupby("_frame_id").size().idxmax())
        insar_vel = insar_vel[insar_vel["_frame_id"] == best_frame]

    chosen_frame = str(insar_vel["_frame_id"].iloc[0])
    chosen_mod = str(insar_vel["modality"].iloc[0])
    t_insar_min = float(insar_vel["t_start_utc"].min())
    t_insar_max = float(insar_vel["t_end_utc"].max())

    in_lats = insar_vel["lat"].to_numpy(dtype=np.float64)
    in_lons = insar_vel["lon"].to_numpy(dtype=np.float64)
    in_vals = insar_vel["value"].to_numpy(dtype=np.float64)
    in_cohs = insar_vel["_coherence"].to_numpy(dtype=np.float64)
    in_lvs = insar_vel["_look_vec"].tolist()

    per_station: list[dict[str, Any]] = []
    for sid, grp in gnss_df.groupby("station_id"):
        g = grp.sort_values("t_start_utc").drop_duplicates(subset=["t_start_utc"])
        t = g["t_start_utc"].to_numpy(dtype=np.float64)
        ov = (t >= t_insar_min - 90.0 * _SECONDS_PER_DAY) & (t <= t_insar_max + 90.0 * _SECONDS_PER_DAY)
        if int(ov.sum()) < min_gnss_epochs:
            continue
        g_ov = g[ov]
        t_yr = (g_ov["t_start_utc"].to_numpy(dtype=np.float64) - t_insar_min) / _SECONDS_PER_YEAR
        if float(np.ptp(t_yr)) < 1.5:
            continue

        # Universal physical QC: exclude stations with permanent un-repaired antenna-offset steps
        # (>150 mm sustained median shift across a <=14 day gap; works on daily & 7-day strided fixtures)
        u_mm_check = g_ov["value"].to_numpy(dtype=np.float64) * 1000.0
        dt_days_check = np.diff(g_ov["t_start_utc"].to_numpy(dtype=np.float64)) / _SECONDS_PER_DAY
        if u_mm_check.size >= 12:
            dv_abs = np.abs(np.diff(u_mm_check))
            step_cands = np.where((dv_abs > 150.0) & (dt_days_check <= 14.0))[0]
            has_perm_step = False
            for idx in step_cands:
                pre_w = u_mm_check[max(0, idx - 14) : idx + 1]
                post_w = u_mm_check[idx + 1 : min(u_mm_check.size, idx + 16)]
                if pre_w.size >= 3 and post_w.size >= 3 and abs(float(np.median(post_w) - np.median(pre_w))) > 150.0:
                    has_perm_step = True
                    break
            if has_perm_step:
                continue

        st_lat = float(g_ov["lat"].mean())
        st_lon = float(g_ov["lon"].mean())
        cos_lat = max(1e-6, math.cos(math.radians(st_lat)))
        d_km = np.hypot((in_lons - st_lon) * 111.32 * cos_lat, (in_lats - st_lat) * 111.32)
        near = d_km <= max_radius_km
        if int(near.sum()) == 0:
            continue

        # Inverse-distance * coherence^2 weighted local InSAR LOS velocity
        d_sub = d_km[near]
        v_sub = in_vals[near]
        c_sub = np.clip(in_cohs[near], 0.15, 1.0)
        w_sub = (c_sub ** 2) / np.maximum(0.5, d_sub) ** 2
        v_insar = float(np.sum(w_sub * v_sub) / np.sum(w_sub))

        nearest_idx = int(np.argmin(d_km))
        lv_raw = in_lvs[nearest_idx]
        if chosen_mod == "INSAR_LOS" and isinstance(lv_raw, list) and len(lv_raw) == 3:
            look_vec = (float(lv_raw[0]), float(lv_raw[1]), float(lv_raw[2]))
        else:
            look_vec = (0.0, 0.0, 1.0)

        # Compute 3D GNSS velocities (E, N, U) from operator_meta_json if present, else pure vertical
        vu_mm_yr = float(np.polyfit(t_yr, g_ov["value"].to_numpy(dtype=np.float64), 1)[0] * 1000.0)
        g_metas = [_parse_meta_json(m) for m in g_ov["operator_meta_json"]]
        if all(("e_rel_m" in gm and "n_rel_m" in gm) for gm in g_metas):
            e_arr = np.array([float(gm["e_rel_m"]) for gm in g_metas], dtype=np.float64)
            n_arr = np.array([float(gm["n_rel_m"]) for gm in g_metas], dtype=np.float64)
            ve_mm_yr = float(np.polyfit(t_yr, e_arr, 1)[0] * 1000.0)
            vn_mm_yr = float(np.polyfit(t_yr, n_arr, 1)[0] * 1000.0)
            has_3d = True
        else:
            ve_mm_yr, vn_mm_yr, has_3d = 0.0, 0.0, False

        v_gnss_proj = float(
            insar_los_project(
                np.array([ve_mm_yr]),
                np.array([vn_mm_yr]),
                np.array([vu_mm_yr]),
                look_vec=look_vec,
            )[0]
        )
        per_station.append(
            {
                "station_id": str(sid),
                "lat": round(st_lat, 5),
                "lon": round(st_lon, 5),
                "n_gnss_epochs": int(len(g_ov)),
                "n_insar_pixels": int(near.sum()),
                "nearest_insar_km": round(float(d_km[nearest_idx]), 3),
                "has_3d_gnss": has_3d,
                "look_vec": [round(x, 5) for x in look_vec],
                "gnss_v_los_mm_yr": round(v_gnss_proj, 3),
                "insar_v_los_mm_yr": round(v_insar, 3),
                "raw_diff_mm_yr": round(v_insar - v_gnss_proj, 3),
            }
        )

    if len(per_station) < 2:
        raise ValueError(
            f"Need >= 2 overlapping GNSS stations within {max_radius_km} km of InSAR frame "
            f"{chosen_frame!r} for basin {basin_id!r}; found {len(per_station)}."
        )

    v_in = np.array([s["insar_v_los_mm_yr"] for s in per_station], dtype=np.float64)
    v_gn = np.array([s["gnss_v_los_mm_yr"] for s in per_station], dtype=np.float64)
    # Remove single common reference-datum offset between local bedrock collar and IGS20 frame
    bias = float(np.median(v_in - v_gn))
    dedatum_resid = (v_in - bias) - v_gn
    rmse = float(np.sqrt(np.mean(dedatum_resid ** 2)))
    if float(np.std(v_in)) > 1e-9 and float(np.std(v_gn)) > 1e-9:
        r_pearson = float(np.corrcoef(v_in, v_gn)[0, 1])
    else:
        r_pearson = 0.0

    for rec, res_val in zip(per_station, dedatum_resid):
        rec["dedatum_diff_mm_yr"] = round(float(res_val), 3)

    return InSARGNSSAlignmentReport(
        basin_id=basin_id,
        modality=chosen_mod,
        frame_id=chosen_frame,
        n_stations=len(per_station),
        rmse_mm_yr=round(rmse, 4),
        bias_mm_yr=round(bias, 4),
        r_pearson=round(r_pearson, 4),
        per_station=per_station,
    )
