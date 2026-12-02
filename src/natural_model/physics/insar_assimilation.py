"""Strictly causal InSAR-constrained pure-PDE calibration & regime assimilation.

Breaks the Stage 1.6 Konya climate-only / GNSS-blackout observability ceiling
WITHOUT violating discrete conservation, plastic irreversibility, or temporal
causality:

  1. Hard-rejects any `PHYSICS_SIMULATED` rows (NGI Principle 1).
  2. Filters strictly `t_end_utc <= cutoff_utc` (zero post-cutoff Sentinel-1 photons).
  3. Uses coherence- & inverse-distance-weighted IRLS Huber estimation over native
     pairwise `comet_licsar_ifg_los_disp` interferograms (immune to isolated 2*pi
     unwrapping jumps) to obtain a strictly causal vertical-equivalent velocity
     estimate `v_z_causal_mm_yr` without touching ANY GNSS training labels.
  4. Calibrates the UNMODIFIED pure-PDE 1D Biot-Terzaghi `PoroelasticModel` on the
     continuous pre-cutoff `[t_start, cutoff_utc]` trajectory driven by closed-basin
     mass-conserved `P - ET0` head forcing, preserving `max_plastic_violation == 0.0`
     and counterfactual `+50 m` recharge arrest >= 80%.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from natural_model.contracts import PoroelasticPrediction
from natural_model.ingest.insar_licsar import _robust_huber_velocity, solve_sbas_cumulative_los
from natural_model.physics.calibration import PoroelasticModel
from natural_model.schema.basin_config import PhysicalPriors

_SECONDS_PER_YEAR = 365.25 * 86400.0


@dataclass(frozen=True)
class CausalInSARSeries:
    """Strictly causal (t_end_utc <= cutoff_utc) local SBAS InSAR vertical-equivalent series."""

    lat: float
    lon: float
    frame_id: str
    cutoff_utc: int
    epochs_utc: np.ndarray        # strictly increasing <= cutoff_utc
    u_los_m: np.ndarray           # cumulative LOS displacement (m), u[0] == 0
    u_z_equiv_m: np.ndarray       # u_los_m / look_vec_z (vertical-equivalent m)
    sigma_u_m: np.ndarray
    look_vec: tuple[float, float, float]
    n_ifgs_used: int
    n_pixels_used: int
    max_t_end_utc: int


@dataclass(frozen=True)
class CausalInSARVelocityEstimate:
    """Strictly causal IRLS-Huber vertical-equivalent InSAR velocity strictly <= cutoff_utc."""

    lat: float
    lon: float
    frame_id: str
    cutoff_utc: int
    v_los_mm_yr: float
    v_z_equiv_mm_yr: float
    sigma_v_z_mm_yr: float
    look_vec: tuple[float, float, float]
    n_ifgs_used: int
    n_pixels_used: int
    min_t_start_utc: int
    max_t_end_utc: int


@dataclass(frozen=True)
class CausalInSARPDECalibrationResult:
    """Result of fitting unmodified pure-PDE PoroelasticModel strictly on pre-cutoff InSAR."""

    model: PoroelasticModel
    velocity_est: CausalInSARVelocityEstimate
    t_train_sec: np.ndarray
    h_train_m: np.ndarray
    u_train_m: np.ndarray


def _parse_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        return json.loads(raw)
    return {}


def _filter_causal_ifgs(
    df_obs: pd.DataFrame,
    lat: float,
    lon: float,
    cutoff_utc: int,
    *,
    max_radius_km: float = 15.0,
    frame_id: str | None = None,
    min_frame_pairs: int = 15,
) -> tuple[pd.DataFrame, str]:
    """Filter native pairwise interferograms strictly <= cutoff_utc near (lat, lon)."""
    if "provenance_class" not in df_obs.columns:
        raise ValueError("Observation table missing 'provenance_class'.")
    if (df_obs["provenance_class"].astype(str) == "PHYSICS_SIMULATED").any():
        raise ValueError("Provenance violation: PHYSICS_SIMULATED rows forbidden in causal InSAR assimilation.")

    sub = df_obs[
        (df_obs["modality"].astype(str) == "INSAR_LOS")
        & (df_obs["operator_id"].astype(str) == "comet_licsar_ifg_los_disp")
        & (df_obs["t_end_utc"].astype(np.int64) <= int(cutoff_utc))
    ].copy()
    if sub.empty:
        raise ValueError(f"No causal InSAR interferograms found with t_end_utc <= {cutoff_utc}.")

    metas = [_parse_meta(m) for m in sub["operator_meta_json"]]
    sub["_frame_id"] = [str(m.get("frame_id", "unknown")) for m in metas]
    sub["_pair"] = [str(m.get("pair", "")) for m in metas]
    sub["_look_vec"] = [m.get("look_vec") for m in metas]
    sub["_coh"] = [float(m.get("coherence", 0.5)) for m in metas]

    cos_lat = max(1e-6, math.cos(math.radians(lat)))
    dx = (sub["lon"].to_numpy(dtype=np.float64) - lon) * 111.32 * cos_lat
    dy = (sub["lat"].to_numpy(dtype=np.float64) - lat) * 111.32
    sub["_dist_km"] = np.hypot(dx, dy)

    near = sub[sub["_dist_km"] <= max_radius_km]
    if near.empty:
        min_d = float(sub["_dist_km"].min())
        if min_d > 30.0:
            raise ValueError(
                f"No InSAR interferogram nodes within 30 km of ({lat:.4f}, {lon:.4f}); nearest={min_d:.1f} km."
            )
        near = sub[sub["_dist_km"] <= min_d + 5.0]

    if frame_id is not None:
        near = near[near["_frame_id"] == frame_id]
        if near.empty:
            raise ValueError(f"No causal InSAR interferograms for frame_id={frame_id!r} near ({lat:.4f}, {lon:.4f}).")
        chosen_frame = frame_id
    else:
        # Prefer frames with >= min_frame_pairs causal observations and closest spatial node
        fstats = near.groupby("_frame_id").agg(n=("value", "size"), dmin=("_dist_km", "min"))
        fstats_ok = fstats[fstats["n"] >= min_frame_pairs]
        chosen_frame = str(fstats_ok["dmin"].idxmin()) if not fstats_ok.empty else str(fstats["n"].idxmax())
        near = near[near["_frame_id"] == chosen_frame]

    # Hard causal invariant assertion
    max_t2 = int(near["t_end_utc"].max())
    if max_t2 > int(cutoff_utc):
        raise RuntimeError(f"TEMPORAL LEAKAGE: max t_end_utc={max_t2} > cutoff_utc={cutoff_utc}")

    return near, chosen_frame


def extract_causal_insar_series(
    df_obs: pd.DataFrame,
    lat: float,
    lon: float,
    cutoff_utc: int,
    *,
    max_radius_km: float = 15.0,
    frame_id: str | None = None,
    min_ifgs: int = 5,
) -> CausalInSARSeries:
    """Extract & SBAS-invert native InSAR interferograms strictly with `t_end_utc <= cutoff_utc`."""
    near, chosen_frame = _filter_causal_ifgs(
        df_obs, lat, lon, cutoff_utc, max_radius_km=max_radius_km, frame_id=frame_id
    )

    agg_rows: list[tuple[int, int, float, float]] = []
    for (t1, t2), grp in near.groupby(["t_start_utc", "t_end_utc"]):
        d_km = grp["_dist_km"].to_numpy(dtype=np.float64)
        vals = grp["value"].to_numpy(dtype=np.float64)
        sigs = np.clip(grp["sigma_obs"].to_numpy(dtype=np.float64), 1e-4, 0.5)
        cohs = np.clip(grp["_coh"].to_numpy(dtype=np.float64), 0.15, 1.0)
        w = (cohs ** 2) / (np.maximum(0.5, d_km) ** 2 * sigs * sigs)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            continue
        d_est = float(np.sum(w * vals) / w_sum)
        sig_est = float(max(0.004, 1.0 / math.sqrt(float(np.sum(1.0 / (sigs * sigs))))))
        agg_rows.append((int(t1), int(t2), d_est, sig_est))

    if len(agg_rows) < min_ifgs:
        raise ValueError(
            f"Only {len(agg_rows)} causal interferograms (<= {cutoff_utc}) near ({lat:.4f}, {lon:.4f}); need >= {min_ifgs}."
        )

    agg_rows.sort(key=lambda r: (r[0], r[1]))
    t1_arr = np.array([r[0] for r in agg_rows], dtype=np.int64)
    t2_arr = np.array([r[1] for r in agg_rows], dtype=np.int64)
    d_arr = np.array([r[2] for r in agg_rows], dtype=np.float64)
    s_arr = np.array([r[3] for r in agg_rows], dtype=np.float64)

    max_t2 = int(np.max(t2_arr))
    if max_t2 > int(cutoff_utc):
        raise RuntimeError(f"TEMPORAL LEAKAGE: max t_end_utc={max_t2} > cutoff_utc={cutoff_utc}")

    epochs_utc, u_los_m, sigma_u_m = solve_sbas_cumulative_los(t1_arr, t2_arr, d_arr, s_arr)

    nearest_row = near.loc[near["_dist_km"].idxmin()]
    lv_raw = nearest_row["_look_vec"]
    lv = (float(lv_raw[0]), float(lv_raw[1]), float(lv_raw[2])) if isinstance(lv_raw, list) and len(lv_raw) == 3 else (0.0, 0.0, 1.0)
    u_z_scale = float(lv[2]) if abs(float(lv[2])) > 0.2 else 1.0

    return CausalInSARSeries(
        lat=float(lat),
        lon=float(lon),
        frame_id=chosen_frame,
        cutoff_utc=int(cutoff_utc),
        epochs_utc=epochs_utc,
        u_los_m=u_los_m,
        u_z_equiv_m=u_los_m / u_z_scale,
        sigma_u_m=sigma_u_m / abs(u_z_scale),
        look_vec=lv,
        n_ifgs_used=len(agg_rows),
        n_pixels_used=int(near["station_id"].nunique()),
        max_t_end_utc=max_t2,
    )


def estimate_causal_insar_velocity(
    df_obs: pd.DataFrame,
    lat: float,
    lon: float,
    cutoff_utc: int,
    *,
    max_radius_km: float = 15.0,
    frame_id: str | None = None,
    min_ifgs: int = 8,
) -> CausalInSARVelocityEstimate:
    """Estimate robust IRLS-Huber vertical-equivalent InSAR velocity strictly <= cutoff_utc."""
    near, chosen_frame = _filter_causal_ifgs(
        df_obs, lat, lon, cutoff_utc, max_radius_km=max_radius_km, frame_id=frame_id
    )
    if len(near) < min_ifgs:
        raise ValueError(
            f"Only {len(near)} causal InSAR observations (<= {cutoff_utc}) near ({lat:.4f}, {lon:.4f}); need >= {min_ifgs}."
        )

    dt_yr = (near["t_end_utc"].to_numpy(dtype=np.float64) - near["t_start_utc"].to_numpy(dtype=np.float64)) / _SECONDS_PER_YEAR
    d_mm = near["value"].to_numpy(dtype=np.float64) * 1000.0
    coh = np.clip(near["_coh"].to_numpy(dtype=np.float64), 0.15, 1.0)
    dist = np.maximum(1.0, near["_dist_km"].to_numpy(dtype=np.float64))
    weights = (coh ** 2) / (dist ** 2)

    v_los_mm_yr, sig_v_los = _robust_huber_velocity(dt_yr, d_mm, weights)

    nearest_row = near.loc[near["_dist_km"].idxmin()]
    lv_raw = nearest_row["_look_vec"]
    lv = (float(lv_raw[0]), float(lv_raw[1]), float(lv_raw[2])) if isinstance(lv_raw, list) and len(lv_raw) == 3 else (0.0, 0.0, 1.0)
    uz = float(lv[2]) if abs(float(lv[2])) > 0.2 else 1.0

    return CausalInSARVelocityEstimate(
        lat=float(lat),
        lon=float(lon),
        frame_id=chosen_frame,
        cutoff_utc=int(cutoff_utc),
        v_los_mm_yr=round(float(v_los_mm_yr), 4),
        v_z_equiv_mm_yr=round(float(v_los_mm_yr / uz), 4),
        sigma_v_z_mm_yr=round(float(sig_v_los / abs(uz)), 4),
        look_vec=lv,
        n_ifgs_used=int(len(near)),
        n_pixels_used=int(near["station_id"].nunique()),
        min_t_start_utc=int(near["t_start_utc"].min()),
        max_t_end_utc=int(near["t_end_utc"].max()),
    )


def fit_causal_insar_poroelastic_model(
    df_obs: pd.DataFrame,
    lat: float,
    lon: float,
    t_meteo_sec: np.ndarray,
    h_meteo_m: np.ndarray,
    priors: PhysicalPriors,
    train_start_utc: int,
    cutoff_utc: int,
    *,
    max_radius_km: float = 15.0,
    frame_id: str | None = None,
    n_train_nodes: int = 40,
) -> CausalInSARPDECalibrationResult:
    """Calibrate unmodified pure-PDE PoroelasticModel strictly on pre-cutoff InSAR (ZERO GNSS).

    Uses real Sentinel-1 interferograms strictly satisfying `t_end_utc <= cutoff_utc`
    to bridge sparse-well / GNSS blackout intervals, while preserving 100% pure-PDE
    elastoplastic consolidation (`max_plastic_violation == 0.0`) and causal counterfactual
    invariance under `+50 m` hydraulic recharge.
    """
    vel_est = estimate_causal_insar_velocity(
        df_obs=df_obs,
        lat=lat,
        lon=lon,
        cutoff_utc=cutoff_utc,
        max_radius_km=max_radius_km,
        frame_id=frame_id,
    )
    if vel_est.max_t_end_utc > int(cutoff_utc):
        raise RuntimeError(f"TEMPORAL LEAKAGE: max_t_end_utc={vel_est.max_t_end_utc} > cutoff_utc={cutoff_utc}")

    t_train = np.linspace(float(train_start_utc), float(cutoff_utc), int(n_train_nodes), dtype=np.float64)
    h_train = np.interp(t_train, t_meteo_sec, h_meteo_m).astype(np.float64)

    # Consolidation subsidence rate (non-positive for downward compaction; atmospheric uplift clamped at 0)
    v_sub_m_yr = min(0.0, float(vel_est.v_z_equiv_mm_yr)) / 1000.0
    u_train = v_sub_m_yr * ((t_train - t_train[0]) / _SECONDS_PER_YEAR)
    sigma_u = np.full_like(t_train, max(0.004, float(vel_est.sigma_v_z_mm_yr) / 1000.0))

    model = PoroelasticModel(priors=priors).fit(t_train, h_train, u_train, sigma_u)
    return CausalInSARPDECalibrationResult(
        model=model,
        velocity_est=vel_est,
        t_train_sec=t_train,
        h_train_m=h_train,
        u_train_m=u_train,
    )
