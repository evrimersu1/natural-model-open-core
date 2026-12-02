"""Strictly Causal Multimodal Subsidence & Pumping-Regime Drift Detector (Stage 4 Option C).

Detects non-stationary subsidence acceleration or pumping-regime shifts across any
configured basin using strictly causal (zero look-ahead) statistics on real GNSS_3D
and Sentinel-1 INSAR_LOS / INSAR_VERTICAL observations:

  1. Hard-rejects any `PHYSICS_SIMULATED` rows (NGI Principle 1).
  2. Filters strictly `t_end_utc <= as_of_utc` BEFORE any QC, binning, or baseline fit.
  3. Applies strictly causal permanent antenna-step QC (>150 mm sustained median shift
     across <=14 day gap) so equipment swaps (e.g., CDMX `TNGF` +656.5 mm) NEVER
     trigger false-positive subsidence drift alerts.
  4. Aggregates irregular daily/weekly GNSS series into causal 30-day median bins
     (yielding consistent drift verdicts across both daily curated Parquets and
     7-day strided offline fixtures), computes trailing 12-month OLS velocities,
     and runs a two-sided Page-Hinkley / CUSUM detector against each station's own
     causal initial baseline.
  5. Complements sparse-GNSS zones with strictly causal Sentinel-1 interferogram
     (`INSAR_LOS`/`INSAR_VERTICAL`, `unit == 'm'`) velocity-shift detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

_SEC_PER_DAY = 86400.0
_SEC_PER_YEAR = 365.25 * _SEC_PER_DAY


class DriftSeverity(str, Enum):
    OK = "OK"
    WATCH = "WATCH"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class DriftAlert:
    """Single station or InSAR-zone causal regime-drift evaluation."""

    basin_id: str
    target_id: str
    modality: str                      # "GNSS_3D" or "INSAR_LOS"
    lat: float
    lon: float
    severity: DriftSeverity
    direction: str                     # "ACCELERATING_SUBSIDENCE", "DECELERATING_OR_REBOUND", "STATIONARY"
    baseline_vel_mm_yr: float
    recent_vel_mm_yr: float
    velocity_shift_mm_yr: float        # recent - baseline (negative = accelerating subsidence)
    baseline_sigma_mm_yr: float
    cusum_accel_score: float
    cusum_decel_score: float
    z_score: float
    onset_utc: int | None
    onset_iso: str | None
    last_epoch_utc: int
    last_epoch_iso: str
    n_obs_used: int
    n_steps_removed: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "target_id": self.target_id,
            "modality": self.modality,
            "lat": round(self.lat, 5),
            "lon": round(self.lon, 5),
            "severity": self.severity.value,
            "direction": self.direction,
            "baseline_vel_mm_yr": round(self.baseline_vel_mm_yr, 2),
            "recent_vel_mm_yr": round(self.recent_vel_mm_yr, 2),
            "velocity_shift_mm_yr": round(self.velocity_shift_mm_yr, 2),
            "baseline_sigma_mm_yr": round(self.baseline_sigma_mm_yr, 2),
            "cusum_accel_score": round(self.cusum_accel_score, 2),
            "cusum_decel_score": round(self.cusum_decel_score, 2),
            "z_score": round(self.z_score, 2),
            "onset_utc": self.onset_utc,
            "onset_iso": self.onset_iso,
            "last_epoch_utc": self.last_epoch_utc,
            "last_epoch_iso": self.last_epoch_iso,
            "n_obs_used": self.n_obs_used,
            "n_steps_removed": self.n_steps_removed,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class BasinDriftReport:
    """Basin-wide strictly causal drift monitoring summary."""

    basin_id: str
    as_of_utc: int
    as_of_iso: str
    max_severity: DriftSeverity
    n_stations_evaluated: int
    n_critical: int
    n_warning: int
    n_watch: int
    alerts: tuple[DriftAlert, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "as_of_utc": self.as_of_utc,
            "as_of_iso": self.as_of_iso,
            "max_severity": self.max_severity.value,
            "n_stations_evaluated": self.n_stations_evaluated,
            "n_critical": self.n_critical,
            "n_warning": self.n_warning,
            "n_watch": self.n_watch,
            "alerts": [a.to_dict() for a in self.alerts],
        }


def _utc_iso(ts_sec: int | float) -> str:
    return datetime.fromtimestamp(float(ts_sec), tz=timezone.utc).strftime("%Y-%m-%d")


def _assert_real_provenance(df: pd.DataFrame) -> None:
    if "provenance_class" in df.columns:
        bad = (df["provenance_class"].astype(str) == "PHYSICS_SIMULATED").sum()
        if int(bad) > 0:
            raise ValueError(
                f"Provenance violation: {int(bad)} PHYSICS_SIMULATED rows cannot enter real-world drift monitoring."
            )


def remove_causal_antenna_steps(
    t_sec: np.ndarray,
    u_m: np.ndarray,
    *,
    step_threshold_m: float = 0.15,
    max_gap_days: float = 14.0,
    confirm_days: float = 21.0,
    min_confirm_points: int = 3,
) -> tuple[np.ndarray, int]:
    """Strictly causal permanent antenna-step removal (>150 mm sustained shift across <=14 d).

    Walks forward in chronological order comparing the trailing `confirm_days` median before
    index `i` against the newly confirmed `confirm_days` median starting at `i`. Multi-day
    transient glitches that revert within `confirm_days` are left unshifted; sustained
    permanent equipment offsets (such as CDMX `TNGF` +656.5 mm) are cleanly removed on both
    daily curated series and 7-day strided offline fixtures.
    """
    t = np.asarray(t_sec, dtype=np.float64)
    y = np.asarray(u_m, dtype=np.float64).copy()
    n = y.size
    if n < 2 * min_confirm_points + 2:
        return y, 0

    max_gap_sec = float(max_gap_days) * _SEC_PER_DAY
    confirm_sec = float(confirm_days) * _SEC_PER_DAY
    n_steps = 0
    i = min_confirm_points
    while i <= n - min_confirm_points:
        dt = float(t[i] - t[i - 1])
        if 0.0 < dt <= max_gap_sec:
            jump = float(y[i] - y[i - 1])
            if abs(jump) > step_threshold_m:
                # Causal pre-window: [t[i-1] - confirm_sec, t[i-1]] (at least min_confirm_points)
                pre_start = int(np.searchsorted(t, t[i - 1] - confirm_sec, side="left"))
                pre_start = min(pre_start, i - min_confirm_points)
                pre_start = max(0, pre_start)
                # Causal post-confirmation window: [t[i], t[i] + confirm_sec] (at least min_confirm_points)
                post_end = int(np.searchsorted(t, t[i] + confirm_sec, side="right"))
                post_end = max(post_end, i + min_confirm_points)
                post_end = min(n, post_end)
                if (i - pre_start) >= min_confirm_points and (post_end - i) >= min_confirm_points:
                    pre_med = float(np.median(y[pre_start:i]))
                    post_med = float(np.median(y[i:post_end]))
                    shift = post_med - pre_med
                    if abs(shift) > step_threshold_m and np.sign(shift) == np.sign(jump):
                        y[i:] -= shift
                        n_steps += 1
                        i = post_end
                        continue
        i += 1
    return y, n_steps


def _causal_monthly_bins(
    t_sec: np.ndarray,
    u_mm: np.ndarray,
    bin_days: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin observations causally into consecutive 30-day median windows anchored at `t[0]`."""
    bin_sec = float(bin_days) * _SEC_PER_DAY
    idx = np.floor((t_sec - t_sec[0]) / bin_sec).astype(np.int64)
    unique_bins = np.unique(idx)
    tb = np.empty(unique_bins.size, dtype=np.float64)
    ub = np.empty(unique_bins.size, dtype=np.float64)
    for k, b in enumerate(unique_bins):
        m = idx == b
        # Causal timestamp of a bin is its latest contributing observation
        tb[k] = float(np.max(t_sec[m]))
        ub[k] = float(np.median(u_mm[m]))
    return tb, ub


def _ols_slope_mm_yr(t_sec: np.ndarray, u_mm: np.ndarray) -> float:
    t_yr = (t_sec - t_sec[0]) / _SEC_PER_YEAR
    span = float(t_yr[-1] - t_yr[0])
    if t_sec.size < 2 or span < 1e-6:
        return 0.0
    t_mean = float(np.mean(t_yr))
    u_mean = float(np.mean(u_mm))
    dt = t_yr - t_mean
    denom = float(np.dot(dt, dt))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(dt, u_mm - u_mean) / denom)


def _severity_rank(sev: DriftSeverity) -> int:
    return {
        DriftSeverity.OK: 0,
        DriftSeverity.WATCH: 1,
        DriftSeverity.WARNING: 2,
        DriftSeverity.CRITICAL: 3,
    }[sev]


def detect_gnss_station_drift(
    df_obs: pd.DataFrame,
    basin_id: str,
    station_id: str,
    *,
    as_of_utc: int | None = None,
    window_days: float = 365.25,
    baseline_min_years: float = 1.5,
) -> DriftAlert | None:
    """Run strictly causal Page-Hinkley / CUSUM velocity-shift detection on one GNSS_3D station."""
    _assert_real_provenance(df_obs)
    sub = df_obs[
        (df_obs["modality"].astype(str) == "GNSS_3D")
        & (df_obs["station_id"].astype(str) == str(station_id))
    ].copy()
    if as_of_utc is not None:
        sub = sub[sub["t_end_utc"].astype(float) <= float(as_of_utc)]
    if sub.empty:
        return None

    sub = sub.sort_values("t_start_utc")
    t_raw = sub["t_start_utc"].to_numpy(dtype=np.float64)
    u_raw = sub["value"].to_numpy(dtype=np.float64)
    valid = np.isfinite(t_raw) & np.isfinite(u_raw)
    t_raw = t_raw[valid]
    u_raw = u_raw[valid]
    if t_raw.size < 20:
        return None

    lat = float(sub["lat"].iloc[0])
    lon = float(sub["lon"].iloc[0])

    # Strictly causal antenna-step QC (prevents false alerts on equipment offsets like TNGF)
    u_clean_m, n_steps_removed = remove_causal_antenna_steps(t_raw, u_raw)
    u_mm = u_clean_m * 1000.0

    tb, ub = _causal_monthly_bins(t_raw, u_mm, bin_days=30.0)
    total_span_yr = float((tb[-1] - tb[0]) / _SEC_PER_YEAR)
    if tb.size < 12 or total_span_yr < 2.2:
        return None

    win_sec = float(window_days) * _SEC_PER_DAY
    min_span_sec = 0.70 * win_sec

    # Sequential strictly causal trailing 12-month velocity series v(t_k)
    vel_times: list[float] = []
    vel_vals: list[float] = []
    for k in range(tb.size):
        t_now = tb[k]
        m = (tb > t_now - win_sec - 15.0 * _SEC_PER_DAY) & (tb <= t_now)
        if int(np.sum(m)) >= 6 and float(tb[m][-1] - tb[m][0]) >= min_span_sec:
            vel_times.append(float(t_now))
            vel_vals.append(_ols_slope_mm_yr(tb[m], ub[m]))

    # Strictly causal baseline: first `baseline_min_years` of trailing velocities (min 6 bins, <= 50% of series)
    vt = np.asarray(vel_times, dtype=np.float64) if vel_vals else np.empty(0, dtype=np.float64)
    vv = np.asarray(vel_vals, dtype=np.float64) if vel_vals else np.empty(0, dtype=np.float64)
    n_base = 0
    has_gap_in_baseline = False
    if vv.size >= 6:
        base_cut_t = vt[0] + float(baseline_min_years) * _SEC_PER_YEAR
        n_base = int(np.sum(vt <= base_cut_t))
        if n_base < 6:
            n_base = min(max(6, vv.size // 3), vv.size)
        if n_base >= 2:
            max_base_gap = float(np.max(np.diff(vt[:n_base])))
            has_gap_in_baseline = max_base_gap > (1.5 * _SEC_PER_YEAR)

    # Handle gap-interrupted stations (e.g., KNY1 or short pre-gap + multi-year gap + long post-gap)
    # without ever bridging a multi-year gap inside the baseline window
    if vv.size < 6 or n_base >= vv.size - 2 or has_gap_in_baseline:
        gaps = np.diff(tb)
        if gaps.size == 0:
            return None
        split_idx = int(np.argmax(gaps)) + 1
        t_a, u_a = tb[:split_idx], ub[:split_idx]
        t_b, u_b = tb[split_idx:], ub[split_idx:]
        span_a = float((t_a[-1] - t_a[0]) / _SEC_PER_YEAR) if t_a.size >= 4 else 0.0
        span_b = float((t_b[-1] - t_b[0]) / _SEC_PER_YEAR) if t_b.size >= 4 else 0.0
        if span_a < 0.8 or span_b < 0.8:
            return None
        v_base = _ols_slope_mm_yr(t_a, u_a)
        v_recent = _ols_slope_mm_yr(t_b, u_b)
        dv = v_recent - v_base
        sig_base = 8.0
        z_score = dv / sig_base
        abs_dv = abs(dv)
        if abs_dv >= 35.0 and abs(z_score) >= 3.5:
            sev = DriftSeverity.CRITICAL
        elif abs_dv >= 20.0 and abs(z_score) >= 2.5:
            sev = DriftSeverity.WARNING
        elif abs_dv >= 12.0 and abs(z_score) >= 1.5:
            sev = DriftSeverity.WATCH
        else:
            sev = DriftSeverity.OK
        direction = (
            "ACCELERATING_SUBSIDENCE"
            if dv <= -12.0
            else ("DECELERATING_OR_REBOUND" if dv >= 12.0 else "STATIONARY")
        )
        onset_ts = int(t_b[0]) if sev != DriftSeverity.OK else None
        return DriftAlert(
            basin_id=basin_id,
            target_id=str(station_id),
            modality="GNSS_3D",
            lat=lat,
            lon=lon,
            severity=sev,
            direction=direction,
            baseline_vel_mm_yr=v_base,
            recent_vel_mm_yr=v_recent,
            velocity_shift_mm_yr=dv,
            baseline_sigma_mm_yr=sig_base,
            cusum_accel_score=max(0.0, -dv),
            cusum_decel_score=max(0.0, dv),
            z_score=z_score,
            onset_utc=onset_ts,
            onset_iso=_utc_iso(onset_ts) if onset_ts is not None else None,
            last_epoch_utc=int(tb[-1]),
            last_epoch_iso=_utc_iso(tb[-1]),
            n_obs_used=int(t_raw.size),
            n_steps_removed=n_steps_removed,
            summary=(
                f"{station_id} GNSS segment shift {v_base:+.1f} -> {v_recent:+.1f} mm/yr "
                f"(dv={dv:+.1f} mm/yr, {sev.value})"
            ),
        )

    v_base_arr = vv[:n_base]
    mu_0 = float(np.median(v_base_arr))
    mad_0 = float(np.median(np.abs(v_base_arr - mu_0)))
    # Robust floor 6.0 mm/yr prevents quiet bedrock monuments from firing on sub-cm seasonal noise
    sigma_0 = max(6.0, 1.4826 * mad_0)

    # Active two-sided causal Page-Hinkley / CUSUM on velocity residuals r_k = v_k - mu_0
    delta_allow = max(12.0, 1.25 * sigma_0)
    h_watch = max(25.0, 2.5 * sigma_0)
    h_warn = max(50.0, 4.0 * sigma_0)
    h_crit = max(90.0, 6.5 * sigma_0)

    s_accel = 0.0
    s_decel = 0.0
    onset_accel: int | None = None
    onset_decel: int | None = None

    for k in range(n_base, vv.size):
        rk = float(vv[k] - mu_0)
        s_accel = max(0.0, s_accel + (-rk - delta_allow))
        s_decel = max(0.0, s_decel + (rk - delta_allow))
        if s_accel == 0.0:
            onset_accel = None
        elif onset_accel is None and s_accel >= h_watch:
            onset_accel = int(vt[k])
        if s_decel == 0.0:
            onset_decel = None
        elif onset_decel is None and s_decel >= h_watch:
            onset_decel = int(vt[k])

    # Active recent trailing velocity (median of last 3 causal trailing-12m estimates)
    v_recent = float(np.median(vv[max(n_base, vv.size - 3) :]))
    dv_recent = v_recent - mu_0
    z_score = dv_recent / sigma_0

    # Active alert requires BOTH accumulated CUSUM evidence AND active physical velocity shift
    dom_accel = s_accel >= s_decel
    dom_score = s_accel if dom_accel else s_decel
    aligned_dv = (-dv_recent) if dom_accel else dv_recent

    if dom_score >= h_crit and aligned_dv >= 25.0:
        sev = DriftSeverity.CRITICAL
    elif dom_score >= h_warn and aligned_dv >= 18.0:
        sev = DriftSeverity.WARNING
    elif dom_score >= h_watch and aligned_dv >= 12.0:
        sev = DriftSeverity.WATCH
    else:
        sev = DriftSeverity.OK

    if sev == DriftSeverity.OK:
        direction = "STATIONARY"
        onset_utc = None
    elif dom_accel:
        direction = "ACCELERATING_SUBSIDENCE"
        onset_utc = onset_accel or int(vt[-1])
    else:
        direction = "DECELERATING_OR_REBOUND"
        onset_utc = onset_decel or int(vt[-1])

    return DriftAlert(
        basin_id=basin_id,
        target_id=str(station_id),
        modality="GNSS_3D",
        lat=lat,
        lon=lon,
        severity=sev,
        direction=direction,
        baseline_vel_mm_yr=mu_0,
        recent_vel_mm_yr=v_recent,
        velocity_shift_mm_yr=dv_recent,
        baseline_sigma_mm_yr=sigma_0,
        cusum_accel_score=s_accel,
        cusum_decel_score=s_decel,
        z_score=z_score,
        onset_utc=onset_utc,
        onset_iso=_utc_iso(onset_utc) if onset_utc is not None else None,
        last_epoch_utc=int(tb[-1]),
        last_epoch_iso=_utc_iso(tb[-1]),
        n_obs_used=int(t_raw.size),
        n_steps_removed=n_steps_removed,
        summary=(
            f"{station_id} GNSS {direction} ({mu_0:+.1f} -> {v_recent:+.1f} mm/yr, "
            f"dv={dv_recent:+.1f} mm/yr, CUSUM={dom_score:.1f}, {sev.value})"
        ),
    )


def detect_insar_zone_drift(
    df_obs: pd.DataFrame,
    basin_id: str,
    zone_name: str,
    *,
    lat: float,
    lon: float,
    radius_km: float = 12.0,
    as_of_utc: int | None = None,
    baseline_split_utc: int | None = None,
) -> DriftAlert | None:
    """Strictly causal Sentinel-1 interferogram velocity-shift detector for sparse-GNSS zones."""
    _assert_real_provenance(df_obs)
    iv = df_obs[
        df_obs["modality"].astype(str).isin(["INSAR_LOS", "INSAR_VERTICAL"])
        & (df_obs["unit"].astype(str) == "m")
    ].copy()
    if as_of_utc is not None:
        iv = iv[iv["t_end_utc"].astype(float) <= float(as_of_utc)]
    if iv.empty:
        return None

    cos_lat = max(1e-6, math.cos(math.radians(float(lat))))
    dx_km = (iv["lon"].to_numpy(dtype=np.float64) - float(lon)) * 111.32 * cos_lat
    dy_km = (iv["lat"].to_numpy(dtype=np.float64) - float(lat)) * 111.32
    dist_km = np.hypot(dx_km, dy_km)
    sub = iv[dist_km <= float(radius_km)].copy()
    if len(sub) < 12:
        sub = iv[dist_km <= float(radius_km) * 1.5].copy()
    if len(sub) < 12:
        return None

    t0 = sub["t_start_utc"].to_numpy(dtype=np.float64)
    t1 = sub["t_end_utc"].to_numpy(dtype=np.float64)
    vals_m = sub["value"].to_numpy(dtype=np.float64)
    dt_yr = (t1 - t0) / _SEC_PER_YEAR
    valid = np.isfinite(t0) & np.isfinite(t1) & np.isfinite(vals_m) & (dt_yr > (11.0 / 365.25))
    if int(np.sum(valid)) < 12:
        return None
    t1 = t1[valid]
    t_mid = 0.5 * (t0[valid] + t1)
    v_mm_yr = (vals_m[valid] * 1000.0) / dt_yr[valid]
    chosen_mod = str(sub["modality"].iloc[0])

    if baseline_split_utc is None:
        split_t = float(np.median(t_mid))
    else:
        split_t = float(baseline_split_utc)

    pre = v_mm_yr[t_mid < split_t]
    post = v_mm_yr[t_mid >= split_t]
    if pre.size < 4 or post.size < 4:
        return None

    v_pre = float(np.median(pre))
    v_post = float(np.median(post))
    dv = v_post - v_pre
    mad_pre = max(4.0, 1.4826 * float(np.median(np.abs(pre - v_pre))))
    mad_post = max(4.0, 1.4826 * float(np.median(np.abs(post - v_post))))
    se = math.sqrt((mad_pre * mad_pre) / pre.size + (mad_post * mad_post) / post.size)
    se = max(3.5, se)
    z_score = dv / se

    if abs(dv) >= 20.0 and abs(z_score) >= 3.0:
        sev = DriftSeverity.CRITICAL
    elif abs(dv) >= 12.0 and abs(z_score) >= 2.2:
        sev = DriftSeverity.WARNING
    elif abs(dv) >= 8.0 and abs(z_score) >= 1.5:
        sev = DriftSeverity.WATCH
    else:
        sev = DriftSeverity.OK

    direction = (
        "STATIONARY"
        if sev == DriftSeverity.OK
        else ("ACCELERATING_SUBSIDENCE" if dv < 0.0 else "DECELERATING_OR_REBOUND")
    )
    onset_ts = int(np.min(t1[t_mid >= split_t])) if sev != DriftSeverity.OK else None
    last_ts = int(np.max(t1))

    return DriftAlert(
        basin_id=basin_id,
        target_id=zone_name,
        modality=chosen_mod,
        lat=float(lat),
        lon=float(lon),
        severity=sev,
        direction=direction,
        baseline_vel_mm_yr=v_pre,
        recent_vel_mm_yr=v_post,
        velocity_shift_mm_yr=dv,
        baseline_sigma_mm_yr=se,
        cusum_accel_score=max(0.0, -dv * abs(z_score)),
        cusum_decel_score=max(0.0, dv * abs(z_score)),
        z_score=z_score,
        onset_utc=onset_ts,
        onset_iso=_utc_iso(onset_ts) if onset_ts is not None else None,
        last_epoch_utc=last_ts,
        last_epoch_iso=_utc_iso(last_ts),
        n_obs_used=int(pre.size + post.size),
        n_steps_removed=0,
        summary=(
            f"{zone_name} InSAR-LOS {direction} ({v_pre:+.1f} -> {v_post:+.1f} mm/yr, "
            f"dv={dv:+.1f} mm/yr, z={z_score:+.2f}, {sev.value})"
        ),
    )


def detect_basin_drift(
    df_obs: pd.DataFrame,
    basin_id: str,
    *,
    as_of_utc: int | None = None,
    insar_zones: list[tuple[str, float, float]] | None = None,
    insar_baseline_split_utc: int | None = None,
) -> BasinDriftReport:
    """Evaluate strictly causal GNSS + InSAR drift across all stations in a basin."""
    _assert_real_provenance(df_obs)
    if as_of_utc is not None:
        df_cut = df_obs[df_obs["t_end_utc"].astype(float) <= float(as_of_utc)]
        eff_as_of = int(as_of_utc)
    else:
        df_cut = df_obs
        eff_as_of = int(df_cut["t_end_utc"].max()) if not df_cut.empty else 0

    alerts: list[DriftAlert] = []
    gnss_sub = df_cut[df_cut["modality"].astype(str) == "GNSS_3D"]
    for sid in sorted(gnss_sub["station_id"].astype(str).unique()):
        alert = detect_gnss_station_drift(df_cut, basin_id, sid, as_of_utc=eff_as_of)
        if alert is not None:
            alerts.append(alert)

    if insar_zones:
        for z_name, z_lat, z_lon in insar_zones:
            z_alert = detect_insar_zone_drift(
                df_cut,
                basin_id,
                z_name,
                lat=z_lat,
                lon=z_lon,
                as_of_utc=eff_as_of,
                baseline_split_utc=insar_baseline_split_utc,
            )
            if z_alert is not None:
                alerts.append(z_alert)

    # Sort deterministically: highest severity first, then largest |velocity_shift|, then target_id
    alerts.sort(
        key=lambda a: (-_severity_rank(a.severity), -abs(a.velocity_shift_mm_yr), a.target_id)
    )
    max_sev = max((a.severity for a in alerts), key=_severity_rank, default=DriftSeverity.OK)

    return BasinDriftReport(
        basin_id=basin_id,
        as_of_utc=eff_as_of,
        as_of_iso=_utc_iso(eff_as_of) if eff_as_of > 0 else "1970-01-01",
        max_severity=max_sev,
        n_stations_evaluated=len(alerts),
        n_critical=sum(1 for a in alerts if a.severity == DriftSeverity.CRITICAL),
        n_warning=sum(1 for a in alerts if a.severity == DriftSeverity.WARNING),
        n_watch=sum(1 for a in alerts if a.severity == DriftSeverity.WATCH),
        alerts=tuple(alerts),
    )
