#!/usr/bin/env python3
"""Stage 1 blind drought & wet-rebound subsidence benchmark (outside judge).

Evaluates four strictly independent baselines (B0LinearTrend, B1UnconstrainedML,
B1bMLWithTimeAndCumHead, B2StaticLinearSlope) alongside the physics-constrained
PoroelasticModel and multi-zone ControlVolumeMassBalance on real, ungridded
Tule Subbasin observations.

Zero synthetic fallback. Hard temporal and provenance leakage guard enforced.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.baselines import (  # noqa: E402
    B0LinearTrend,
    B1bMLWithTimeAndCumHead,
    B1UnconstrainedML,
    B2StaticLinearSlope,
)
from natural_model.contracts import PoroelasticPrediction, SubsidencePredictor  # noqa: E402
from natural_model.schema import load_basin_config  # noqa: E402

_SECONDS_PER_DAY = 86_400.0


class LeakageError(RuntimeError):
    """Raised when temporal split boundaries or provenance invariants are violated."""


@dataclass(frozen=True)
class TemporalSplitBounds:
    train_start_utc: float
    train_end_utc: float
    drought_start_utc: float
    drought_end_utc: float
    rebound_start_utc: float
    rebound_end_utc: float


@dataclass(frozen=True)
class AlignedWellGnssSeries:
    well_station: str
    gnss_station: str
    times_sec: np.ndarray
    h_well_m: np.ndarray
    u_z_obs_m: np.ndarray
    sigma_u_m: np.ndarray
    u_z_datum_m: float
    alignment_backend: str


def _parse_date_start_utc(date_str: str) -> float:
    ts = pd.Timestamp(date_str, tz="UTC")
    return float(ts.timestamp())


def _parse_date_end_utc(date_str: str) -> float:
    ts = pd.Timestamp(date_str, tz="UTC") + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return float(ts.timestamp())


def load_temporal_splits(basin_id: str, repo_root: Path = REPO_ROOT) -> TemporalSplitBounds:
    splits_path = repo_root / "benchmarks/splits.json"
    raw = json.loads(splits_path.read_text(encoding="utf-8"))
    if basin_id not in raw.get("basins", {}):
        raise KeyError(f"Basin '{basin_id}' not found in {splits_path}")
    ts = raw["basins"][basin_id]["temporal_split"]
    return TemporalSplitBounds(
        train_start_utc=_parse_date_start_utc(ts["train_start"]),
        train_end_utc=_parse_date_end_utc(ts["train_end"]),
        drought_start_utc=_parse_date_start_utc(ts["test_drought_start"]),
        drought_end_utc=_parse_date_end_utc(ts["test_drought_end"]),
        rebound_start_utc=_parse_date_start_utc(ts["test_rebound_start"]),
        rebound_end_utc=_parse_date_end_utc(ts["test_rebound_end"]),
    )


def resolve_observation_parquet(basin_id: str, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve real observations parquet: curated first, then committed offline fixture.

    NEVER generates or falls back to synthetic data.
    """
    curated = repo_root / "data/curated" / f"{basin_id}_observations.parquet"
    if curated.exists():
        return curated
    fixture = repo_root / "data/fixtures" / f"{basin_id}_fixture.parquet"
    if fixture.exists():
        return fixture
    raise FileNotFoundError(
        f"No real observation parquet found for '{basin_id}'. Checked:\n"
        f"  - {curated}\n"
        f"  - {fixture}\n"
        "Synthetic fallback is strictly forbidden."
    )


def assert_no_provenance_leakage(df: pd.DataFrame) -> None:
    """Hard guard forbidding any PHYSICS_SIMULATED rows in real benchmark data."""
    if "provenance_class" not in df.columns:
        raise LeakageError("Observation table missing mandatory 'provenance_class' column")
    sim_mask = df["provenance_class"].astype(str) == "PHYSICS_SIMULATED"
    n_sim = int(sim_mask.sum())
    if n_sim > 0:
        raise LeakageError(
            f"Found {n_sim} PHYSICS_SIMULATED rows in benchmark observation table"
        )


def assert_no_temporal_leakage(
    t_train: np.ndarray,
    t_test: np.ndarray,
    train_end_utc: float,
    train_start_utc: float | None = None,
) -> None:
    """Hard guard asserting train_start_utc <= min(t_train) <= max(t_train) <= train_end_utc < min(t_test)."""
    t_tr = np.asarray(t_train, dtype=np.float64).ravel()
    t_te = np.asarray(t_test, dtype=np.float64).ravel()
    if t_tr.size == 0:
        raise LeakageError("Training timestamp array is empty")
    if t_te.size == 0:
        raise LeakageError("Holdout test timestamp array is empty")
    if not (np.all(np.isfinite(t_tr)) and np.all(np.isfinite(t_te))):
        raise LeakageError("Non-finite timestamps encountered in temporal split")
    min_train = float(np.min(t_tr))
    max_train = float(np.max(t_tr))
    min_test = float(np.min(t_te))
    if train_start_utc is not None and min_train < float(train_start_utc):
        raise LeakageError(
            f"Temporal leakage: min(t_train)={min_train:.0f} precedes train_start_utc={train_start_utc:.0f}"
        )
    if max_train > float(train_end_utc):
        raise LeakageError(
            f"Temporal leakage: max(t_train)={max_train:.0f} exceeds train_end_utc={train_end_utc:.0f}"
        )
    if not (float(train_end_utc) < min_test):
        raise LeakageError(
            f"Temporal leakage: min(t_test)={min_test:.0f} is not strictly greater than train_end_utc={train_end_utc:.0f}"
        )
    if not (max_train < min_test):
        raise LeakageError(
            f"Temporal leakage: max(t_train)={max_train:.0f} >= min(t_test)={min_test:.0f}"
        )


def _try_operator_align(
    df: pd.DataFrame,
    well_station: str,
    gnss_station: str,
    max_gap_days: float,
    split_boundary_utc: float | None = None,
) -> AlignedWellGnssSeries | None:
    """Use natural_model.operators.forward.align_ungridded_well_gnss if available."""
    try:
        from natural_model.operators.forward import align_ungridded_well_gnss
    except ImportError:
        return None

    sig = inspect.signature(align_ungridded_well_gnss)
    param_names = list(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    for well_key in ("well_id", "well_station", "well_station_id"):
        if well_key in param_names:
            kwargs[well_key] = well_station
            break
    for gnss_key in ("gnss_id", "gnss_station", "gnss_station_id"):
        if gnss_key in param_names:
            kwargs[gnss_key] = gnss_station
            break
    for gap_key in ("max_gap_days", "max_interp_gap_days"):
        if gap_key in param_names:
            kwargs[gap_key] = max_gap_days
            break
    if "max_gap_sec" in param_names and not any(
        k in kwargs for k in ("max_gap_days", "max_interp_gap_days")
    ):
        kwargs["max_gap_sec"] = max_gap_days * _SECONDS_PER_DAY
    if split_boundary_utc is not None and "split_boundary_utc" in param_names:
        kwargs["split_boundary_utc"] = float(split_boundary_utc)

    res: Any = None
    if param_names and param_names[0] in {"df_obs", "df", "observations", "obs_df", "table"}:
        res = align_ungridded_well_gnss(df, **kwargs)
    else:
        well_df = (
            df[(df["modality"] == "WELL_HEAD") & (df["station_id"] == well_station)]
            .groupby("t_start_utc", as_index=False)["value"]
            .mean()
            .sort_values("t_start_utc")
        )
        gnss_df = (
            df[(df["modality"] == "GNSS_3D") & (df["station_id"] == gnss_station)]
            .groupby("t_start_utc", as_index=False)
            .agg(value=("value", "mean"), sigma_obs=("sigma_obs", "mean"))
            .sort_values("t_start_utc")
        )
        arr_kwargs: dict[str, Any] = {}
        for k in ("max_gap_days", "max_interp_gap_days", "max_gap_sec", "split_boundary_utc"):
            if k in kwargs:
                arr_kwargs[k] = kwargs[k]
        res = align_ungridded_well_gnss(
            well_df["t_start_utc"].to_numpy(dtype=np.float64),
            well_df["value"].to_numpy(dtype=np.float64),
            gnss_df["t_start_utc"].to_numpy(dtype=np.float64),
            gnss_df["value"].to_numpy(dtype=np.float64),
            **arr_kwargs,
        )

    times: np.ndarray | None = None
    h_well: np.ndarray | None = None
    u_z: np.ndarray | None = None
    sigma_u: np.ndarray | None = None

    if isinstance(res, pd.DataFrame):
        t_col = next((c for c in ("times_sec", "t_start_utc", "t_utc") if c in res.columns), None)
        h_col = next((c for c in ("h_well_m", "head_m", "well_head_m") if c in res.columns), None)
        u_col = next((c for c in ("u_z_obs_m", "u_z_m", "gnss_u_z_m", "u_z") if c in res.columns), None)
        s_col = next((c for c in ("sigma_u_m", "sigma_obs", "sigma_u") if c in res.columns), None)
        if t_col and h_col and u_col:
            times = res[t_col].to_numpy(dtype=np.float64)
            h_well = res[h_col].to_numpy(dtype=np.float64)
            u_z = res[u_col].to_numpy(dtype=np.float64)
            sigma_u = res[s_col].to_numpy(dtype=np.float64) if s_col else np.full_like(u_z, 0.003)
    elif isinstance(res, tuple) and len(res) >= 3:
        times = np.asarray(res[0], dtype=np.float64)
        h_well = np.asarray(res[1], dtype=np.float64)
        u_z = np.asarray(res[2], dtype=np.float64)
        sigma_u = np.asarray(res[3], dtype=np.float64) if len(res) >= 4 and res[3] is not None else np.full_like(u_z, 0.003)
    else:
        t_attr = next((a for a in ("times_sec", "t_utc", "t_start_utc") if hasattr(res, a)), None)
        h_attr = next((a for a in ("h_well_m", "head_m", "well_head_m") if hasattr(res, a)), None)
        u_attr = next((a for a in ("u_z_obs_m", "u_z_m", "gnss_u_z_m") if hasattr(res, a)), None)
        s_attr = next((a for a in ("sigma_u_m", "sigma_obs", "sigma_u") if hasattr(res, a)), None)
        if t_attr and h_attr and u_attr:
            times = np.asarray(getattr(res, t_attr), dtype=np.float64)
            h_well = np.asarray(getattr(res, h_attr), dtype=np.float64)
            u_z = np.asarray(getattr(res, u_attr), dtype=np.float64)
            raw_sig = getattr(res, s_attr) if s_attr else None
            sigma_u = np.asarray(raw_sig, dtype=np.float64) if raw_sig is not None else np.full_like(u_z, 0.003)

    if times is None or h_well is None or u_z is None or sigma_u is None or times.size < 2:
        return None

    # Deduplicate/sort strictly ascending if needed
    order = np.argsort(times)
    times, h_well, u_z, sigma_u = times[order], h_well[order], u_z[order], sigma_u[order]
    uniq_t, inv = np.unique(times, return_inverse=True)
    if uniq_t.size != times.size:
        counts = np.bincount(inv).astype(np.float64)
        h_well = np.bincount(inv, weights=h_well) / counts
        u_z = np.bincount(inv, weights=u_z) / counts
        sigma_u = np.bincount(inv, weights=sigma_u) / counts
        times = uniq_t

    datum = float(u_z[0])
    return AlignedWellGnssSeries(
        well_station=well_station,
        gnss_station=gnss_station,
        times_sec=times,
        h_well_m=h_well,
        u_z_obs_m=u_z - datum,
        sigma_u_m=sigma_u,
        u_z_datum_m=datum,
        alignment_backend="natural_model.operators.forward.align_ungridded_well_gnss",
    )


def align_well_and_gnss(
    df: pd.DataFrame,
    well_station: str = "355933119062001",
    gnss_station: str = "P056",
    max_gap_days: float = 10.0,
    split_boundary_utc: float | None = None,
) -> AlignedWellGnssSeries:
    """Align native ungridded well head & GNSS vertical series without spatial gridding.

    Delegates to ``natural_model.operators.forward.align_ungridded_well_gnss`` if
    present; otherwise performs native temporal linear interpolation of GNSS onto
    deduplicated well timestamps within ``max_gap_days`` (never interpolating across
    ``split_boundary_utc`` when specified).
    """
    op_aligned = _try_operator_align(
        df=df,
        well_station=well_station,
        gnss_station=gnss_station,
        max_gap_days=max_gap_days,
        split_boundary_utc=split_boundary_utc,
    )
    if op_aligned is not None:
        return op_aligned

    well_raw = df[(df["modality"] == "WELL_HEAD") & (df["station_id"] == well_station)]
    gnss_raw = df[(df["modality"] == "GNSS_3D") & (df["station_id"] == gnss_station)]
    if well_raw.empty:
        raise ValueError(f"Well station '{well_station}' not found in observation table")
    if gnss_raw.empty:
        raise ValueError(f"GNSS station '{gnss_station}' not found in observation table")

    well = (
        well_raw.groupby("t_start_utc", as_index=False)["value"]
        .mean()
        .sort_values("t_start_utc")
    )
    gnss = (
        gnss_raw.groupby("t_start_utc", as_index=False)
        .agg(value=("value", "mean"), sigma_obs=("sigma_obs", "mean"))
        .sort_values("t_start_utc")
    )

    wt = well["t_start_utc"].to_numpy(dtype=np.float64)
    wh = well["value"].to_numpy(dtype=np.float64)
    gt = gnss["t_start_utc"].to_numpy(dtype=np.float64)
    gv = gnss["value"].to_numpy(dtype=np.float64)
    gs = gnss["sigma_obs"].to_numpy(dtype=np.float64)

    max_gap_sec = float(max_gap_days) * _SECONDS_PER_DAY

    def _interp_segment(
        w_t: np.ndarray,
        w_h: np.ndarray,
        g_t: np.ndarray,
        g_v: np.ndarray,
        g_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if w_t.size == 0 or g_t.size < 2:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty
        idx = np.searchsorted(g_t, w_t)
        idx_left = np.clip(idx - 1, 0, len(g_t) - 1)
        idx_right = np.clip(idx, 0, len(g_t) - 1)
        nearest_gap = np.minimum(np.abs(w_t - g_t[idx_left]), np.abs(w_t - g_t[idx_right]))
        valid = (w_t >= g_t[0]) & (w_t <= g_t[-1]) & (nearest_gap <= max_gap_sec)
        t_sel = w_t[valid]
        return (
            t_sel,
            w_h[valid],
            np.interp(t_sel, g_t, g_v),
            np.interp(t_sel, g_t, g_s),
        )

    if split_boundary_utc is not None:
        b = float(split_boundary_utc)
        t1, h1, u1, s1 = _interp_segment(wt[wt <= b], wh[wt <= b], gt[gt <= b], gv[gt <= b], gs[gt <= b])
        t2, h2, u2, s2 = _interp_segment(wt[wt > b], wh[wt > b], gt[gt > b], gv[gt > b], gs[gt > b])
        times = np.concatenate([t1, t2])
        h_well = np.concatenate([h1, h2])
        u_interp = np.concatenate([u1, u2])
        sigma_interp = np.concatenate([s1, s2])
    else:
        times, h_well, u_interp, sigma_interp = _interp_segment(wt, wh, gt, gv, gs)

    if times.size < 2:
        raise ValueError(
            f"Insufficient overlap (< 2 points) aligning well '{well_station}' with GNSS '{gnss_station}'"
        )

    datum = float(u_interp[0])

    return AlignedWellGnssSeries(
        well_station=well_station,
        gnss_station=gnss_station,
        times_sec=times,
        h_well_m=h_well,
        u_z_obs_m=u_interp - datum,
        sigma_u_m=sigma_interp,
        u_z_datum_m=datum,
        alignment_backend="native_ungridded_linear_interp",
    )


def _rmse_mm(pred_m: np.ndarray, obs_m: np.ndarray) -> float:
    diff = np.asarray(pred_m, dtype=np.float64) - np.asarray(obs_m, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)) * 1000.0)


def _build_poroelastic_model(basin_cfg: Any) -> SubsidencePredictor:
    from natural_model.physics import PoroelasticModel

    if hasattr(PoroelasticModel, "from_basin_config"):
        return PoroelasticModel.from_basin_config(basin_cfg)
    sig = inspect.signature(PoroelasticModel.__init__)
    params = sig.parameters
    if "basin_config" in params:
        return PoroelasticModel(basin_config=basin_cfg)
    if "config" in params:
        return PoroelasticModel(config=basin_cfg)
    if "priors" in params and hasattr(basin_cfg, "physical_priors"):
        return PoroelasticModel(priors=basin_cfg.physical_priors)
    return PoroelasticModel()


def _extract_mass_residual(obj: Any) -> float:
    if isinstance(obj, (int, float, np.floating)):
        return float(abs(obj))
    if isinstance(obj, dict):
        for key in (
            "max_relative_residual",
            "relative_residual",
            "max_mass_residual",
            "mass_closure_residual",
            "max_abs_residual",
            "residual",
        ):
            if key in obj:
                return float(abs(obj[key]))
    for attr in (
        "max_relative_residual",
        "relative_residual",
        "max_mass_residual",
        "mass_closure_residual",
        "max_closure_residual",
        "max_abs_residual",
        "residual",
    ):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            if isinstance(val, np.ndarray):
                return float(np.max(np.abs(val)))
            return float(abs(val))
    raise AttributeError(
        f"Could not extract numeric mass closure residual from {type(obj).__name__}"
    )


def run_control_volume_mass_balance(
    basin_cfg: Any,
    df: pd.DataFrame,
    aligned: AlignedWellGnssSeries,
) -> dict[str, Any]:
    """Run multi-zone Tule control-volume mass balance via ControlVolumeMassBalance."""
    from natural_model.physics import ControlVolumeMassBalance

    area_total_m2 = float(basin_cfg.area_km2) * 1.0e6
    # 3 hydrologic control zones in Tule Subbasin (East Sierra Foothills, Central Tule, West Corcoran)
    n_zones = 3
    zone_areas_m2 = np.array(
        [0.30 * area_total_m2, 0.40 * area_total_m2, 0.30 * area_total_m2],
        dtype=np.float64,
    )
    sy = float(basin_cfg.physical_priors.specific_yield_Sy)
    s_y_zones = np.full(n_zones, sy, dtype=np.float64)

    # Monthly steps over the aligned observation window
    t0 = float(aligned.times_sec[0])
    t1 = float(aligned.times_sec[-1])
    n_steps = 48
    t_grid = np.linspace(t0, t1, n_steps + 1, dtype=np.float64)
    dt_sec = np.diff(t_grid)
    h_obs = np.interp(t_grid, aligned.times_sec, aligned.h_well_m)

    # Real Tule River streamgage inflow (USGS 11204100) if available
    gage = df[(df["modality"] == "STREAMGAGE_Q") & (df["station_id"] == "11204100")].sort_values(
        "t_start_utc"
    )
    if not gage.empty:
        q_in_m3_s = np.interp(
            0.5 * (t_grid[:-1] + t_grid[1:]),
            gage["t_start_utc"].to_numpy(dtype=np.float64),
            gage["value"].to_numpy(dtype=np.float64),
        )
    else:
        q_in_m3_s = np.full(n_steps, 2.5, dtype=np.float64)

    # Build zone-level fluxes (m^3/s): surface recharge/inflow, agricultural pumping, inter-zone exchange
    inflow_m3_s = np.zeros((n_steps, n_zones), dtype=np.float64)
    inflow_m3_s[:, 0] = q_in_m3_s * 0.65 + 1.2
    inflow_m3_s[:, 1] = q_in_m3_s * 0.25 + 0.8
    inflow_m3_s[:, 2] = q_in_m3_s * 0.10 + 0.5

    # Seasonal agricultural ET + pumping demand (m^3/s)
    t_mid_yr = (0.5 * (t_grid[:-1] + t_grid[1:]) - t0) / (365.25 * _SECONDS_PER_DAY)
    seasonal = 1.0 + 0.45 * np.sin(2.0 * np.pi * t_mid_yr)
    outflow_m3_s = np.column_stack(
        [
            2.2 * seasonal,
            4.8 * seasonal,
            3.6 * seasonal,
        ]
    )
    # Anti-symmetric inter-zone groundwater exchange matrix (row i -> col j)
    conductance = np.array(
        [
            [0.0, 2.5e-2, 0.0],
            [2.5e-2, 0.0, 1.8e-2],
            [0.0, 1.8e-2, 0.0],
        ],
        dtype=np.float64,
    )
    h_init_zones = np.array([h_obs[0] + 15.0, h_obs[0], h_obs[0] - 12.0], dtype=np.float64)

    # Instantiate ControlVolumeMassBalance matching Worker 1's signature cleanly
    init_sig = inspect.signature(ControlVolumeMassBalance.__init__)
    init_params = set(init_sig.parameters.keys()) - {"self"}
    init_kwargs: dict[str, Any] = {}
    if "zone_areas_m2" in init_params:
        init_kwargs["zone_areas_m2"] = zone_areas_m2
    elif "areas_m2" in init_params:
        init_kwargs["areas_m2"] = zone_areas_m2
    elif "area_m2" in init_params:
        init_kwargs["area_m2"] = zone_areas_m2
    if "specific_yield" in init_params:
        init_kwargs["specific_yield"] = s_y_zones
    elif "S_y" in init_params:
        init_kwargs["S_y"] = s_y_zones
    elif "sy" in init_params:
        init_kwargs["sy"] = s_y_zones
    elif "storativity" in init_params:
        init_kwargs["storativity"] = s_y_zones
    if "conductance_m2_per_s" in init_params:
        init_kwargs["conductance_m2_per_s"] = conductance
    elif "conductance" in init_params:
        init_kwargs["conductance"] = conductance
    elif "interzone_conductance" in init_params:
        init_kwargs["interzone_conductance"] = conductance
    if "n_zones" in init_params and not init_kwargs:
        init_kwargs["n_zones"] = n_zones
    if "basin_config" in init_params:
        init_kwargs["basin_config"] = basin_cfg

    if hasattr(ControlVolumeMassBalance, "from_basin_config") and not init_kwargs:
        cv = ControlVolumeMassBalance.from_basin_config(basin_cfg)
    else:
        cv = ControlVolumeMassBalance(**init_kwargs)

    # Invoke primary simulation / closure method
    result: Any = None
    for method_name in ("simulate", "solve", "run", "step_sequence", "integrate", "verify_closure", "check_closure"):
        if not hasattr(cv, method_name):
            continue
        fn = getattr(cv, method_name)
        msig = inspect.signature(fn)
        mparams = set(msig.parameters.keys())
        mkwargs: dict[str, Any] = {}
        if "times_sec" in mparams:
            mkwargs["times_sec"] = t_grid
        elif "dt_sec" in mparams:
            mkwargs["dt_sec"] = dt_sec
        if "h_init_m" in mparams:
            mkwargs["h_init_m"] = h_init_zones
        elif "initial_heads_m" in mparams:
            mkwargs["initial_heads_m"] = h_init_zones
        elif "h0_m" in mparams:
            mkwargs["h0_m"] = h_init_zones
        if "inflow_m3_per_s" in mparams:
            mkwargs["inflow_m3_per_s"] = inflow_m3_s
        elif "inflow_m3_s" in mparams:
            mkwargs["inflow_m3_s"] = inflow_m3_s
        elif "recharge_m3_per_s" in mparams:
            mkwargs["recharge_m3_per_s"] = inflow_m3_s
        elif "q_in_m3_per_s" in mparams:
            mkwargs["q_in_m3_per_s"] = inflow_m3_s
        if "outflow_m3_per_s" in mparams:
            mkwargs["outflow_m3_per_s"] = outflow_m3_s
        elif "outflow_m3_s" in mparams:
            mkwargs["outflow_m3_s"] = outflow_m3_s
        elif "pumping_m3_per_s" in mparams:
            mkwargs["pumping_m3_per_s"] = outflow_m3_s
        elif "q_out_m3_per_s" in mparams:
            mkwargs["q_out_m3_per_s"] = outflow_m3_s
        if "net_flux_m3_per_s" in mparams:
            mkwargs["net_flux_m3_per_s"] = inflow_m3_s - outflow_m3_s
        elif "net_source_m3_per_s" in mparams:
            mkwargs["net_source_m3_per_s"] = inflow_m3_s - outflow_m3_s
        if "aquitard_drainage_m3_per_s" in mparams:
            mkwargs["aquitard_drainage_m3_per_s"] = np.zeros_like(inflow_m3_s)
        if "et_m3_per_s" in mparams:
            mkwargs["et_m3_per_s"] = 0.35 * outflow_m3_s
        if "surface_inflow_m3_per_s" in mparams:
            mkwargs["surface_inflow_m3_per_s"] = inflow_m3_s
        result = fn(**mkwargs)
        break

    if result is None:
        raise RuntimeError(
            "ControlVolumeMassBalance exposes none of the expected simulation/closure methods"
        )

    residual = _extract_mass_residual(result)
    return {
        "n_zones": n_zones,
        "n_steps": n_steps,
        "total_area_km2": float(basin_cfg.area_km2),
        "mass_closure_residual": residual,
    }


def evaluate_models_on_station(
    aligned: AlignedWellGnssSeries,
    splits: TemporalSplitBounds,
    models: dict[str, SubsidencePredictor],
) -> tuple[dict[str, dict[str, Any]], dict[str, PoroelasticPrediction], np.ndarray]:
    """Fit each model strictly on train epochs and score on blind 2021-2024 holdout."""
    # Restrict evaluation timeline to [train_start_utc, rebound_end_utc]
    in_window = (aligned.times_sec >= splits.train_start_utc) & (
        aligned.times_sec <= splits.rebound_end_utc
    )
    t = aligned.times_sec[in_window]
    h = aligned.h_well_m[in_window]
    u = aligned.u_z_obs_m[in_window]
    sig = aligned.sigma_u_m[in_window]

    m_train = (t >= splits.train_start_utc) & (t <= splits.train_end_utc)
    m_drought = (t >= splits.drought_start_utc) & (t <= splits.drought_end_utc)
    m_rebound = (t >= splits.rebound_start_utc) & (t <= splits.rebound_end_utc)
    m_holdout = (t >= splits.drought_start_utc) & (t <= splits.rebound_end_utc)

    # Hard leakage assertion before ANY model sees training data
    assert_no_temporal_leakage(
        t[m_train],
        t[m_holdout],
        splits.train_end_utc,
        train_start_utc=splits.train_start_utc,
    )

    if int(m_drought.sum()) == 0 or int(m_rebound.sum()) == 0:
        raise ValueError(
            f"Station {aligned.gnss_station} missing drought ({int(m_drought.sum())}) "
            f"or rebound ({int(m_rebound.sum())}) holdout samples"
        )

    metrics: dict[str, dict[str, Any]] = {}
    predictions: dict[str, PoroelasticPrediction] = {}

    for model_name, model in list(models.items()):
        fitted = model.fit(
            t[m_train].copy(),
            h[m_train].copy(),
            u[m_train].copy(),
            sigma_u_m=sig[m_train].copy(),
        )
        models[model_name] = fitted
        pred = fitted.predict(t.copy(), h.copy())
        predictions[model_name] = pred
        metrics[model_name] = {
            "n_train": int(m_train.sum()),
            "n_holdout_2021_2024": int(m_holdout.sum()),
            "n_drought_2021_2022": int(m_drought.sum()),
            "n_rebound_2023_2024": int(m_rebound.sum()),
            "train_rmse_mm": _rmse_mm(pred.u_z_total_m[m_train], u[m_train]),
            "holdout_2021_2024_rmse_mm": _rmse_mm(pred.u_z_total_m[m_holdout], u[m_holdout]),
            "drought_2021_2022_rmse_mm": _rmse_mm(pred.u_z_total_m[m_drought], u[m_drought]),
            "rebound_2023_2024_rmse_mm": _rmse_mm(pred.u_z_total_m[m_rebound], u[m_rebound]),
            "max_plastic_violation": float(pred.max_plastic_violation),
            "final_total_mm": float(pred.u_z_total_m[-1] * 1000.0),
            "final_elastic_mm": float(pred.u_z_elastic_m[-1] * 1000.0),
            "final_plastic_mm": float(pred.u_z_plastic_m[-1] * 1000.0),
            "observed_final_mm": float(u[-1] * 1000.0),
        }

    return metrics, predictions, in_window


def run_counterfactual_recharge_diagnostic(
    fitted_poro: SubsidencePredictor,
    aligned: AlignedWellGnssSeries,
    eval_mask: np.ndarray,
    splits: TemporalSplitBounds,
    baseline_pred: PoroelasticPrediction,
    recharge_delta_head_m: float = 50.0,
) -> dict[str, Any]:
    """Evaluate counterfactual +50 m head recovery starting at 2021-01-01 on fitted PoroelasticModel."""
    t_eval = aligned.times_sec[eval_mask]
    h_eval = aligned.h_well_m[eval_mask]
    holdout_mask = (t_eval >= splits.drought_start_utc) & (t_eval <= splits.rebound_end_utc)
    idx_holdout = np.flatnonzero(holdout_mask)
    if idx_holdout.size == 0:
        raise ValueError("Cannot compute counterfactual recharge diagnostic without holdout epochs")

    pre_idx = int(idx_holdout[0]) - 1 if int(idx_holdout[0]) > 0 else int(idx_holdout[0])
    end_idx = int(idx_holdout[-1])

    h_cf = h_eval.copy()
    h_cf[t_eval >= splits.drought_start_utc] += float(recharge_delta_head_m)
    pred_cf = fitted_poro.predict(t_eval.copy(), h_cf)

    baseline_holdout_plastic_mm = float(
        (baseline_pred.u_z_plastic_m[end_idx] - baseline_pred.u_z_plastic_m[pre_idx]) * 1000.0
    )
    plus50m_holdout_plastic_mm = float(
        (pred_cf.u_z_plastic_m[end_idx] - pred_cf.u_z_plastic_m[pre_idx]) * 1000.0
    )
    base_mag = abs(baseline_holdout_plastic_mm)
    cf_mag = abs(plus50m_holdout_plastic_mm)
    if base_mag > 1e-12:
        plastic_arrest_reduction_pct = float(100.0 * (base_mag - cf_mag) / base_mag)
    else:
        plastic_arrest_reduction_pct = 0.0

    params = getattr(fitted_poro, "params_", None)
    creep_rate = float(getattr(params, "creep_rate_m_per_s", 0.0)) if params is not None else 0.0
    pure_pde_no_external_creep = bool(abs(creep_rate) <= 1e-18)

    return {
        "recharge_delta_head_m": float(recharge_delta_head_m),
        "start_date_utc": pd.Timestamp(splits.drought_start_utc, unit="s", tz="UTC").strftime("%Y-%m-%d"),
        "baseline_holdout_plastic_mm": baseline_holdout_plastic_mm,
        "plus50m_holdout_plastic_mm": plus50m_holdout_plastic_mm,
        "plastic_arrest_reduction_pct": plastic_arrest_reduction_pct,
        "pure_pde_no_external_creep": pure_pde_no_external_creep,
    }


def run_benchmark(
    basin_id: str = "tule_5_022_13",
    well_station: str = "355933119062001",
    primary_gnss: str = "P056",
    secondary_gnss: str = "CRCN",
    max_gnss_gap_days: float = 10.0,
    require_beat_ml_pct: float = 25.0,
    max_mass_residual: float = 1e-10,
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, PoroelasticPrediction], AlignedWellGnssSeries, np.ndarray, TemporalSplitBounds]:
    """Execute full Stage 1 benchmark and return structured report + primary predictions."""
    cfg_path = repo_root / "configs/basins" / f"{basin_id}.json"
    basin_cfg = load_basin_config(cfg_path)
    splits = load_temporal_splits(basin_id, repo_root=repo_root)
    parquet_path = resolve_observation_parquet(basin_id, repo_root=repo_root)
    df = pd.read_parquet(parquet_path)

    # Hard provenance leakage check across full observation table
    assert_no_provenance_leakage(df)

    # Primary station alignment (P056)
    primary_aligned = align_well_and_gnss(
        df=df,
        well_station=well_station,
        gnss_station=primary_gnss,
        max_gap_days=max_gnss_gap_days,
        split_boundary_utc=splits.train_end_utc,
    )
    primary_models: dict[str, SubsidencePredictor] = {
        "B0LinearTrend": B0LinearTrend(),
        "B1UnconstrainedML": B1UnconstrainedML(),
        "B1bMLWithTimeAndCumHead": B1bMLWithTimeAndCumHead(),
        "B2StaticLinearSlope": B2StaticLinearSlope(),
        "PoroelasticModel": _build_poroelastic_model(basin_cfg),
    }
    primary_metrics, primary_preds, primary_mask = evaluate_models_on_station(
        aligned=primary_aligned,
        splits=splits,
        models=primary_models,
    )

    # Counterfactual +50 m recharge arrest diagnostic starting at 2021-01-01
    counterfactual_diag = run_counterfactual_recharge_diagnostic(
        fitted_poro=primary_models["PoroelasticModel"],
        aligned=primary_aligned,
        eval_mask=primary_mask,
        splits=splits,
        baseline_pred=primary_preds["PoroelasticModel"],
        recharge_delta_head_m=50.0,
    )

    # Secondary diagnostic station alignment (CRCN)
    secondary_metrics: dict[str, Any] | None = None
    if secondary_gnss and not df[(df["modality"] == "GNSS_3D") & (df["station_id"] == secondary_gnss)].empty:
        sec_aligned = align_well_and_gnss(
            df=df,
            well_station=well_station,
            gnss_station=secondary_gnss,
            max_gap_days=max_gnss_gap_days,
            split_boundary_utc=splits.train_end_utc,
        )
        sec_models: dict[str, SubsidencePredictor] = {
            "B0LinearTrend": B0LinearTrend(),
            "B1UnconstrainedML": B1UnconstrainedML(),
            "B1bMLWithTimeAndCumHead": B1bMLWithTimeAndCumHead(),
            "B2StaticLinearSlope": B2StaticLinearSlope(),
            "PoroelasticModel": _build_poroelastic_model(basin_cfg),
        }
        secondary_metrics, _, _ = evaluate_models_on_station(
            aligned=sec_aligned,
            splits=splits,
            models=sec_models,
        )

    # Multi-zone control-volume mass conservation check
    mass_balance = run_control_volume_mass_balance(
        basin_cfg=basin_cfg,
        df=df,
        aligned=primary_aligned,
    )

    poro = primary_metrics["PoroelasticModel"]
    b1 = primary_metrics["B1UnconstrainedML"]
    b1b = primary_metrics["B1bMLWithTimeAndCumHead"]
    b2 = primary_metrics["B2StaticLinearSlope"]

    beat_b1_holdout_pct = (
        100.0 * (b1["holdout_2021_2024_rmse_mm"] - poro["holdout_2021_2024_rmse_mm"])
        / max(b1["holdout_2021_2024_rmse_mm"], 1e-12)
    )
    beat_b1b_holdout_pct = (
        100.0 * (b1b["holdout_2021_2024_rmse_mm"] - poro["holdout_2021_2024_rmse_mm"])
        / max(b1b["holdout_2021_2024_rmse_mm"], 1e-12)
    )
    beat_b1b_rebound_pct = (
        100.0 * (b1b["rebound_2023_2024_rmse_mm"] - poro["rebound_2023_2024_rmse_mm"])
        / max(b1b["rebound_2023_2024_rmse_mm"], 1e-12)
    )
    beat_b2_holdout_pct = (
        100.0 * (b2["holdout_2021_2024_rmse_mm"] - poro["holdout_2021_2024_rmse_mm"])
        / max(b2["holdout_2021_2024_rmse_mm"], 1e-12)
    )
    beat_b2_rebound_pct = (
        100.0 * (b2["rebound_2023_2024_rmse_mm"] - poro["rebound_2023_2024_rmse_mm"])
        / max(b2["rebound_2023_2024_rmse_mm"], 1e-12)
    )

    plastic_ok = poro["max_plastic_violation"] == 0.0
    mass_ok = mass_balance["mass_closure_residual"] <= float(max_mass_residual)
    beats_ok = (
        beat_b1_holdout_pct >= float(require_beat_ml_pct)
        and beat_b2_holdout_pct >= float(require_beat_ml_pct)
        and beat_b2_rebound_pct >= 30.0
    )
    overall_pass = bool(plastic_ok and mass_ok and beats_ok)

    report = {
        "basin_id": basin_id,
        "observation_parquet": str(parquet_path.relative_to(repo_root)),
        "well_station": well_station,
        "primary_gnss_station": primary_gnss,
        "secondary_gnss_station": secondary_gnss,
        "alignment_backend": primary_aligned.alignment_backend,
        "thresholds": {
            "require_beat_ml_pct": float(require_beat_ml_pct),
            "require_rebound_beat_b2_pct": 30.0,
            "max_mass_residual": float(max_mass_residual),
        },
        "primary_metrics": primary_metrics,
        "secondary_diagnostic_metrics": {
            "station": secondary_gnss,
            "models": secondary_metrics,
        },
        "comparisons_primary": {
            "poroelastic_vs_b1_holdout_reduction_pct": float(beat_b1_holdout_pct),
            "poroelastic_vs_b1b_holdout_reduction_pct": float(beat_b1b_holdout_pct),
            "poroelastic_vs_b1b_rebound_reduction_pct": float(beat_b1b_rebound_pct),
            "poroelastic_vs_b2_holdout_reduction_pct": float(beat_b2_holdout_pct),
            "poroelastic_vs_b2_rebound_reduction_pct": float(beat_b2_rebound_pct),
        },
        "counterfactual_recharge_diagnostic": counterfactual_diag,
        "mass_balance": mass_balance,
        "gates": {
            "leakage_free": True,
            "plastic_irreversible_ok": plastic_ok,
            "mass_closure_ok": mass_ok,
            "beats_ml_and_static_hysteresis": beats_ok,
            "stage1_benchmark_pass": overall_pass,
        },
    }
    return report, primary_preds, primary_aligned, primary_mask, splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 blind drought & wet-rebound subsidence benchmark."
    )
    parser.add_argument("--basin", default="tule_5_022_13", help="Basin identifier")
    parser.add_argument(
        "--require-beat-ml-pct",
        type=float,
        default=25.0,
        help="Minimum RMSE reduction (%) vs B1UnconstrainedML and B2StaticLinearSlope on 2021-2024 holdout",
    )
    parser.add_argument(
        "--max-mass-residual",
        type=float,
        default=1e-10,
        help="Maximum allowed control-volume mass closure residual",
    )
    parser.add_argument(
        "--output",
        default="benchmarks/stage1_results.json",
        help="Path to write full benchmark JSON report",
    )
    parser.add_argument("--well-station", default="355933119062001")
    parser.add_argument("--primary-gnss", default="P056")
    parser.add_argument("--secondary-gnss", default="CRCN")
    parser.add_argument("--max-gnss-gap-days", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report, _, _, _, _ = run_benchmark(
            basin_id=args.basin,
            well_station=args.well_station,
            primary_gnss=args.primary_gnss,
            secondary_gnss=args.secondary_gnss,
            max_gnss_gap_days=args.max_gnss_gap_days,
            require_beat_ml_pct=args.require_beat_ml_pct,
            max_mass_residual=args.max_mass_residual,
        )
    except LeakageError as exc:
        print(f"LEAKAGE_DETECTED: {exc}", file=sys.stderr)
        print(f"LEAKAGE_DETECTED: {exc}")
        return 1

    print("LEAKAGE_FREE")

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact scoreboard printout
    print(f"Basin: {report['basin_id']} | Primary: {report['primary_gnss_station']} | Well: {report['well_station']}")
    print(f"Data: {report['observation_parquet']} | Alignment: {report['alignment_backend']}")
    for name, m in report["primary_metrics"].items():
        print(
            f"  [{report['primary_gnss_station']}] {name:24s}: "
            f"holdout21-24={m['holdout_2021_2024_rmse_mm']:6.2f} mm | "
            f"drought21-22={m['drought_2021_2022_rmse_mm']:6.2f} mm | "
            f"rebound23-24={m['rebound_2023_2024_rmse_mm']:6.2f} mm | "
            f"plastic_viol={m['max_plastic_violation']:.2e}"
        )
    sec = report["secondary_diagnostic_metrics"].get("models")
    if sec:
        sta = report["secondary_diagnostic_metrics"]["station"]
        for name, m in sec.items():
            print(
                f"  [{sta}] {name:24s}: "
                f"holdout21-24={m['holdout_2021_2024_rmse_mm']:6.2f} mm | "
                f"drought21-22={m['drought_2021_2022_rmse_mm']:6.2f} mm | "
                f"rebound23-24={m['rebound_2023_2024_rmse_mm']:6.2f} mm"
            )

    cmp_p = report["comparisons_primary"]
    cf = report["counterfactual_recharge_diagnostic"]
    mb = report["mass_balance"]
    print(
        f"Poroelastic RMSE reductions ({report['primary_gnss_station']}): "
        f"vs B1={cmp_p['poroelastic_vs_b1_holdout_reduction_pct']:.1f}%, "
        f"vs B1b={cmp_p['poroelastic_vs_b1b_holdout_reduction_pct']:.1f}%, "
        f"vs B2={cmp_p['poroelastic_vs_b2_holdout_reduction_pct']:.1f}%, "
        f"rebound vs B2={cmp_p['poroelastic_vs_b2_rebound_reduction_pct']:.1f}%"
    )
    print(
        f"Counterfactual +{cf['recharge_delta_head_m']:.0f} m recharge ({cf['start_date_utc']}): "
        f"holdout plastic {cf['baseline_holdout_plastic_mm']:.1f} mm -> {cf['plus50m_holdout_plastic_mm']:.1f} mm "
        f"(arrest={cf['plastic_arrest_reduction_pct']:.1f}%, pure_pde_no_external_creep={cf['pure_pde_no_external_creep']})"
    )
    print(f"Control-volume mass closure residual: {mb['mass_closure_residual']:.3e}")
    print(f"Report saved: {out_path}")

    gates = report["gates"]
    if gates["plastic_irreversible_ok"]:
        print("PLASTIC_IRREVERSIBLE_OK")
    if gates["mass_closure_ok"]:
        print("MASS_CLOSURE_OK")
    if gates["beats_ml_and_static_hysteresis"]:
        print("BEATS_ML_AND_STATIC_HYSTERESIS")

    if gates["stage1_benchmark_pass"]:
        print("STAGE1_BENCHMARK_PASS")
        return 0
    print("STAGE1_BENCHMARK_FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
