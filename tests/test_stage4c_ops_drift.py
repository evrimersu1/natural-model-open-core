"""Open-core Stage 4 Option C tests: causal drift detection, step QC, and watermarked refresh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.run_stage4c_drift_benchmark import run_stage4c_drift_benchmark
from natural_model.ops import (
    DriftSeverity,
    detect_basin_drift,
    detect_gnss_station_drift,
    detect_insar_zone_drift,
    parse_as_of_utc,
    refresh_all_basins,
    refresh_basin,
    remove_causal_antenna_steps,
)
from natural_model.ops.refresh import _fingerprint_dataframe, _resolve_basin_parquet

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_causal_step_qc_removes_permanent_offset_but_ignores_transient_spike() -> None:
    """Permanent +500 mm antenna offset is removed; 3-day transient multipath glitch is untouched."""
    t_days = np.arange(0, 120, dtype=np.float64)
    t_sec = t_days * 86400.0
    u_perm = -0.0001 * t_days
    u_perm[50:] += 0.50  # permanent +500 mm step

    cleaned, n_steps = remove_causal_antenna_steps(t_sec, u_perm)
    assert n_steps == 1
    assert float(np.max(np.abs(cleaned - (-0.0001 * t_days)))) < 0.005

    u_spike = -0.0001 * t_days
    u_spike[50:53] += 0.50  # 3-day transient glitch (reverts within 21-day confirmation window)
    cleaned_sp, n_steps_sp = remove_causal_antenna_steps(t_sec, u_spike)
    assert n_steps_sp == 0
    assert np.allclose(cleaned_sp, u_spike)


def test_drift_detector_rejects_physics_simulated_rows() -> None:
    pq = _resolve_basin_parquet(REPO_ROOT, "konya_kcb")
    df = pd.read_parquet(pq).head(50).copy()
    df["provenance_class"] = "PHYSICS_SIMULATED"
    with pytest.raises(ValueError, match="PHYSICS_SIMULATED"):
        detect_basin_drift(df, "konya_kcb")


def test_offline_refresh_watermark_idempotency_and_incremental_advance(tmp_path: Path) -> None:
    state_dir = tmp_path / "wm_state"
    as_of_2020 = parse_as_of_utc("2020-12-31")
    r0 = refresh_all_basins(REPO_ROOT, state_dir=state_dir, mode="offline_replay", as_of_utc=as_of_2020)
    r1 = refresh_all_basins(REPO_ROOT, state_dir=state_dir, mode="offline_replay", as_of_utc=None)
    r2 = refresh_all_basins(REPO_ROOT, state_dir=state_dir, mode="offline_replay", as_of_utc=None)

    expected_basins = len(list((REPO_ROOT / "configs/basins").glob("*.json")))
    assert len(r0) == len(r1) == len(r2) == expected_basins
    assert expected_basins >= 3
    for a, b, c in zip(r0, r1, r2):
        assert b.watermark.n_rows > a.watermark.n_rows
        assert b.new_rows_ingested == b.watermark.n_rows - a.watermark.n_rows
        assert b.idempotent_no_op is False
        assert c.idempotent_no_op is True
        assert c.new_rows_ingested == 0
        assert c.watermark.content_sha256 == b.watermark.content_sha256
        assert (state_dir / f"{b.basin_id}_watermark.json").exists()


def test_stage4c_drift_benchmark_passes_all_gates(tmp_path: Path) -> None:
    rep = run_stage4c_drift_benchmark(REPO_ROOT, out_json=tmp_path / "s4c.json")
    assert rep["overall_pass"] is True, f"Failed Stage 4C gates: {rep['gates']}"
    assert rep["zero_shot_physics_sha256_intact"] is True
    assert rep["causal_drift_suite"]["gates"]["causal_invariance_ok"] is True
    assert rep["causal_drift_suite"]["gates"]["zero_fp_stationary_controls_ok"] is True
    assert rep["causal_drift_suite"]["gates"]["antenna_step_immunity_ok"] is True
    assert rep["refresh_idempotency_suite"]["gates"]["all_basins_idempotent_noop_ok"] is True


def test_open_core_refresh_cli_smoke(tmp_path: Path) -> None:
    from natural_model.cli import main as cli_main

    rc = cli_main(["refresh-basin", "--basin", "all", "--state-dir", str(tmp_path / "cli_wm")])
    assert rc == 0


def test_gap_bridging_baseline_contamination_and_insar_nan_and_watermark_guards(tmp_path: Path) -> None:
    """Adversarial regression tests: multi-year gap shift, InSAR NaN immunity, fingerprint mutation, rewind guard."""
    # 1. Synthetic 1.1 yr at -60 mm/yr + 5 yr gap + 3.5 yr at -15 mm/yr (+45 mm/yr shift) MUST fire CRITICAL
    t_pre = np.arange(0, 405, 7, dtype=np.float64) * 86400.0
    t_post = (405.0 + 5.0 * 365.25 + np.arange(0, 1280, 7, dtype=np.float64)) * 86400.0
    u_pre = (-0.060 / (365.25 * 86400.0)) * t_pre
    u_post = u_pre[-1] - 0.15 + (-0.015 / (365.25 * 86400.0)) * (t_post - t_post[0])
    t_all = np.concatenate([t_pre, t_post]) + 1.4e9
    u_all = np.concatenate([u_pre, u_post])
    df_gap = pd.DataFrame(
        {
            "provenance_class": "DIRECT_IN_SITU",
            "modality": "GNSS_3D",
            "station_id": "GAP1",
            "lat": 37.8,
            "lon": 32.5,
            "t_start_utc": t_all,
            "t_end_utc": t_all,
            "value": u_all,
        }
    )
    al_gap = detect_gnss_station_drift(df_gap, "konya_kcb", "GAP1")
    assert al_gap is not None
    assert al_gap.severity == DriftSeverity.CRITICAL
    assert abs(al_gap.velocity_shift_mm_yr - 45.0) < 2.0

    # 2. Single NaN in INSAR_VERTICAL must NOT poison median/z_score or mislabel modality
    t0 = 1.5e9 + np.arange(20, dtype=np.float64) * 30.0 * 86400.0
    t1 = t0 + 24.0 * 86400.0
    dt_yr = (t1 - t0) / (365.25 * 86400.0)
    vals = np.where(np.arange(20) < 10, -0.005 * dt_yr, -0.040 * dt_yr)
    vals[3] = float("nan")
    df_ins = pd.DataFrame(
        {
            "provenance_class": "CALIBRATED_RETRIEVAL",
            "modality": "INSAR_VERTICAL",
            "station_id": "PIX1",
            "lat": 37.7,
            "lon": 33.5,
            "t_start_utc": t0,
            "t_end_utc": t1,
            "value": vals,
            "unit": "m",
        }
    )
    al_ins = detect_insar_zone_drift(df_ins, "konya_kcb", "Z1", lat=37.7, lon=33.5)
    assert al_ins is not None
    assert al_ins.modality == "INSAR_VERTICAL"
    assert np.isfinite(al_ins.velocity_shift_mm_yr) and al_ins.velocity_shift_mm_yr < -25.0
    assert al_ins.severity in (DriftSeverity.WARNING, DriftSeverity.CRITICAL)

    # 3. Value mutation changes content_sha256, and backward watermark rewind raises unless allow_rewind=True
    pq = _resolve_basin_parquet(REPO_ROOT, "konya_kcb")
    sample = pd.read_parquet(pq).head(25).copy()
    h1 = _fingerprint_dataframe(sample)
    sample.iloc[0, sample.columns.get_loc("value")] = 999999.0
    h2 = _fingerprint_dataframe(sample)
    assert h1 != h2

    st = tmp_path / "rewind_wm"
    refresh_basin(REPO_ROOT, "konya_kcb", state_dir=st, mode="offline_replay", as_of_utc=None)
    with pytest.raises(ValueError, match="Watermark regression blocked"):
        refresh_basin(REPO_ROOT, "konya_kcb", state_dir=st, mode="offline_replay", as_of_utc=parse_as_of_utc("2020-12-31"))
    r_rw = refresh_basin(
        REPO_ROOT,
        "konya_kcb",
        state_dir=st,
        mode="offline_replay",
        as_of_utc=parse_as_of_utc("2020-12-31"),
        allow_rewind=True,
    )
    assert r_rw.watermark.as_of_iso == "2020-12-31"
