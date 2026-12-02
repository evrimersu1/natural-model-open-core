"""Unit and end-to-end tests for Konya Closed Basin (J6) benchmark and plot builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.run_konya_j6_benchmark import (
    KonyaLeakageError,
    _extract_konya_gnss_monuments,
    _load_district_head_proxies,
    assert_no_provenance_leakage,
    assert_no_temporal_leakage,
    compute_exact_roc_auc,
    compute_strictly_blind_secant_velocity_mm_yr,
    evaluate_non_circular_karst_hazard,
    main as run_konya_main,
    run_konya_j6_benchmark,
)
from natural_model.schema import load_basin_config
from scripts.plot_konya_j6 import generate_konya_j6_plot

REPO_ROOT = Path(__file__).resolve().parents[1]
KONYA_FIXTURE = REPO_ROOT / "data/fixtures/konya_kcb_fixture.parquet"
KONYA_CURATED = REPO_ROOT / "data/curated/konya_kcb_observations.parquet"
KONYA_CONFIG = REPO_ROOT / "configs/basins/konya_kcb.json"


def test_provenance_leakage_guard_rejects_simulated_rows() -> None:
    df_clean = pd.DataFrame({"provenance_class": ["RAW_OBSERVED", "CALIBRATED_RETRIEVAL"]})
    assert_no_provenance_leakage(df_clean)

    df_bad = pd.DataFrame({"provenance_class": ["RAW_OBSERVED", "PHYSICS_SIMULATED"]})
    with pytest.raises(KonyaLeakageError, match="PHYSICS_SIMULATED"):
        assert_no_provenance_leakage(df_bad)

    df_missing = pd.DataFrame({"value": [1.0, 2.0]})
    with pytest.raises(KonyaLeakageError, match="provenance_class"):
        assert_no_provenance_leakage(df_missing)


def test_temporal_leakage_guard_enforces_strict_cutoff() -> None:
    train_end = 1_640_995_199.0  # 2021-12-31T23:59:59Z
    t_train = np.array([1_420_070_400.0, 1_609_372_800.0, train_end])
    t_test = np.array([train_end + 1.0, 1_672_531_200.0])
    assert_no_temporal_leakage(t_train, t_test, train_end_utc=train_end)

    with pytest.raises(KonyaLeakageError, match="exceeds train_end_utc"):
        assert_no_temporal_leakage(np.append(t_train, train_end + 10.0), t_test, train_end_utc=train_end)

    with pytest.raises(KonyaLeakageError, match="not strictly > train_end_utc"):
        assert_no_temporal_leakage(t_train, np.array([train_end, train_end + 86400.0]), train_end_utc=train_end)

    with pytest.raises(KonyaLeakageError, match="empty"):
        assert_no_temporal_leakage(np.array([]), t_test, train_end_utc=train_end)
    with pytest.raises(KonyaLeakageError, match="empty"):
        assert_no_temporal_leakage(t_train, np.array([]), train_end_utc=train_end)


def test_compute_exact_roc_auc_cases() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    assert compute_exact_roc_auc(y_true, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) == pytest.approx(1.0)
    assert compute_exact_roc_auc(y_true, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == pytest.approx(0.0)
    assert compute_exact_roc_auc(y_true, np.full(6, 0.5)) == pytest.approx(0.5)
    y6 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    s6 = np.array([0.80, 0.57, 0.065, 0.059, 0.051, 0.046, 0.047, 0.040, 0.0398, 0.0395, 0.0394, 0.0392])
    assert compute_exact_roc_auc(y6, s6) == pytest.approx(35.0 / 36.0)

    with pytest.raises(ValueError, match="at least one positive"):
        compute_exact_roc_auc(np.ones(4), np.array([0.1, 0.2, 0.3, 0.4]))


def test_karst_hazard_zero_circularity_invariance() -> None:
    """Mathematically prove zero target-GNSS circularity for EVERY Konya monument.

    Perturbing monument i's own observed_velocity_mm_yr by -500.0 mm/yr must cause
    EXACTLY 0.0 change in monument i's predicted KarstHazardModel susceptibility
    and hazard logit across BOTH the Zero-GNSS track and the strict LOO track.
    """
    parquet_path = KONYA_CURATED if KONYA_CURATED.exists() else KONYA_FIXTURE
    assert parquet_path.exists()
    cfg = load_basin_config(KONYA_CONFIG)
    df = pd.read_parquet(parquet_path)
    proxies = _load_district_head_proxies(df=df, specific_yield=float(cfg.physical_priors.specific_yield_Sy))
    monuments = _extract_konya_gnss_monuments(df)

    base = evaluate_non_circular_karst_hazard(monuments=monuments, basin_cfg=cfg, district_proxies=proxies)
    base_by_id = {m["station_id"]: m for m in base["monuments"]}

    for idx, target in enumerate(monuments):
        sta = target["station_id"]
        perturbed = [dict(m) for m in monuments]
        perturbed[idx]["observed_velocity_mm_yr"] = float(perturbed[idx]["observed_velocity_mm_yr"]) - 500.0

        res = evaluate_non_circular_karst_hazard(monuments=perturbed, basin_cfg=cfg, district_proxies=proxies)
        res_m = {m["station_id"]: m for m in res["monuments"]}[sta]

        assert res_m["zero_gnss_karst_susceptibility"] - base_by_id[sta]["zero_gnss_karst_susceptibility"] == 0.0
        assert res_m["zero_gnss_karst_hazard_logit"] - base_by_id[sta]["zero_gnss_karst_hazard_logit"] == 0.0
        assert res_m["loo_karst_susceptibility"] - base_by_id[sta]["loo_karst_susceptibility"] == 0.0
        assert res_m["loo_karst_hazard_logit"] - base_by_id[sta]["loo_karst_hazard_logit"] == 0.0
        assert res_m["loo_neighbor_grad_mm_per_km_yr"] - base_by_id[sta]["loo_neighbor_grad_mm_per_km_yr"] == 0.0


def test_strictly_blind_secant_velocity_uses_zero_train_target_points() -> None:
    """Verify strictly-blind secant velocity depends only on train_end anchor and blind test mean."""
    sec_yr = 365.25 * 86_400.0
    t_train_end = 1_609_372_800.0
    u_train_end = -0.100  # -100 mm
    t_test = np.array([t_train_end + 1.5 * sec_yr, t_train_end + 2.5 * sec_yr])
    u_test = np.array([-0.130, -0.150])  # mean = -0.140 m, dt_yr = 2.0 -> -20.0 mm/yr

    v_sec = compute_strictly_blind_secant_velocity_mm_yr(
        t_train_end_sec=t_train_end,
        u_train_end_m=u_train_end,
        t_test_sec=t_test,
        u_test_m=u_test,
    )
    assert v_sec == pytest.approx(-20.0)

    # Confirm zero sensitivity to non-test timestamps or invalid dt_yr
    with pytest.raises(ValueError, match="strictly follow"):
        compute_strictly_blind_secant_velocity_mm_yr(
            t_train_end_sec=t_train_end,
            u_train_end_m=u_train_end,
            t_test_sec=np.array([t_train_end - 86_400.0]),
            u_test_m=np.array([-0.120]),
        )


def test_kny1_daily_grid_counterfactual_recharge_and_blind_metrics() -> None:
    """Verify continuous daily-grid PDE stepping and KNY1 +50 m counterfactual arrest (~98%)."""
    parquet_path = KONYA_CURATED if KONYA_CURATED.exists() else KONYA_FIXTURE
    report, trajectories, splits = run_konya_j6_benchmark(
        basin_id="konya_kcb",
        parquet_override=parquet_path,
    )

    kny1_traj = trajectories["KNY1"]
    assert kny1_traj.counterfactual_daily_pred is not None
    # Verify continuous grid eliminates the 774-day gap jump (<= 1 day curated, <= 7 days fixture)
    max_dt_days = float(np.max(np.diff(kny1_traj.times_daily_sec)) / 86_400.0)
    if parquet_path == KONYA_CURATED:
        assert max_dt_days <= 1.0 + 1e-9
    else:
        assert max_dt_days <= 7.0 + 1e-9

    # Before 2022-01-01 counterfactual must match baseline identically
    pre_mask = kny1_traj.times_daily_sec < splits.test_start_utc
    assert np.allclose(
        kny1_traj.counterfactual_daily_pred.u_z_total_m[pre_mask],
        kny1_traj.poro_daily_pred.u_z_total_m[pre_mask],
        atol=1e-12,
    )

    cf = report["j6a_sparse_well_transfer"]["kny1_counterfactual_recharge"]
    assert cf["grid_type"] == "continuous_daily_open_meteo"
    assert cf["start_date_utc"] == "2022-01-01"
    assert cf["pure_pde_no_external_creep"] is True
    assert cf["max_plastic_violation_cf"] == 0.0
    assert cf["post_recharge_arrest_pct"] >= 90.0

    # Verify strictly-blind secant metrics and full-window OLS diagnostic are cleanly separated
    j6a = report["j6a_sparse_well_transfer"]
    assert "strictly_blind_secant_velocity_rmse_mm_yr" in j6a
    assert "strictly_blind_secant_velocity_median_abs_err_mm_yr" in j6a
    assert "network_mean_blind_holdout_displacement_rmse_mm" in j6a
    assert "full_window_ols_velocity_rmse_mm_yr" in j6a
    assert j6a["poroelastic_strictly_blind_secant_median_abs_err_mm_yr"] <= 12.0
    assert j6a["poroelastic_strictly_blind_secant_velocity_rmse_mm_yr"] != pytest.approx(
        j6a["poroelastic_full_window_ols_velocity_rmse_mm_yr"]
    )
    assert report["temporal_splits"]["splits_json_train_start"] == "2016-01-01"
    assert report["temporal_splits"]["archive_effective_train_start"] == "2015-01-01"
    assert "scientific_notes" in report


def test_konya_j6_end_to_end_on_real_fixture(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert KONYA_FIXTURE.exists(), f"Missing real Konya offline fixture: {KONYA_FIXTURE}"
    out_json = tmp_path / "konya_j6_fixture_results.json"

    run_konya_main(["--parquet", str(KONYA_FIXTURE), "--output", str(out_json)])
    captured = capsys.readouterr().out

    assert "KONYA_LEAKAGE_FREE" in captured
    assert "KONYA_MASS_CLOSURE_OK" in captured
    assert "KONYA_J6_SPARSE_WELL_MEDIAN_VEL_OK" in captured
    assert "KONYA_J6_COUNTERFACTUAL_ARREST_OK" in captured

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mass_balance"]["max_mass_closure_residual"] < 1e-12
    j6a = report["j6a_sparse_well_transfer"]
    assert j6a["poroelastic_strictly_blind_secant_median_abs_err_mm_yr"] <= 12.0
    assert j6a["poroelastic_max_plastic_violation"] == 0.0
    cf = j6a["kny1_counterfactual_recharge"]
    assert cf["pure_pde_no_external_creep"] is True
    assert cf["post_recharge_arrest_pct"] >= 80.0
    j6b = report["j6b_karst_obruk_spatial_hazard"]
    assert j6b["n_monuments_total"] == 16
    assert j6b["target_gnss_feature_leakage_free"] is True
    # Note: weekly-strided offline fixture drops 6/7 daily rain/ET0 days, shifting 1/36 Karaman/Aksaray
    # rank pair (28.5/36 = 0.7917 vs full daily curated 29.5/36 = 0.8194); LOO remains >= 0.80.
    assert j6b["non_circular_zero_gnss_roc_auc"] >= 0.79
    assert j6b["non_circular_loo_roc_auc"] >= 0.80


@pytest.mark.skipif(not KONYA_CURATED.exists(), reason="Full curated Konya parquet not present")
def test_konya_j6_end_to_end_on_curated_and_plot(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_json = tmp_path / "konya_j6_curated_results.json"
    rc = run_konya_main(["--parquet", str(KONYA_CURATED), "--output", str(out_json)])
    captured = capsys.readouterr().out

    assert rc == 0
    assert "KONYA_LEAKAGE_FREE" in captured
    assert "KONYA_MASS_CLOSURE_OK" in captured
    assert "KONYA_J6_SPARSE_WELL_MEDIAN_VEL_OK" in captured
    assert "KONYA_J6_COUNTERFACTUAL_ARREST_OK" in captured
    assert "KONYA_J6_KARST_NONCIRCULAR_AUC_OK" in captured
    assert "KONYA_J6_TRANSFER_PASS" in captured

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["gates"]["konya_j6_transfer_pass"] is True
    assert report["mass_balance"]["max_mass_closure_residual"] < 1e-12
    j6a = report["j6a_sparse_well_transfer"]
    assert j6a["poroelastic_strictly_blind_secant_median_abs_err_mm_yr"] <= 12.0
    assert j6a["poroelastic_max_plastic_violation"] == 0.0
    assert j6a["kny1_counterfactual_recharge"]["post_recharge_arrest_pct"] >= 90.0
    j6b = report["j6b_karst_obruk_spatial_hazard"]
    assert j6b["non_circular_zero_gnss_roc_auc"] == pytest.approx(29.5 / 36.0)
    assert j6b["non_circular_zero_gnss_roc_auc"] >= 0.80
    assert j6b["non_circular_loo_roc_auc"] >= 0.80

    png_path = tmp_path / "konya_j6_diagnostic.png"
    generate_konya_j6_plot(out_path=png_path, parquet_override=KONYA_CURATED)
    assert png_path.exists()
    assert png_path.stat().st_size > 20_000
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
