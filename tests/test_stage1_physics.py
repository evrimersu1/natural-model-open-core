"""Stage 1 physics verification: mass conservation, poroelastic calibration, and karst hazard."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natural_model.contracts import PoroelasticPrediction
from natural_model.physics import (
    AquitardParams,
    ControlVolumeMassBalance,
    KarstHazardModel,
    PoroelasticModel,
    simulate_aquitard_1d,
)
from natural_model.schema import load_basin_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tule_well_p056(parquet_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real USGS 355933119062001 well head paired with UNR P056 GNSS vertical displacement."""
    df = pd.read_parquet(parquet_path)
    well = (
        df[(df["modality"] == "WELL_HEAD") & (df["station_id"] == "355933119062001")]
        .groupby("t_start_utc")["value"]
        .mean()
        .sort_index()
    )
    gnss = (
        df[(df["modality"] == "GNSS_3D") & (df["station_id"] == "P056")]
        .groupby("t_start_utc")[["value", "sigma_obs"]]
        .mean()
        .sort_index()
    )

    t0 = max(int(well.index.min()), int(gnss.index.min()))
    t1 = min(int(well.index.max()), int(gnss.index.max()))
    t_end_2024 = int(pd.Timestamp("2024-12-31T23:59:59Z").timestamp())

    g_sub = gnss[(gnss.index >= t0) & (gnss.index <= min(t1, t_end_2024))]
    t_all = g_sub.index.to_numpy(dtype=np.float64)
    u_all = g_sub["value"].to_numpy(dtype=np.float64)
    sig_all = g_sub["sigma_obs"].to_numpy(dtype=np.float64)
    h_all = np.interp(
        t_all,
        well.index.to_numpy(dtype=np.float64),
        well.to_numpy(dtype=np.float64),
    )
    return t_all, h_all, u_all, sig_all


def test_control_volume_mass_balance_multizone_conservation() -> None:
    """Multi-zone discrete water balance must conserve mass to < 1e-12 with exact F_ij = -F_ji."""
    n_zones = 4
    n_steps = 60
    rng = np.random.default_rng(20261127)

    # Arbitrary irregular timesteps (1 day to 30 days)
    dt_sec = rng.uniform(86400.0, 30.0 * 86400.0, size=n_steps)

    # Symmetric inter-zone Darcy conductance network (m^2/s)
    cond = np.array(
        [
            [0.0, 0.85, 0.25, 0.0],
            [0.85, 0.0, 1.40, 0.50],
            [0.25, 1.40, 0.0, 1.10],
            [0.0, 0.50, 1.10, 0.0],
        ],
        dtype=np.float64,
    )
    # Zone storage capacities A_i * S_i (m^2)
    storage_coeff = np.array([3.0e7, 5.5e7, 4.2e7, 6.8e7], dtype=np.float64)
    s0 = np.array([1.2e9, 2.0e9, 1.5e9, 2.5e9], dtype=np.float64)

    p_eff = rng.uniform(0.5, 4.0, size=(n_steps, n_zones))
    q_in = rng.uniform(1.0, 8.0, size=(n_steps, n_zones))
    q_import = rng.uniform(0.0, 3.5, size=(n_steps, n_zones))
    et_a = rng.uniform(1.5, 6.5, size=(n_steps, n_zones))
    q_out = rng.uniform(0.2, 2.5, size=(n_steps, n_zones))
    q_pump = rng.uniform(2.0, 10.0, size=(n_steps, n_zones))

    mb = ControlVolumeMassBalance(
        n_zones=n_zones,
        conductance_m2_per_s=cond,
        storage_coeff_m2=storage_coeff,
        zone_names=["north_fan", "central_clay", "south_trough", "west_fringe"],
    )
    res = mb.run_balance(
        dt_sec=dt_sec,
        initial_storage_m3=s0,
        P_eff=p_eff,
        Q_in=q_in,
        Q_import=q_import,
        ET_a=et_a,
        Q_out=q_out,
        Q_pump=q_pump,
    )

    assert res.storage_m3.shape == (n_steps + 1, n_zones)
    assert res.delta_storage_m3.shape == (n_steps, n_zones)
    assert res.net_flux_m3.shape == (n_steps, n_zones)
    assert res.exchange_flux_m3_per_s.shape == (n_steps, n_zones, n_zones)

    # Strict discrete conservation (< 1e-12) and exact Darcy antisymmetry (F_ij == -F_ji)
    assert res.max_relative_residual < 1e-12
    assert res.max_antisymmetry_error == 0.0
    assert np.allclose(
        res.exchange_flux_m3_per_s,
        -np.swapaxes(res.exchange_flux_m3_per_s, 1, 2),
        atol=0.0,
    )
    assert np.all(np.abs(res.exchange_flux_m3_per_s[:, np.arange(n_zones), np.arange(n_zones)]) == 0.0)

    # Verify non-trivial inter-zone Darcy exchange actually occurred
    assert float(np.max(np.abs(res.exchange_flux_m3_per_s))) > 1.0

    # Cumulative basin storage change must match cumulative net external fluxes
    total_ds = float(np.sum(res.storage_m3[-1] - res.storage_m3[0]))
    total_ext = float(np.sum(res.external_net_flux_m3))
    assert abs(total_ds - total_ext) / max(abs(total_ext), 1.0) < 1e-12


def test_control_volume_mass_balance_validation() -> None:
    """Rejects asymmetric or negative conductance and non-positive dt."""
    with pytest.raises(ValueError, match="symmetric"):
        ControlVolumeMassBalance(
            n_zones=2,
            conductance_m2_per_s=np.array([[0.0, 1.0], [2.0, 0.0]]),
        )
    with pytest.raises(ValueError, match=">= 0"):
        ControlVolumeMassBalance(
            n_zones=2,
            conductance_m2_per_s=np.array([[0.0, -1.0], [-1.0, 0.0]]),
        )
    mb = ControlVolumeMassBalance(n_zones=1)
    with pytest.raises(ValueError, match="> 0"):
        mb.run_balance(dt_sec=np.array([86400.0, 0.0]), initial_storage_m3=1e6)


def test_poroelastic_model_tule_p056_blind_drought_and_rebound() -> None:
    """Fit strictly on <= 2020-12-31 real Tule 355933119062001 -> P056 fixture; blind test 2021-2024."""
    fixture_path = REPO_ROOT / "data/fixtures/tule_5_022_13_fixture.parquet"
    cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")

    t_all, h_all, u_all, sig_all = _load_tule_well_p056(fixture_path)
    t_train_end = int(pd.Timestamp("2020-12-31T23:59:59Z").timestamp())
    t_drought_end = int(pd.Timestamp("2022-12-31T23:59:59Z").timestamp())

    m_train = t_all <= t_train_end
    m_drought = (t_all > t_train_end) & (t_all <= t_drought_end)
    m_rebound = t_all > t_drought_end
    m_blind = m_drought | m_rebound

    assert m_train.sum() >= 100
    assert m_drought.sum() >= 80
    assert m_rebound.sum() >= 80

    model = PoroelasticModel(priors=cfg.physical_priors)
    t_start = time.perf_counter()
    fitted = model.fit(
        times_sec=t_all[m_train],
        h_well_m=h_all[m_train],
        u_z_obs_m=u_all[m_train],
        sigma_u_m=sig_all[m_train],
    )
    fit_elapsed = time.perf_counter() - t_start

    assert fitted is model
    assert fit_elapsed < 10.0, f"fit() took too long: {fit_elapsed:.2f}s"
    assert model.params_ is not None

    # Physical parameter bounds (100% pure-PDE: no head-independent creep parameter)
    aq = model.params_.aquitard
    assert 1.0e-6 <= aq.S_ske_m_inv <= 5.0e-4
    assert aq.S_skv_m_inv / aq.S_ske_m_inv >= 2.0 - 1e-9
    assert 1.0e-12 <= aq.Kv_m_per_s <= 1.0e-7
    assert 5.0 <= aq.thickness_m <= 60.0
    assert not hasattr(model.params_, "creep_rate_m_per_s")
    assert not hasattr(model.params_, "creep_rate_mm_per_yr")
    assert 0.0 <= model.params_.initial_excess_head_m <= 150.0

    # Full-timeline prediction
    pred_all = model.predict(t_all, h_all)
    assert isinstance(pred_all, PoroelasticPrediction)
    assert pred_all.max_plastic_violation == 0.0
    assert np.allclose(pred_all.u_z_total_m, pred_all.u_z_elastic_m + pred_all.u_z_plastic_m, atol=1e-12)
    assert np.all(pred_all.u_z_plastic_m <= 1e-12)
    assert np.all(np.diff(pred_all.u_z_plastic_m) <= 1e-12)

    # Causal continuation predict(t_blind, h_blind) must match full-timeline slice seamlessly
    pred_blind_only = model.predict(t_all[m_blind], h_all[m_blind])
    assert pred_blind_only.max_plastic_violation == 0.0
    assert np.allclose(pred_blind_only.u_z_total_m, pred_all.u_z_total_m[m_blind], atol=1e-9)

    rmse_train_mm = float(np.sqrt(np.mean((pred_all.u_z_total_m[m_train] - u_all[m_train]) ** 2))) * 1000.0
    rmse_drought_mm = float(np.sqrt(np.mean((pred_all.u_z_total_m[m_drought] - u_all[m_drought]) ** 2))) * 1000.0
    rmse_rebound_mm = float(np.sqrt(np.mean((pred_all.u_z_total_m[m_rebound] - u_all[m_rebound]) ** 2))) * 1000.0
    rmse_blind_mm = float(np.sqrt(np.mean((pred_all.u_z_total_m[m_blind] - u_all[m_blind]) ** 2))) * 1000.0

    # Tight accuracy on train, 2021-2022 drought, and 2023-2024 wet-year non-rebound hysteresis
    assert rmse_train_mm < 15.0, f"Train RMSE too high: {rmse_train_mm:.2f} mm"
    assert rmse_drought_mm < 25.0, f"Blind drought RMSE too high: {rmse_drought_mm:.2f} mm"
    assert rmse_rebound_mm < 25.0, f"Blind rebound RMSE too high: {rmse_rebound_mm:.2f} mm"
    assert rmse_blind_mm < 25.0, f"Blind 2021-2024 RMSE too high: {rmse_blind_mm:.2f} mm"

    # Must beat a static elastic regression baseline decisively during blind rebound
    lin_coef = np.polyfit(h_all[m_train], u_all[m_train], 1)
    u_static = np.polyval(lin_coef, h_all)
    rmse_static_rebound_mm = float(np.sqrt(np.mean((u_static[m_rebound] - u_all[m_rebound]) ** 2))) * 1000.0
    assert rmse_rebound_mm < 0.25 * rmse_static_rebound_mm


def test_simulate_aquitard_1d_initial_excess_head_physics() -> None:
    """Initial interior excess head drives PDE-internal drainage and arrests under recharge."""
    sec_per_yr = 365.25 * 86400.0
    params = AquitardParams(
        thickness_m=25.0,
        Kv_m_per_s=1.5e-10,
        S_ske_m_inv=5.0e-5,
        S_skv_m_inv=1.5e-3,
    )
    times = np.linspace(0.0, 4.0 * sec_per_yr, 161)
    h_const = np.full_like(times, -100.0)

    # Validation: negative excess head must be rejected
    with pytest.raises(ValueError, match="initial_excess_head_m"):
        simulate_aquitard_1d(
            params=params,
            times_sec=times,
            h_top_m=h_const,
            h_bot_m=h_const,
            h_init_m=-100.0,
            initial_excess_head_m=-1.0,
        )

    # Zero excess head must match default bit-for-bit
    res_default = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=h_const,
        h_bot_m=h_const,
        h_init_m=-100.0,
        nz=21,
        include_overburden_coupling=False,
    )
    res_zero = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=h_const,
        h_bot_m=h_const,
        h_init_m=-100.0,
        nz=21,
        include_overburden_coupling=False,
        initial_excess_head_m=0.0,
    )
    assert np.array_equal(res_default.u_z_total_m, res_zero.u_z_total_m)
    assert np.allclose(res_zero.u_z_total_m, 0.0, atol=1e-12)

    # Positive excess head starts at u_z(0) == 0 and drives genuine PDE plastic compaction
    res_diseq = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=h_const,
        h_bot_m=h_const,
        h_init_m=-100.0,
        h_pre_init_m=-100.0,
        nz=21,
        include_overburden_coupling=False,
        initial_excess_head_m=40.0,
    )
    assert res_diseq.u_z_total_m[0] == pytest.approx(0.0, abs=1e-15)
    assert res_diseq.u_z_plastic_m[0] == pytest.approx(0.0, abs=1e-15)
    assert res_diseq.max_plastic_rebound_violation == 0.0
    assert res_diseq.u_z_plastic_m[-1] < -0.10  # Genuine PDE drainage compaction

    # Large boundary recharge (+60 m > 40 m excess head) after t=1 yr must arrest plastic compaction
    h_recharge = np.where(times >= 1.0 * sec_per_yr, -40.0, -100.0)
    res_arrest = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=h_recharge,
        h_bot_m=h_recharge,
        h_init_m=-100.0,
        h_pre_init_m=-100.0,
        nz=21,
        include_overburden_coupling=False,
        initial_excess_head_m=40.0,
    )
    idx_1yr = int(np.searchsorted(times, 1.0 * sec_per_yr))
    dup_const = abs(float(res_diseq.u_z_plastic_m[-1] - res_diseq.u_z_plastic_m[idx_1yr]))
    dup_recharge = abs(float(res_arrest.u_z_plastic_m[-1] - res_arrest.u_z_plastic_m[idx_1yr]))
    assert res_arrest.max_plastic_rebound_violation == 0.0
    assert dup_recharge < 0.05 * dup_const


def test_poroelastic_model_counterfactual_recharge_arrest() -> None:
    """Counterfactual +50m / +150m permanent head recovery must physically arrest virgin compaction."""
    fixture_path = REPO_ROOT / "data/fixtures/tule_5_022_13_fixture.parquet"
    cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")

    t_all, h_all, u_all, sig_all = _load_tule_well_p056(fixture_path)
    t_train_end = int(pd.Timestamp("2020-12-31T23:59:59Z").timestamp())
    m_train = t_all <= t_train_end
    m_blind = t_all > t_train_end

    model = PoroelasticModel(priors=cfg.physical_priors)
    model.fit(
        times_sec=t_all[m_train],
        h_well_m=h_all[m_train],
        u_z_obs_m=u_all[m_train],
        sigma_u_m=sig_all[m_train],
    )
    assert model.params_ is not None
    assert not hasattr(model.params_, "creep_rate_m_per_s")

    t_blind = t_all[m_blind]
    h_blind_actual = h_all[m_blind]
    h_blind_cf50 = h_blind_actual + 50.0
    h_blind_cf150 = h_blind_actual + 150.0

    pred_actual = model.predict(t_blind, h_blind_actual)
    pred_cf50 = model.predict(t_blind, h_blind_cf50)
    pred_cf150 = model.predict(t_blind, h_blind_cf150)

    for pred in (pred_actual, pred_cf50, pred_cf150):
        assert pred.max_plastic_violation == 0.0
        assert np.all(np.diff(pred.u_z_plastic_m) <= 1e-12)

    # Additional 2021-2024 irreversible plastic compaction (mm, negative for subsidence)
    dup_actual_mm = float(pred_actual.u_z_plastic_m[-1] - pred_actual.u_z_plastic_m[0]) * 1000.0
    dup_cf50_mm = float(pred_cf50.u_z_plastic_m[-1] - pred_cf50.u_z_plastic_m[0]) * 1000.0
    dup_cf150_mm = float(pred_cf150.u_z_plastic_m[-1] - pred_cf150.u_z_plastic_m[0]) * 1000.0

    assert dup_actual_mm < -50.0, f"Expected substantial drought plastic compaction, got {dup_actual_mm:.2f} mm"
    reduction_50 = 1.0 - (abs(dup_cf50_mm) / abs(dup_actual_mm))
    assert reduction_50 >= 0.80, (
        f"+50 m recovery reduced 2021-2024 plastic compaction by only {reduction_50 * 100:.1f}% "
        f"(actual={dup_actual_mm:.2f} mm, cf50={dup_cf50_mm:.2f} mm)"
    )
    assert abs(dup_cf150_mm) < 5.0, (
        f"+150 m recovery failed to arrest compaction: {dup_cf150_mm:.2f} mm (expected < 5.0 mm)"
    )


def test_karst_hazard_model_konya_monotonicity_and_bounds() -> None:
    """KarstHazardModel must load Konya priors, stay in [0, 1], and be strictly monotonic in all 3 drivers."""
    konya_cfg = load_basin_config(REPO_ROOT / "configs/basins/konya_kcb.json")
    tule_cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")

    with pytest.raises(ValueError, match="ALLUVIAL_PLUS_KARST_OBRUK"):
        KarstHazardModel.from_basin_config(tule_cfg)

    model = KarstHazardModel.from_basin_config(konya_cfg)
    assert model.critical_drawdown_rate_m_yr == pytest.approx(1.5)
    assert model.critical_insar_grad_mm_per_km_yr == pytest.approx(25.0)

    # 1. Strict monotonicity in delta_sigma_eff_pa
    sig_grid = np.linspace(-1.0e5, 6.0e5, 50)
    p_sig = model.predict_susceptibility(sig_grid, 1.5, 25.0)
    assert np.all((p_sig >= 0.0) & (p_sig <= 1.0))
    assert np.all(np.diff(p_sig) >= 0.0)
    assert float(p_sig[-1]) > float(p_sig[0]) + 0.5

    # 2. Strict monotonicity in drawdown_rate_m_yr
    dd_grid = np.linspace(-1.0, 6.0, 50)
    p_dd = model.predict_susceptibility(1.5e5, dd_grid, 25.0)
    assert np.all((p_dd >= 0.0) & (p_dd <= 1.0))
    assert np.all(np.diff(p_dd) >= 0.0)
    assert float(p_dd[-1]) > float(p_dd[0]) + 0.5

    # 3. Strict monotonicity in insar_grad_mm_per_km_yr
    grad_grid = np.linspace(0.0, 120.0, 50)
    p_grad = model.predict_susceptibility(1.5e5, 1.5, grad_grid)
    assert np.all((p_grad >= 0.0) & (p_grad <= 1.0))
    assert np.all(np.diff(p_grad) >= 0.0)
    assert float(p_grad[-1]) > float(p_grad[0]) + 0.5

    # 4. Numerical stability on extreme values (no NaN/Inf)
    p_ext = model.predict_susceptibility(
        np.array([-1e9, 0.0, 1e9]),
        np.array([-1e4, 0.0, 1e4]),
        np.array([0.0, 0.0, 1e5]),
    )
    assert np.all(np.isfinite(p_ext))
    assert np.all((p_ext >= 0.0) & (p_ext <= 1.0))
    assert p_ext[0] <= p_ext[1] <= p_ext[2]

    # 5. Monotonicity preserved after constrained empirical calibration
    rng = np.random.default_rng(42)
    n = 120
    s_tr = rng.uniform(0.0, 4.0e5, size=n)
    d_tr = rng.uniform(0.0, 4.0, size=n)
    g_tr = rng.uniform(0.0, 80.0, size=n)
    latent = 1.5 * (s_tr / 1.5e5) + 1.8 * (d_tr / 1.5) + 1.2 * (g_tr / 25.0) - 3.5
    y_tr = (latent + rng.normal(0.0, 0.5, size=n) > 0.0).astype(np.float64)

    model.fit(s_tr, d_tr, g_tr, y_tr)
    assert model.weight_stress >= 0.0
    assert model.weight_drawdown >= 0.0
    assert model.weight_gradient >= 0.0
    assert np.all(np.diff(model.predict_susceptibility(sig_grid, 1.5, 25.0)) >= 0.0)
    assert np.all(np.diff(model.predict_susceptibility(1.5e5, dd_grid, 25.0)) >= 0.0)
    assert np.all(np.diff(model.predict_susceptibility(1.5e5, 1.5, grad_grid)) >= 0.0)
