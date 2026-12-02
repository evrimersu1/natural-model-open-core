"""Stage 1 verification suite for observation operators and Bayesian EIG (CELF)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natural_model.eig.sensor_planner import compute_target_eig, select_sensors_celf
from natural_model.operators.forward import (
    align_ungridded_well_gnss,
    grace_basin_kernel,
    insar_los_project,
    screen_weighted_head,
)

FIXTURE_PATH = Path("data/fixtures/tule_5_022_13_fixture.parquet")


# ---------------------------------------------------------------------------
# 1. Forward Observation Operators
# ---------------------------------------------------------------------------


def test_screen_weighted_head_exact_and_validation() -> None:
    # 3 layers: [0, -50], [-50, -120], [-120, -250]
    layer_z_top = np.array([0.0, -50.0, -120.0])
    layer_z_bot = np.array([-50.0, -120.0, -250.0])
    k_layers = np.array([2.0e-4, 1.0e-5, 5.0e-4])
    h_layers = np.array([-20.0, -60.0, -110.0])

    # Screen from -40 to -140 overlaps:
    #   layer 0: 10 m * 2e-4 = 2.0e-3
    #   layer 1: 70 m * 1e-5 = 0.7e-3
    #   layer 2: 20 m * 5e-4 = 10.0e-3
    expected = (2.0e-3 * (-20.0) + 0.7e-3 * (-60.0) + 10.0e-3 * (-110.0)) / (
        2.0e-3 + 0.7e-3 + 10.0e-3
    )
    observed = screen_weighted_head(
        h_layers=h_layers,
        k_layers=k_layers,
        layer_z_top=layer_z_top,
        layer_z_bot=layer_z_bot,
        screen_top=-40.0,
        screen_bot=-140.0,
    )
    assert math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Zero overlap above all layers -> ValueError
    with pytest.raises(ValueError, match="zero overlap"):
        screen_weighted_head(h_layers, k_layers, layer_z_top, layer_z_bot, 20.0, 5.0)

    # Zero overlap below all layers -> ValueError
    with pytest.raises(ValueError, match="zero overlap"):
        screen_weighted_head(h_layers, k_layers, layer_z_top, layer_z_bot, -260.0, -300.0)

    # Non-positive conductivity -> ValueError
    with pytest.raises(ValueError, match="strictly positive"):
        screen_weighted_head(
            h_layers, np.array([2.0e-4, 0.0, 5.0e-4]), layer_z_top, layer_z_bot, -40.0, -140.0
        )
    with pytest.raises(ValueError, match="strictly positive"):
        screen_weighted_head(
            h_layers, np.array([2.0e-4, -1.0e-5, 5.0e-4]), layer_z_top, layer_z_bot, -40.0, -140.0
        )


def test_insar_los_project_exact_and_unit_check() -> None:
    inc = math.radians(38.0)
    az = math.radians(-10.0)
    look_vec = (
        -math.sin(inc) * math.cos(az),
        math.sin(inc) * math.sin(az),
        math.cos(inc),
    )

    u_e = np.array([0.01, -0.02, 0.0])
    u_n = np.array([0.005, 0.01, 0.0])
    u_z = np.array([-0.15, -0.30, -0.50])

    los = insar_los_project(u_e, u_n, u_z, look_vec)
    expected = look_vec[0] * u_e + look_vec[1] * u_n + look_vec[2] * u_z
    np.testing.assert_allclose(los, expected, rtol=1e-12, atol=1e-12)

    # Non-unit look vector must fail
    with pytest.raises(ValueError, match="unit vector"):
        insar_los_project(u_e, u_n, u_z, (0.0, 0.0, 1.01))
    with pytest.raises(ValueError, match="unit vector"):
        insar_los_project(u_e, u_n, u_z, (0.0, 0.0, 0.0))


def test_grace_basin_kernel_blocks_parcel_scale_downscaling() -> None:
    # Valid 1,200 km^2 basin (4 cells of 300 km^2 each)
    delta_s = np.array([-0.20, -0.40, -0.10, -0.30])
    cell_areas_m2 = np.full(4, 300.0e6)
    weights = np.array([1.0, 2.0, 1.0, 2.0])

    ewh = grace_basin_kernel(delta_s, cell_areas_m2, weights, min_basin_area_km2=500.0)
    expected = float(np.dot(weights * cell_areas_m2, delta_s) / np.sum(weights * cell_areas_m2))
    assert math.isclose(ewh, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Parcel-scale (25 km^2) MUST be structurally rejected
    with pytest.raises(ValueError, match="parcel-scale GRACE downscaling"):
        grace_basin_kernel(
            delta_s_cells=np.array([-0.25, -0.35]),
            cell_areas_m2=np.array([10.0e6, 15.0e6]),
            kernel_weights=np.array([1.0, 1.0]),
            min_basin_area_km2=500.0,
        )

    # Zero-padded parcel (total 1000 km^2, but active kernel support is only 10 km^2) MUST fail
    with pytest.raises(ValueError, match="active kernel support area"):
        grace_basin_kernel(
            delta_s_cells=np.array([-0.25, -0.35]),
            cell_areas_m2=np.array([10.0e6, 990.0e6]),
            kernel_weights=np.array([1.0, 0.0]),
            min_basin_area_km2=500.0,
        )


def test_grace_basin_kernel_rejects_concentrated_weight_loophole_and_floor_bypass() -> None:
    # Adversarial concentrated-weight loophole:
    # Total area = 601 km^2 and positive-weight support = 601 km^2,
    # but Kish effective support area is ~1.0 km^2 << 500 km^2.
    with pytest.raises(ValueError, match="Kish effective support area"):
        grace_basin_kernel(
            delta_s_cells=np.array([-0.80, -0.05]),
            cell_areas_m2=np.array([1.0e6, 600.0e6]),
            kernel_weights=np.array([1.0, 1e-15]),
            min_basin_area_km2=500.0,
        )

    # Milder concentrated weights (10 km^2 dominant + 1000 km^2 tiny tail -> A_eff ~ 12.1 km^2)
    with pytest.raises(ValueError, match="Kish effective support area"):
        grace_basin_kernel(
            delta_s_cells=np.array([-0.80, -0.05]),
            cell_areas_m2=np.array([10.0e6, 1000.0e6]),
            kernel_weights=np.array([1.0, 1e-3]),
            min_basin_area_km2=500.0,
        )

    # Hard floor: callers CANNOT weaken min_basin_area_km2 below 500 km^2
    for weakened_floor in (499.9, 100.0, 1.0, 0.0, -50.0):
        with pytest.raises(ValueError, match="500.0"):
            grace_basin_kernel(
                delta_s_cells=np.array([-0.20, -0.30]),
                cell_areas_m2=np.array([300.0e6, 300.0e6]),
                kernel_weights=np.array([1.0, 1.0]),
                min_basin_area_km2=weakened_floor,
            )

    # Exact boundary acceptance: uniform weights on 500 km^2 gives Kish A_eff = 500 km^2
    ewh = grace_basin_kernel(
        delta_s_cells=np.array([-0.20, -0.40]),
        cell_areas_m2=np.array([250.0e6, 250.0e6]),
        kernel_weights=np.array([1.0, 1.0]),
        min_basin_area_km2=500.0,
    )
    assert math.isclose(ewh, -0.30, rel_tol=1e-12, abs_tol=1e-12)


def test_align_ungridded_well_gnss_on_real_tule_fixture() -> None:
    assert FIXTURE_PATH.exists(), f"Missing Tule fixture at {FIXTURE_PATH}"
    df = pd.read_parquet(FIXTURE_PATH)

    times_sec, h_well_m, u_gnss_rel_m, sigma_u_m = align_ungridded_well_gnss(
        df_obs=df,
        well_id="355933119062001",
        gnss_id="P056",
        max_gap_days=10.0,
    )

    assert times_sec.ndim == 1
    assert times_sec.size > 2000
    assert h_well_m.shape == times_sec.shape
    assert u_gnss_rel_m.shape == times_sec.shape
    assert sigma_u_m.shape == times_sec.shape
    assert np.all(np.diff(times_sec) > 0.0), "times_sec must be strictly increasing"
    assert u_gnss_rel_m[0] == 0.0
    assert np.all(np.isfinite(h_well_m))
    assert np.all(np.isfinite(u_gnss_rel_m))
    assert np.all(sigma_u_m > 0.0)
    # Physical sanity on Tule Subbasin (2018-2026): substantial net subsidence at P056
    assert u_gnss_rel_m[-1] < -0.20

    # Strict provenance check: injecting a single PHYSICS_SIMULATED row MUST raise ValueError
    poisoned = df.copy()
    poisoned.loc[poisoned.index[0], "provenance_class"] = "PHYSICS_SIMULATED"
    with pytest.raises(ValueError, match="PHYSICS_SIMULATED"):
        align_ungridded_well_gnss(
            df_obs=poisoned,
            well_id="355933119062001",
            gnss_id="P056",
            max_gap_days=10.0,
        )


def test_align_ungridded_well_gnss_respects_max_gap_days() -> None:
    day = 86400
    # GNSS epochs at day 0, 5, 40, 45 (35-day data gap between day 5 and day 40)
    gnss_rows = [
        {
            "provenance_class": "RAW_OBSERVED",
            "modality": "GNSS_3D",
            "station_id": "G1",
            "t_start_utc": d * day,
            "value": -0.01 * d,
            "sigma_obs": 0.003,
        }
        for d in (0, 5, 40, 45)
    ]
    # Well epochs at day 2 (gap 2d), day 20 (gap 15d -> dropped), day 42 (gap 2d)
    well_rows = [
        {
            "provenance_class": "RAW_OBSERVED",
            "modality": "WELL_HEAD",
            "station_id": "W1",
            "t_start_utc": d * day,
            "value": -50.0 - 0.1 * d,
            "sigma_obs": 0.05,
        }
        for d in (2, 20, 42)
    ]
    df = pd.DataFrame(gnss_rows + well_rows)

    t, h, u_rel, sig = align_ungridded_well_gnss(df, "W1", "G1", max_gap_days=10.0)
    np.testing.assert_array_equal(t, np.array([2 * day, 42 * day], dtype=np.float64))
    assert u_rel[0] == 0.0
    assert math.isclose(u_rel[1], -0.40, rel_tol=1e-12, abs_tol=1e-12)
    np.testing.assert_allclose(sig, np.array([0.003, 0.003]))


def test_align_ungridded_well_gnss_split_boundary_prevents_future_leakage() -> None:
    day = 86400
    boundary = 10 * day

    def _make_df(post_boundary_day12_val: float) -> pd.DataFrame:
        # GNSS gap [day 8, day 12] (4 days <= max_gap_days=10) straddles split_boundary_utc (day 10).
        gnss_epochs = [
            (0, 0.00),
            (5, -0.05),
            (8, -0.08),
            (12, post_boundary_day12_val),
            (18, -0.18),
        ]
        gnss_rows = [
            {
                "provenance_class": "RAW_OBSERVED",
                "modality": "GNSS_3D",
                "station_id": "G1",
                "t_start_utc": d * day,
                "value": val,
                "sigma_obs": 0.003,
            }
            for d, val in gnss_epochs
        ]
        # Well epoch at day 9 is pre-boundary (<= day 10) but falls in the straddling GNSS gap [8, 12];
        # well epoch at day 11 is post-boundary (> day 10) before first post-boundary GNSS at day 12.
        well_epochs = [2, 6, 9, 11, 14, 16]
        well_rows = [
            {
                "provenance_class": "RAW_OBSERVED",
                "modality": "WELL_HEAD",
                "station_id": "W1",
                "t_start_utc": d * day,
                "value": -40.0 - 0.1 * d,
                "sigma_obs": 0.05,
            }
            for d in well_epochs
        ]
        return pd.DataFrame(gnss_rows + well_rows)

    df_clean = _make_df(-0.12)
    df_spiked = _make_df(+50.0)

    # First prove the unsplit path DOES leak the post-boundary spike into pre-boundary day 9
    t_unsplit_c, _, u_unsplit_c, _ = align_ungridded_well_gnss(df_clean, "W1", "G1", max_gap_days=10.0)
    t_unsplit_s, _, u_unsplit_s, _ = align_ungridded_well_gnss(df_spiked, "W1", "G1", max_gap_days=10.0)
    assert 9 * day in t_unsplit_c
    idx_day9 = int(np.where(t_unsplit_c == 9 * day)[0][0])
    assert abs(u_unsplit_s[idx_day9] - u_unsplit_c[idx_day9]) > 10.0

    # With split_boundary_utc, NO post-boundary GNSS spike can alter ANY pre-boundary training label
    t_c, h_c, u_c, s_c = align_ungridded_well_gnss(
        df_clean, "W1", "G1", max_gap_days=10.0, split_boundary_utc=boundary
    )
    t_s, h_s, u_s, s_s = align_ungridded_well_gnss(
        df_spiked, "W1", "G1", max_gap_days=10.0, split_boundary_utc=boundary
    )

    # Straddling-gap well epochs (day 9 on left, day 11 on right) are excluded; no cross-boundary interp
    expected_times = np.array([2 * day, 6 * day, 14 * day, 16 * day], dtype=np.float64)
    np.testing.assert_array_equal(t_c, expected_times)
    np.testing.assert_array_equal(t_s, expected_times)
    assert np.all(np.diff(t_c) > 0.0)

    # Pre-boundary outputs must be bit-for-bit identical despite +50 m post-boundary GNSS spike
    pre_mask = t_c <= boundary
    assert int(np.sum(pre_mask)) == 2
    np.testing.assert_array_equal(t_c[pre_mask], t_s[pre_mask])
    np.testing.assert_array_equal(h_c[pre_mask], h_s[pre_mask])
    np.testing.assert_array_equal(u_c[pre_mask], u_s[pre_mask])
    np.testing.assert_array_equal(s_c[pre_mask], s_s[pre_mask])

    # Strictly anchored to first valid pre-boundary epoch
    assert t_c[0] <= boundary
    assert u_c[0] == 0.0
    assert u_s[0] == 0.0
    assert math.isclose(u_c[1], -0.04, rel_tol=1e-12, abs_tol=1e-12)
    # Post-boundary epochs still present and anchored to pre-boundary u_left[0] = -0.02
    assert math.isclose(u_c[2], -0.14 - (-0.02), rel_tol=1e-12, abs_tol=1e-12)
    assert u_s[2] > 10.0


# ---------------------------------------------------------------------------
# 2. Task-Targeted Bayesian EIG & CELF Active Sensor Selection
# ---------------------------------------------------------------------------


def _build_2d_aquifer_field(
    nx: int = 10,
    ny: int = 10,
    domain_km: float = 20.0,
    corr_len_km: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a realistic correlated 2D Matérn-3/2 aquifer covariance field."""
    xs = np.linspace(0.0, domain_km, nx)
    ys = np.linspace(0.0, domain_km, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    coords = np.column_stack([gx.ravel(), gy.ravel()])  # (100, 2)

    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # Spatially heterogeneous prior std (higher uncertainty in deep clay trough)
    trough_center = np.array([15.0, 15.0])
    dist_trough = np.linalg.norm(coords - trough_center, axis=-1)
    prior_std = 1.0 + 2.5 * np.exp(-0.5 * (dist_trough / 5.0) ** 2)

    # Matérn 3/2 correlation kernel + tiny nugget for strict positive definiteness
    scaled = math.sqrt(3.0) * dists / corr_len_km
    corr = (1.0 + scaled) * np.exp(-scaled)
    cov_prior = np.outer(prior_std, prior_std) * corr + 1e-4 * np.eye(coords.shape[0])
    cov_prior = 0.5 * (cov_prior + cov_prior.T)
    return coords, cov_prior


def test_compute_target_eig_exact_monotonicity_and_submodularity() -> None:
    # 1) Exact closed-form 1D Gaussian verification
    sigma_x2 = 4.0
    sigma_r2 = 0.5
    eig_1d = compute_target_eig(
        cov_prior=np.array([[sigma_x2]]),
        J_obs=np.array([[1.0]]),
        R_obs=np.array([[sigma_r2]]),
        G_target=np.array([[1.0]]),
    )
    expected_1d = 0.5 * math.log(1.0 + sigma_x2 / sigma_r2)
    assert math.isclose(eig_1d, expected_1d, rel_tol=1e-12, abs_tol=1e-12)

    # 2) Extreme SNR stability (R = 1e-10)
    eig_hi = compute_target_eig(
        cov_prior=np.array([[sigma_x2]]),
        J_obs=np.array([[1.0]]),
        R_obs=np.array([[1e-10]]),
        G_target=np.array([[1.0]]),
    )
    assert math.isclose(eig_hi, 0.5 * math.log(1.0 + sigma_x2 / 1e-10), rel_tol=1e-9)

    # 3) Monotonicity & diminishing returns (submodularity) on correlated aquifer field
    _, cov_prior = _build_2d_aquifer_field(nx=6, ny=6)
    n_state = cov_prior.shape[0]
    g_full = np.eye(n_state)

    def _eig_subset(indices: list[int], sigma: float = 0.35) -> float:
        if not indices:
            return compute_target_eig(
                cov_prior, np.zeros((0, n_state)), np.zeros((0, 0)), g_full
            )
        j_mat = np.zeros((len(indices), n_state), dtype=np.float64)
        for row, node in enumerate(indices):
            j_mat[row, node] = 1.0
        r_mat = (sigma ** 2) * np.eye(len(indices))
        return compute_target_eig(cov_prior, j_mat, r_mat, g_full)

    # Strict monotonicity as sensors are added
    e0 = _eig_subset([])
    e1 = _eig_subset([14])
    e2 = _eig_subset([14, 15])
    e3 = _eig_subset([14, 15, 21])
    assert e0 == 0.0
    assert e0 < e1 < e2 < e3

    # Diminishing returns (submodularity): A = {14} subset B = {14, 15}, new sensor s = 21
    gain_a = _eig_subset([14, 21]) - _eig_subset([14])
    gain_b = _eig_subset([14, 15, 21]) - _eig_subset([14, 15])
    assert gain_a > gain_b > 0.0


def test_select_sensors_celf_beats_random_and_uniform_by_25pct_per_dollar() -> None:
    coords, cov_prior = _build_2d_aquifer_field(nx=10, ny=10, domain_km=20.0, corr_len_km=4.5)
    n_state = coords.shape[0]

    # Task target: 4 critical infrastructure / canal-corridor subsidence points in the NE clay trough
    target_nodes = [
        idx
        for idx, (x, y) in enumerate(coords)
        if 12.0 <= x <= 18.0 and 12.0 <= y <= 18.0
    ]
    # Subsample 6 distinct target nodes across the critical subsidence zone
    target_nodes = target_nodes[:: max(1, len(target_nodes) // 6)][:6]
    g_target = np.zeros((len(target_nodes), n_state), dtype=np.float64)
    for r_idx, node in enumerate(target_nodes):
        g_target[r_idx, node] = 1.0

    # 100 candidate sensors (one per node) with realistic heterogeneous costs & noise
    rng = np.random.default_rng(2026)
    candidate_J = [np.eye(1, n_state, k=i, dtype=np.float64) for i in range(n_state)]
    candidate_sigma = rng.uniform(0.15, 0.45, size=n_state)
    # Realistic heterogeneous deployment cost ($20k - $120k, in $10k units -> 2.0 to 12.0)
    candidate_costs = rng.uniform(2.0, 12.0, size=n_state)
    budget = 30.0

    result = select_sensors_celf(
        cov_prior=cov_prior,
        candidate_J=candidate_J,
        candidate_sigma=candidate_sigma,
        candidate_costs=candidate_costs,
        G_target=g_target,
        budget=budget,
    )

    selected = result["selected_indices"]
    assert len(selected) >= 3
    assert len(selected) == len(set(selected)), "Duplicate sensors selected"
    assert result["total_cost"] <= budget + 1e-9
    assert math.isclose(
        result["total_cost"], float(np.sum(candidate_costs[selected])), rel_tol=1e-12
    )
    assert len(result["eig_trace"]) == len(selected)
    assert len(result["marginal_gains"]) == len(selected)
    assert np.all(np.diff(result["eig_trace"]) > 0.0)
    assert math.isclose(result["eig_trace"][-1], result["total_eig"], rel_tol=1e-9)
    assert math.isclose(sum(result["marginal_gains"]), result["total_eig"], rel_tol=1e-9)

    celf_eig_per_dollar = result["total_eig"] / result["total_cost"]

    def _eval_batch(indices: list[int]) -> tuple[float, float]:
        j_mat = np.vstack([candidate_J[i] for i in indices])
        r_mat = np.diag(candidate_sigma[indices] ** 2)
        eig_val = compute_target_eig(cov_prior, j_mat, r_mat, g_target)
        cost_val = float(np.sum(candidate_costs[indices]))
        return eig_val, cost_val

    # Baseline 1: Random feasible selection (50 deterministic trials filling budget)
    rand_rates: list[float] = []
    for seed in range(50):
        r_gen = np.random.default_rng(1000 + seed)
        perm = r_gen.permutation(n_state)
        chosen: list[int] = []
        spent = 0.0
        for idx in perm:
            if spent + candidate_costs[idx] <= budget + 1e-12:
                chosen.append(int(idx))
                spent += float(candidate_costs[idx])
        eig_r, cost_r = _eval_batch(chosen)
        rand_rates.append(eig_r / cost_r)
    mean_random_rate = float(np.mean(rand_rates))

    # Baseline 2: Fair 2D uniform spatial grid spanning all 4 quadrants of the 10x10 basin
    # Centers of 2x2 quadrants: (2,2), (2,7), (7,2), (7,7), plus center (5,5)
    uniform_candidates = [2 * 10 + 2, 2 * 10 + 7, 7 * 10 + 2, 7 * 10 + 7, 5 * 10 + 5]
    uniform_chosen: list[int] = []
    uniform_spent = 0.0
    for idx in uniform_candidates:
        if uniform_spent + candidate_costs[idx] <= budget + 1e-12:
            uniform_chosen.append(idx)
            uniform_spent += float(candidate_costs[idx])
    assert len(uniform_chosen) >= 3
    eig_u, cost_u = _eval_batch(uniform_chosen)
    uniform_rate = eig_u / cost_u

    # Must outperform both random and uniform by >= 25% EIG per dollar
    assert celf_eig_per_dollar >= 1.25 * mean_random_rate, (
        f"CELF ({celf_eig_per_dollar:.4f}) did not beat random ({mean_random_rate:.4f}) by >=25%"
    )
    assert celf_eig_per_dollar >= 1.25 * uniform_rate, (
        f"CELF ({celf_eig_per_dollar:.4f}) did not beat uniform ({uniform_rate:.4f}) by >=25%"
    )


def test_select_sensors_celf_matches_exact_greedy_and_handles_vector_sensors() -> None:
    _, cov_prior = _build_2d_aquifer_field(nx=4, ny=4, domain_km=12.0, corr_len_km=4.0)
    n_state = cov_prior.shape[0]
    g_target = np.eye(n_state)

    rng = np.random.default_rng(7)
    # Mix of scalar (1, d) and vector (2, d) sensor operators
    candidate_J = []
    for i in range(n_state):
        if i % 3 == 0 and i + 1 < n_state:
            j_mat = np.zeros((2, n_state), dtype=np.float64)
            j_mat[0, i] = 1.0
            j_mat[1, i + 1] = 1.0
            candidate_J.append(j_mat)
        else:
            candidate_J.append(np.eye(1, n_state, k=i, dtype=np.float64))
    candidate_sigma = rng.uniform(0.2, 0.5, size=n_state)
    candidate_costs = rng.uniform(1.0, 5.0, size=n_state)
    budget = 9.0

    celf_res = select_sensors_celf(
        cov_prior, candidate_J, candidate_sigma, candidate_costs, g_target, budget
    )

    # Brute-force (non-lazy) dual-pass greedy reference: cost-normalized vs. unnormalized
    def _brute_force_greedy(cost_normalized: bool) -> tuple[list[int], float, float]:
        sel: list[int] = []
        spent = 0.0
        curr = 0.0
        remaining = set(range(n_state))
        while True:
            best_idx = None
            best_score = 0.0
            best_eig = curr
            for idx in sorted(remaining):
                if spent + candidate_costs[idx] > budget + 1e-12:
                    continue
                trial = sel + [idx]
                j_mat = np.vstack([candidate_J[i] for i in trial])
                r_diag = np.concatenate(
                    [np.full(candidate_J[i].shape[0], candidate_sigma[i] ** 2) for i in trial]
                )
                eig_val = compute_target_eig(cov_prior, j_mat, np.diag(r_diag), g_target)
                gain = eig_val - curr
                score = (gain / candidate_costs[idx]) if cost_normalized else gain
                if score > best_score:
                    best_score = score
                    best_idx = idx
                    best_eig = eig_val
            if best_idx is None:
                break
            sel.append(best_idx)
            remaining.remove(best_idx)
            spent += float(candidate_costs[best_idx])
            curr = best_eig
        return sel, spent, curr

    sel_ratio, spent_ratio, eig_ratio = _brute_force_greedy(cost_normalized=True)
    sel_unit, spent_unit, eig_unit = _brute_force_greedy(cost_normalized=False)
    if eig_unit > eig_ratio + 1e-12:
        selected_ref, spent_ref, curr_eig = sel_unit, spent_unit, eig_unit
    elif eig_ratio > eig_unit + 1e-12:
        selected_ref, spent_ref, curr_eig = sel_ratio, spent_ratio, eig_ratio
    elif spent_unit < spent_ratio - 1e-12:
        selected_ref, spent_ref, curr_eig = sel_unit, spent_unit, eig_unit
    else:
        selected_ref, spent_ref, curr_eig = sel_ratio, spent_ratio, eig_ratio

    assert celf_res["selected_indices"] == selected_ref
    assert math.isclose(celf_res["total_eig"], curr_eig, rel_tol=1e-10)
    assert celf_res["total_eig"] >= max(eig_ratio, eig_unit) - 1e-10
    assert math.isclose(celf_res["total_cost"], spent_ref, rel_tol=1e-12)

    # Zero-budget edge case returns empty cleanly
    empty_res = select_sensors_celf(
        cov_prior, candidate_J, candidate_sigma, candidate_costs, g_target, budget=0.0
    )
    assert empty_res == {
        "selected_indices": [],
        "total_cost": 0.0,
        "total_eig": 0.0,
        "eig_trace": [],
        "marginal_gains": [],
    }


def test_select_sensors_celf_dual_pass_beats_ratio_only_knapsack_trap() -> None:
    # Classic heterogeneous-cost knapsack trap for single-pass ratio-only greedy:
    # Budget = 10.0
    # - Sensor 0 (cheap decoy): cost = 1.0, low EIG (~0.347 nats) -> high EIG/cost (~0.347)
    # - Sensor 1 (expensive high-value): cost = 9.5, high EIG (~2.307 nats) -> lower EIG/cost (~0.243)
    # Because c_0 + c_1 = 10.5 > 10.0, single-pass ratio-only greedy picks [0] and gets
    # blocked from selecting [1], achieving only ~0.347 nats instead of ~2.307 nats.
    cov_prior = np.diag([1.0, 100.0])
    g_target = np.eye(2)
    candidate_J = [
        np.array([[1.0, 0.0]]),
        np.array([[0.0, 1.0]]),
    ]
    candidate_sigma = np.array([1.0, 1.0])
    candidate_costs = np.array([1.0, 9.5])
    budget = 10.0

    eig_cheap = compute_target_eig(cov_prior, candidate_J[0], np.array([[1.0]]), g_target)
    eig_expensive = compute_target_eig(cov_prior, candidate_J[1], np.array([[1.0]]), g_target)

    # Verify the trap condition holds: cheap has higher gain/cost, but much lower total EIG
    assert (eig_cheap / candidate_costs[0]) > (eig_expensive / candidate_costs[1])
    assert eig_expensive > 5.0 * eig_cheap

    res = select_sensors_celf(
        cov_prior=cov_prior,
        candidate_J=candidate_J,
        candidate_sigma=candidate_sigma,
        candidate_costs=candidate_costs,
        G_target=g_target,
        budget=budget,
    )

    assert set(res.keys()) == {
        "selected_indices",
        "total_cost",
        "total_eig",
        "eig_trace",
        "marginal_gains",
    }
    assert res["selected_indices"] == [1]
    assert math.isclose(res["total_cost"], 9.5, rel_tol=1e-12)
    assert math.isclose(res["total_eig"], eig_expensive, rel_tol=1e-12)
    assert res["total_eig"] > 5.0 * eig_cheap
    assert len(res["eig_trace"]) == 1 and math.isclose(res["eig_trace"][0], eig_expensive, rel_tol=1e-12)
    assert len(res["marginal_gains"]) == 1 and math.isclose(
        res["marginal_gains"][0], eig_expensive, rel_tol=1e-12
    )

