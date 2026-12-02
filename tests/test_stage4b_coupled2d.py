"""Stage 4 Option B tests: 2D lateral flow, multi-layer aquitard parity, and tri-basin interference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.run_stage4b_coupled2d_benchmark import run_stage4b_coupled2d_benchmark
from natural_model.coupled2d import (
    Aquifer2DGrid,
    AquitardLayerSpec,
    CoupledBasin2DSolver,
    simulate_multilayer_grid_2d,
    simulate_multilayer_stack_1d,
    solve_aquifer_2d,
    theis_analytical_drawdown,
)
from natural_model.physics.poroelastic_1d import AquitardParams
from natural_model.schema import load_basin_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("include_overburden_coupling", [False, True])
@pytest.mark.parametrize("initial_excess_head_m", [0.0, 4.0])
def test_vectorized_multilayer_grid_matches_unmodified_1d_solver_exact(
    include_overburden_coupling: bool,
    initial_excess_head_m: float,
) -> None:
    """Vectorized 2D Thomas multi-layer grid solver must match unmodified simulate_aquitard_1d to < 1e-12."""
    p1 = AquitardParams(thickness_m=10.0, Kv_m_per_s=2.0e-9, S_ske_m_inv=1.0e-4, S_skv_m_inv=1.2e-3)
    p2 = AquitardParams(thickness_m=18.0, Kv_m_per_s=8.0e-10, S_ske_m_inv=6.0e-5, S_skv_m_inv=9.0e-4)
    layers = [
        AquitardLayerSpec("clay_upper", p1, upper_aquifer_idx=0, lower_aquifer_idx=1, initial_excess_head_m=initial_excess_head_m),
        AquitardLayerSpec("clay_lower", p2, upper_aquifer_idx=0, lower_aquifer_idx=1, initial_excess_head_m=0.5 * initial_excess_head_m),
    ]
    # Non-uniform time grid
    times = np.concatenate([[0.0], np.geomspace(5.0 * 86400.0, 2.0 * 365.25 * 86400.0, 36)])
    h_u_00 = -4.0 * np.sin(np.pi * times / times[-1])
    h_l_00 = -16.0 * (times / times[-1]) + 3.0 * np.sin(2.0 * np.pi * times / times[-1])
    h_u_11 = -2.0 * (times / times[-1])
    h_l_11 = -8.0 * np.sin(np.pi * times / times[-1])

    heads_4d = np.zeros((2, times.size, 2, 2), dtype=np.float64)
    heads_4d[0, :, 0, 0] = h_u_00
    heads_4d[1, :, 0, 0] = h_l_00
    heads_4d[0, :, 1, 1] = h_u_11
    heads_4d[1, :, 1, 1] = h_l_11

    scale_2d = np.array([[1.0, 0.0], [0.5, 1.0]], dtype=np.float64)
    grid_res = simulate_multilayer_grid_2d(
        layers,
        times,
        heads_4d,
        thickness_scale_2d=scale_2d,
        nz_per_layer=21,
        include_overburden_coupling=include_overburden_coupling,
    )
    assert grid_res.max_plastic_rebound_violation == 0.0
    # Bedrock cell (scale=0.0) must have exactly zero compaction
    assert np.all(grid_res.u_z_total_m[:, 0, 1] == 0.0)

    for j, i in ((0, 0), (1, 1)):
        ref_1d = simulate_multilayer_stack_1d(
            layers=layers,
            times_sec=times,
            aquifer_heads_m=heads_4d[:, :, j, i],
            nz_per_layer=21,
            include_overburden_coupling=include_overburden_coupling,
        )
        assert np.allclose(grid_res.u_z_elastic_m[:, j, i], ref_1d.u_z_elastic_m, atol=1e-12, rtol=1e-11)
        assert np.allclose(grid_res.u_z_plastic_m[:, j, i], ref_1d.u_z_plastic_m, atol=1e-12, rtol=1e-11)
        assert np.allclose(grid_res.u_z_total_m[:, j, i], ref_1d.u_z_total_m, atol=1e-12, rtol=1e-11)


def test_multilayer_grid_rejects_nz_below_5() -> None:
    p1 = AquitardParams(thickness_m=10.0, Kv_m_per_s=2.0e-9, S_ske_m_inv=1.0e-4, S_skv_m_inv=1.2e-3)
    layers = [AquitardLayerSpec("clay", p1, upper_aquifer_idx=0, lower_aquifer_idx=1)]
    times = np.array([0.0, 86400.0])
    heads = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError, match="nz must be >= 5"):
        simulate_multilayer_grid_2d(layers, times, heads, nz_per_layer=3)


def test_heterogeneous_2d_aquifer_harmonic_flux_conservation_and_anisotropic_theis() -> None:
    """Sharp 100x T jump preserves exact conservation; anisotropic dx != dy matches Theis W(u)."""
    nx = ny = 15
    T = np.full((ny, nx), 1.0e-2, dtype=np.float64)
    T[:, :7] = 1.0e-4  # 100x jump across volcanic/alluvial boundary
    S = np.full((ny, nx), 1.0e-3, dtype=np.float64)
    grid = Aquifer2DGrid(nx=nx, ny=ny, dx_m=500.0, dy_m=500.0, transmissivity_m2_per_s=T, storativity=S, boundary_type="neumann")
    times = np.linspace(0.0, 90.0 * 86400.0, 19)
    src = np.zeros((ny, nx), dtype=np.float64)
    src[7, 10] = -0.15
    src[7, 3] = 0.05
    res = solve_aquifer_2d(grid, times, h_init_m=0.0, source_m3_per_s=src)
    assert res.max_relative_mass_residual < 1e-12
    assert res.max_antisymmetry_error < 1e-14
    dS_tot = float(np.sum(grid.cell_area_m2 * S * (res.head_m[-1] - res.head_m[0])))
    net_vol = float(np.sum(src) * (times[-1] - times[0]))
    assert abs(dS_tot - net_vol) / abs(net_vol) < 1e-12

    # Anisotropic dx != dy Theis test (65x33 with dx=400m, dy=800m)
    nx_a, ny_a, dx_a, dy_a = 65, 33, 400.0, 800.0
    T0, S0, Q = 1.0e-2, 1.0e-3, 0.20
    t_end = 10.0 * 86400.0
    t_a = np.concatenate([[0.0], np.geomspace(0.05 * 86400.0, t_end, 35)])
    g_a = Aquifer2DGrid(nx=nx_a, ny=ny_a, dx_m=dx_a, dy_m=dy_a, transmissivity_m2_per_s=np.full((ny_a, nx_a), T0), storativity=np.full((ny_a, nx_a), S0), boundary_type="dirichlet")
    src_a = np.zeros((ny_a, nx_a), dtype=np.float64)
    cx_a, cy_a = nx_a // 2, ny_a // 2
    src_a[cy_a, cx_a] = -Q
    r_a = solve_aquifer_2d(g_a, t_a, source_m3_per_s=src_a)
    offs_x = np.arange(4, 15)
    offs_y = np.arange(2, 8)
    err_x = float(np.linalg.norm(-r_a.head_m[-1, cy_a, cx_a + offs_x] - theis_analytical_drawdown(offs_x * dx_a, t_end, Q, T0, S0)) / np.linalg.norm(theis_analytical_drawdown(offs_x * dx_a, t_end, Q, T0, S0)))
    err_y = float(np.linalg.norm(-r_a.head_m[-1, cy_a + offs_y, cx_a] - theis_analytical_drawdown(offs_y * dy_a, t_end, Q, T0, S0)) / np.linalg.norm(theis_analytical_drawdown(offs_y * dy_a, t_end, Q, T0, S0)))
    assert err_x < 0.035 and err_y < 0.035
    assert r_a.max_relative_mass_residual < 1e-12


def test_coupled_2d_pure_pumping_physical_sign_and_3res_closure_and_partial_mar() -> None:
    """Pure confined pumping must draw all 3 reservoirs down (h_u <= 0, h_l <= 0) with exact 3-reservoir closure."""
    tule_cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")
    solver = CoupledBasin2DSolver.from_basin_config(tule_cfg, nx=17, ny=17, domain_km=16.0)
    times = np.linspace(0.0, 3.0 * 365.25 * 86400.0, 19)
    q_l = np.zeros((17, 17), dtype=np.float64)
    q_l[8, 8] = -0.35
    res = solver.run_coupled(times_sec=times, q_lower_m3_per_s=q_l, n_picard=10)

    assert res.max_relative_mass_residual < 1e-12
    assert res.picard_coupling_residual < 1e-10
    assert res.max_antisymmetry_error < 1e-12
    assert res.max_plastic_rebound_violation == 0.0
    # Discrete maximum principle: pure pumping NEVER raises upper or lower head above 0
    assert float(np.max(res.h_upper_m)) <= 1e-12
    assert float(np.max(res.h_lower_m)) <= 1e-12
    assert float(np.min(res.h_upper_m)) < 0.0
    assert float(np.min(res.h_lower_m)) < -1.0

    # Independent global 3-reservoir storage check: dS_u + dS_l + dS_clay == Q_pump * T_total
    area = solver.upper_grid.cell_area_m2
    dS_u = float(np.sum(area * solver.upper_grid.storativity * (res.h_upper_m[-1] - res.h_upper_m[0])))
    dS_l = float(np.sum(area * solver.lower_grid.storativity * (res.h_lower_m[-1] - res.h_lower_m[0])))
    dS_clay_skel = float(np.sum(area * (res.u_z_total_m[-1] - res.u_z_total_m[0])))
    assert dS_u < 0.0 and dS_l < 0.0 and dS_clay_skel < 0.0
    q_tot = float(np.sum(q_l) * (times[-1] - times[0]))
    # Skeletal compaction + aquifer storage accounts for >99% of pumped volume (remainder is tiny S_sw water compressibility)
    assert abs((dS_u + dS_l + dS_clay_skel) - q_tot) / abs(q_tot) < 0.01

    # Partial MAR recharge grades smoothly between 0% and 100%
    partial_mar = solver.simulate_neighbor_pumping_interference(
        neighbor_pump_m3_per_s=0.35,
        mar_recharge_m3_per_s=0.05,
        horizon_years=3.0,
        n_steps=18,
    )
    assert 10.0 < partial_mar.mar_plastic_arrest_pct < 99.0


def test_stage4b_coupled2d_benchmark_passes_all_gates(tmp_path: Path) -> None:
    rep = run_stage4b_coupled2d_benchmark(REPO_ROOT, out_json=tmp_path / "s4b.json")
    assert rep["overall_pass"] is True, f"Failed Stage 4B gates: {rep['gates']}"
    assert rep["zero_shot_physics_sha256_intact"] is True
    assert rep["analytical_suite"]["theis_2d"]["rel_l2_error"] < 0.035
    assert rep["analytical_suite"]["hantush_jacob_2d"]["rel_l2_error"] < 0.040
    assert rep["analytical_suite"]["multilayer_terzaghi"]["max_normalized_error"] < 0.01
    c2d = rep["analytical_suite"]["coupled_2d_mass_closure"]
    assert c2d["max_relative_mass_residual"] < 1e-10
    assert c2d["picard_coupling_residual"] < 1e-8
    assert c2d["max_h_upper_m"] <= 1e-12 and c2d["max_h_lower_m"] <= 1e-12
    assert rep["tri_basin_interference"]["heterogeneous_margin_tilt"]["contrast_ratio"] >= 3.0
    assert set(rep["tri_basin_interference"]["basins"].keys()) == {"tule_5_022_13", "konya_kcb", "mexico_cdmx"}


def test_coupled2d_cli_sanity_check() -> None:
    from natural_model.cli import main as cli_main

    assert cli_main(["coupled2d-sanity"]) == 0
