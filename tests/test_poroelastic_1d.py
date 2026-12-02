"""Analytical & physical-invariant verification for 1D poroelastic aquitard consolidation."""

from __future__ import annotations

import numpy as np

from natural_model.physics import (
    AquitardParams,
    simulate_aquitard_1d,
    terzaghi_analytical_degree,
)


def test_matches_analytical_terzaghi_fourier_series() -> None:
    """Numerical Crank-Nicolson consolidation must match exact Terzaghi U(T_v) within < 0.5%."""
    params = AquitardParams(
        thickness_m=20.0,
        Kv_m_per_s=1e-9,
        S_ske_m_inv=1e-4,
        S_skv_m_inv=1e-3,
        S_sw_m_inv=0.0,
    )
    tau = params.tau_c_elastic_sec
    times = np.linspace(0.0, 2.0 * tau, 401)
    dh = -10.0

    # Keep preconsolidation head far below step so response is strictly linear elastic
    res = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=np.full_like(times, dh),
        h_bot_m=np.full_like(times, dh),
        h_init_m=0.0,
        h_pre_init_m=-100.0,
        nz=61,
        include_overburden_coupling=False,
    )
    u_inf = -params.S_ske_m_inv * params.thickness_m * (-dh)
    assert np.allclose(res.u_z_plastic_m, 0.0, atol=1e-12)

    for idx in (20, 50, 100, 200, 300, 400):
        tv = times[idx] / tau
        u_exact = terzaghi_analytical_degree(tv)
        u_num = res.u_z_total_m[idx] / u_inf
        assert abs(u_num - u_exact) < 0.005, f"At T_v={tv:.3f}: num={u_num:.4f} vs exact={u_exact:.4f}"


def test_elastoplastic_irreversibility_and_zombie_subsidence() -> None:
    """Verifies (1) strict non-negative plastic compaction (u_z_plastic monotonically <= 0),
    (2) wet-year head recovery rebounds only elastically (< 15% of drought compaction), and
    (3) thick-clay hydrodynamic lag ('zombie subsidence') continues compacting after drought trough."""
    sec_per_yr = 365.25 * 86400.0
    params = AquitardParams(
        thickness_m=30.0,
        Kv_m_per_s=1.0e-10,       # Thick Corcoran-Clay-scale aquitard (tau_c,v ~ decades)
        S_ske_m_inv=5.0e-5,
        S_skv_m_inv=1.5e-3,       # 30x compliance cliff across preconsolidation head
        S_y=0.12,
    )
    # 2-year drought drawdown (-20 m) followed by 1-year rapid wet-year recovery (+15 m)
    times = np.linspace(0.0, 3.0 * sec_per_yr, 361)
    t_yr = times / sec_per_yr
    h_bot = np.where(t_yr <= 2.0, -10.0 * t_yr, -20.0 + 15.0 * (t_yr - 2.0))
    h_top = np.where(t_yr <= 2.0, -2.0 * t_yr, -4.0 + 3.0 * (t_yr - 2.0))

    res = simulate_aquitard_1d(
        params=params,
        times_sec=times,
        h_top_m=h_top,
        h_bot_m=h_bot,
        h_init_m=0.0,
        h_pre_init_m=-2.0,
        nz=51,
        include_overburden_coupling=True,
    )

    # 1. Strict irreversibility: plastic displacement u_z_plastic <= 0 and non-increasing
    assert res.max_plastic_rebound_violation == 0.0
    assert np.all(np.diff(res.u_z_plastic_m) <= 1e-12)
    assert res.u_z_plastic_m[-1] < -0.04  # Substantial permanent clay compaction (> 40 mm, scales with sqrt(c_v * t))

    # 2. Zombie subsidence: right after drought trough (t=2.0 -> 2.25 yr), boundary head is
    #    already rising sharply, yet interior clay continues draining & plastic compaction grows!
    idx_trough = int(np.argmin(np.abs(t_yr - 2.0)))
    idx_post = int(np.argmin(np.abs(t_yr - 2.25)))
    assert h_bot[idx_post] > h_bot[idx_trough] + 3.0  # Aquifer recovering strongly
    assert res.u_z_plastic_m[idx_post] < res.u_z_plastic_m[idx_trough] - 1e-3  # Delayed clay still compacting!

    # 3. Wet-year hysteresis: even after recovering 75% of confined head drop, total vertical
    #    rebound is tiny (< 15% of maximum compaction) because S_ske << S_skv
    max_subsidence = -float(np.min(res.u_z_total_m))
    final_subsidence = -float(res.u_z_total_m[-1])
    rebound_fraction = (max_subsidence - final_subsidence) / max_subsidence
    assert rebound_fraction < 0.15, f"Unrealistic elastic rebound fraction: {rebound_fraction:.3f}"
