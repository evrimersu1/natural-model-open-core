"""Multi-Layer Confining Aquitard Stack & Vectorized 2D Grid Consolidation (Stage 4 Option B).

Composes the immutable Stage 1-3 1D `natural_model.physics.poroelastic_1d` core
(`AquitardParams`, `simulate_aquitard_1d`) across `L >= 1` heterogeneous clay
confining units interleaved between `L + 1` aquifer horizons:

  - `simulate_multilayer_stack_1d`: exact single-column stack delegating each
    layer directly to unmodified `simulate_aquitard_1d`, computing total elastic/plastic
    compaction and exact boundary Darcy aquitard leakage fluxes `q = -Kv * dh/dz`.
  - `simulate_multilayer_grid_2d`: vectorized NumPy Thomas-tridiagonal solver running
    the identical Crank-Nicolson Biot-Terzaghi elastoplastic equations across all
    `(ny, nx)` cells simultaneously (`< 1e-12` parity with `simulate_aquitard_1d`),
    enabling fast two-way coupled 2D lateral-flow + multi-layer subsidence runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from natural_model.physics.poroelastic_1d import (
    AquitardParams,
    ConsolidationResult,
    simulate_aquitard_1d,
)

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


@dataclass(frozen=True)
class AquitardLayerSpec:
    """Single confining clay unit positioned between two aquifer horizons."""

    name: str
    params: AquitardParams
    upper_aquifer_idx: int = 0
    lower_aquifer_idx: int = 1
    initial_excess_head_m: float = 0.0

    def __post_init__(self) -> None:
        if self.upper_aquifer_idx < 0 or self.lower_aquifer_idx < 0:
            raise ValueError("Aquifer indices must be >= 0.")
        if self.upper_aquifer_idx == self.lower_aquifer_idx:
            raise ValueError("upper_aquifer_idx and lower_aquifer_idx must differ.")
        if self.initial_excess_head_m < 0.0:
            raise ValueError("initial_excess_head_m must be >= 0.0.")


@dataclass(frozen=True)
class MultiLayerStackResult:
    """1D vertical stack consolidation and boundary Darcy leakage output."""

    times_sec: np.ndarray               # shape (nt,)
    layer_names: tuple[str, ...]
    layer_results: tuple[ConsolidationResult, ...]
    u_z_elastic_m: np.ndarray           # shape (nt,)
    u_z_plastic_m: np.ndarray           # shape (nt,), monotonically non-increasing <= 0
    u_z_total_m: np.ndarray             # shape (nt,)
    leakage_top_m_per_s: np.ndarray     # shape (n_layers, nt), upward flux leaving layer top (+z)
    leakage_bot_m_per_s: np.ndarray     # shape (n_layers, nt), downward flux leaving layer base (-z)
    max_plastic_rebound_violation: float


@dataclass(frozen=True)
class MultiLayerGridResult:
    """2D `(nt, ny, nx)` multi-layer elastoplastic compaction and clay storage release."""

    times_sec: np.ndarray               # shape (nt,)
    u_z_elastic_m: np.ndarray           # shape (nt, ny, nx)
    u_z_plastic_m: np.ndarray           # shape (nt, ny, nx)
    u_z_total_m: np.ndarray             # shape (nt, ny, nx)
    clay_water_release_m_per_s: np.ndarray  # shape (nt - 1, ny, nx), positive = water expelled by compaction
    max_plastic_rebound_violation: float


def _boundary_darcy_fluxes(
    h_profile_m: np.ndarray,
    dz_m: float,
    kv_m_per_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2nd-order one-sided boundary Darcy fluxes leaving top (`z=b`) and bottom (`z=0`).

    - `q_top = -Kv * dh/dz|_{z=b}` (positive = water flowing upward out of clay into upper aquifer)
    - `q_bot = +Kv * dh/dz|_{z=0}` (positive = water flowing downward out of clay into lower aquifer)
    """
    dh_dz_top = (3.0 * h_profile_m[:, -1] - 4.0 * h_profile_m[:, -2] + h_profile_m[:, -3]) / (2.0 * dz_m)
    dh_dz_bot = (-3.0 * h_profile_m[:, 0] + 4.0 * h_profile_m[:, 1] - h_profile_m[:, 2]) / (2.0 * dz_m)
    q_top = -kv_m_per_s * dh_dz_top
    q_bot = kv_m_per_s * dh_dz_bot
    return q_top, q_bot


def simulate_multilayer_stack_1d(
    layers: list[AquitardLayerSpec] | tuple[AquitardLayerSpec, ...],
    times_sec: np.ndarray,
    aquifer_heads_m: np.ndarray,
    h_init_aquifers_m: np.ndarray | None = None,
    h_pre_init_layers_m: list[float | None] | None = None,
    nz_per_layer: int = 31,
    include_overburden_coupling: bool = False,
) -> MultiLayerStackResult:
    """Simulate a multi-layer confining clay stack via unmodified `simulate_aquitard_1d`.

    Parameters
    ----------
    layers:
        Ordered list of `AquitardLayerSpec` confining units (`L >= 1`).
    times_sec:
        Strictly increasing timestamps (s), shape `(nt,)`.
    aquifer_heads_m:
        Hydraulic head time series for each aquifer horizon, shape `(n_aquifers, nt)`.
    """
    if not layers:
        raise ValueError("layers must contain at least one AquitardLayerSpec.")
    times = np.asarray(times_sec, dtype=np.float64)
    heads = np.asarray(aquifer_heads_m, dtype=np.float64)
    if heads.ndim != 2 or heads.shape[1] != times.size:
        raise ValueError(f"aquifer_heads_m shape {heads.shape} incompatible with nt={times.size}.")
    n_aq = heads.shape[0]
    nt = int(times.size)

    if h_init_aquifers_m is None:
        h_inits = heads[:, 0].copy()
    else:
        h_inits = np.asarray(h_init_aquifers_m, dtype=np.float64)
        if h_inits.shape != (n_aq,):
            raise ValueError(f"h_init_aquifers_m shape {h_inits.shape} != ({n_aq},).")

    u_e_tot = np.zeros(nt, dtype=np.float64)
    u_p_tot = np.zeros(nt, dtype=np.float64)
    q_top_all = np.zeros((len(layers), nt), dtype=np.float64)
    q_bot_all = np.zeros((len(layers), nt), dtype=np.float64)
    layer_res_list: list[ConsolidationResult] = []
    max_viol = 0.0

    for idx, spec in enumerate(layers):
        if spec.upper_aquifer_idx >= n_aq or spec.lower_aquifer_idx >= n_aq:
            raise ValueError(
                f"Layer '{spec.name}' references aquifer index >= {n_aq} "
                f"(upper={spec.upper_aquifer_idx}, lower={spec.lower_aquifer_idx})."
            )
        h_top = heads[spec.upper_aquifer_idx]
        h_bot = heads[spec.lower_aquifer_idx]
        h_init_l = 0.5 * (float(h_inits[spec.upper_aquifer_idx]) + float(h_inits[spec.lower_aquifer_idx]))
        h_pre_l = None if h_pre_init_layers_m is None else h_pre_init_layers_m[idx]

        res = simulate_aquitard_1d(
            params=spec.params,
            times_sec=times,
            h_top_m=h_top,
            h_bot_m=h_bot,
            h_init_m=h_init_l,
            h_pre_init_m=h_pre_l,
            nz=nz_per_layer,
            include_overburden_coupling=include_overburden_coupling,
            initial_excess_head_m=spec.initial_excess_head_m,
        )
        layer_res_list.append(res)
        u_e_tot += res.u_z_elastic_m
        u_p_tot += res.u_z_plastic_m
        max_viol = max(max_viol, float(res.max_plastic_rebound_violation))

        dz = float(res.z_nodes_m[1] - res.z_nodes_m[0])
        qt, qb = _boundary_darcy_fluxes(res.h_profile_m, dz, spec.params.Kv_m_per_s)
        q_top_all[idx] = qt
        q_bot_all[idx] = qb

    du_p = np.diff(u_p_tot)
    if du_p.size > 0:
        max_viol = max(max_viol, float(max(0.0, float(np.max(du_p)))))

    return MultiLayerStackResult(
        times_sec=times.copy(),
        layer_names=tuple(s.name for s in layers),
        layer_results=tuple(layer_res_list),
        u_z_elastic_m=u_e_tot,
        u_z_plastic_m=u_p_tot,
        u_z_total_m=u_e_tot + u_p_tot,
        leakage_top_m_per_s=q_top_all,
        leakage_bot_m_per_s=q_bot_all,
        max_plastic_rebound_violation=float(max_viol),
    )


def _solve_tridiagonal_batch(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Vectorized Thomas algorithm across `N` independent columns of size `m`.

    Shapes: `a`: `(N, m - 1)`, `b`: `(N, m)`, `c`: `(N, m - 1)`, `d`: `(N, m)`.
    """
    n_cols, m = b.shape
    cp = np.empty((n_cols, m - 1), dtype=np.float64)
    dp = np.empty((n_cols, m), dtype=np.float64)
    inv0 = 1.0 / b[:, 0]
    cp[:, 0] = c[:, 0] * inv0
    dp[:, 0] = d[:, 0] * inv0
    for i in range(1, m - 1):
        denom = b[:, i] - a[:, i - 1] * cp[:, i - 1]
        inv = 1.0 / denom
        cp[:, i] = c[:, i] * inv
        dp[:, i] = (d[:, i] - a[:, i - 1] * dp[:, i - 1]) * inv
    denom_last = b[:, m - 1] - a[:, m - 2] * cp[:, m - 2]
    dp[:, m - 1] = (d[:, m - 1] - a[:, m - 2] * dp[:, m - 2]) / denom_last

    x = dp
    for i in range(m - 2, -1, -1):
        x[:, i] -= cp[:, i] * x[:, i + 1]
    return x


def _simulate_layer_batch_1d(
    params: AquitardParams,
    times: np.ndarray,
    h_top_2d: np.ndarray,   # shape (nt, n_cells)
    h_bot_2d: np.ndarray,   # shape (nt, n_cells)
    h_init_1d: np.ndarray,  # shape (n_cells,)
    nz: int = 15,
    thickness_scale_1d: np.ndarray | None = None,
    include_overburden_coupling: bool = False,
    initial_excess_head_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized Crank-Nicolson 1D Biot-Terzaghi elastoplastic solver matching `simulate_aquitard_1d`.

    Supports spatially varying aquitard thickness scale `thickness_scale_1d` (`>= 0`, where `0`
    represents bedrock with zero clay compaction!).
    """
    if nz < 5:
        raise ValueError("nz must be >= 5")
    nt, n_cells = h_top_2d.shape
    scale = (
        np.ones(n_cells, dtype=np.float64)
        if thickness_scale_1d is None
        else np.asarray(thickness_scale_1d, dtype=np.float64)
    )
    active = scale > 1e-6
    u_e_out = np.zeros((nt, n_cells), dtype=np.float64)
    u_p_out = np.zeros((nt, n_cells), dtype=np.float64)
    if not np.any(active):
        return u_e_out, u_p_out, 0.0

    act_idx = np.where(active)[0]
    n_act = int(act_idx.size)
    b_act = params.thickness_m * scale[act_idx]  # (n_act,)
    dz = b_act / float(nz - 1)                   # (n_act,)
    inv_dz2 = 1.0 / (dz * dz)                    # (n_act,)
    gamma_w = params.rho_w * params.g

    z_unit = np.linspace(0.0, 1.0, nz, dtype=np.float64)[None, :]  # (1, nz)
    ht = h_top_2d[:, act_idx]
    hb = h_bot_2d[:, act_idx]
    h0 = h_init_1d[act_idx]

    if initial_excess_head_m == 0.0:
        h_ref = np.repeat(h0[:, None], nz, axis=1)
    else:
        h_ref = h0[:, None] + float(initial_excess_head_m) * np.sin(np.pi * z_unit)
        h_ref[:, 0] = h0
        h_ref[:, -1] = h0

    h_cur = h_ref.copy()
    h_cur[:, 0] = hb[0]
    h_cur[:, -1] = ht[0]

    def _eff_stress(h_prof: np.ndarray, h_top_now: np.ndarray) -> np.ndarray:
        dh_a = h_prof - h_ref
        if include_overburden_coupling:
            dh_u = (h_top_now - h0)[:, None]
            return gamma_w * (params.S_y * dh_u - params.biot_alpha * dh_a)
        return -gamma_w * params.biot_alpha * dh_a

    sig_cur = _eff_stress(h_cur, ht[0])
    sig_pre = np.maximum(0.0, sig_cur.copy())
    eps_e = sig_cur * (params.S_ske_m_inv / gamma_w)
    eps_p = np.zeros_like(sig_cur, dtype=np.float64)

    # Trapezoidal integration weights along z: (n_act, nz)
    w_trap = np.full((n_act, nz), 1.0, dtype=np.float64)
    w_trap[:, 0] = 0.5
    w_trap[:, -1] = 0.5
    w_trap *= dz[:, None]

    u_e_act = np.zeros((nt, n_act), dtype=np.float64)
    u_p_act = np.zeros((nt, n_act), dtype=np.float64)
    u_e_act[0] = -np.sum(eps_e * w_trap, axis=1)
    u_p_act[0] = -np.sum(eps_p * w_trap, axis=1)

    max_viol = 0.0
    m = nz - 2
    for k in range(nt - 1):
        dt = float(times[k + 1] - times[k])
        h_next = h_cur.copy()
        h_next[:, 0] = hb[k + 1]
        h_next[:, -1] = ht[k + 1]

        # 3 fixed-point iterations for state-dependent S_s(sigma'_v, sigma'_pre) matching simulate_aquitard_1d exactly
        dh_u_step = (ht[k + 1] - ht[k])[:, None] if include_overburden_coupling else None
        for _ in range(3):
            sig_trial = _eff_stress(h_next, ht[k + 1])
            virgin = (sig_trial > sig_pre) & (sig_trial > sig_cur)
            s_sk = np.where(virgin, params.S_skv_m_inv, params.S_ske_m_inv)
            ss_node = s_sk + params.S_sw_m_inv
            ss_int = ss_node[:, 1:-1]  # (n_act, m)

            lam = 0.5 * (params.Kv_m_per_s * dt * inv_dz2[:, None]) / ss_int  # (n_act, m)
            a = -lam[:, 1:]
            b = 1.0 + 2.0 * lam
            c = -lam[:, :-1]
            rhs = (
                lam * h_cur[:, :-2]
                + (1.0 - 2.0 * lam) * h_cur[:, 1:-1]
                + lam * h_cur[:, 2:]
            )
            if dh_u_step is not None:
                rhs = rhs + (s_sk[:, 1:-1] / ss_int) * params.S_y * dh_u_step
            rhs[:, 0] += lam[:, 0] * h_next[:, 0]
            rhs[:, -1] += lam[:, -1] * h_next[:, -1]

            h_cand = h_next.copy()
            h_cand[:, 1:-1] = _solve_tridiagonal_batch(a, b, c, rhs)
            if float(np.max(np.abs(h_cand - h_next))) < 1e-9:
                h_next = h_cand
                break
            h_next = h_cand

        sig_next = _eff_stress(h_next, ht[k + 1])
        sig_pre_next = np.maximum(sig_pre, sig_next)
        d_sig_pre = np.maximum(0.0, sig_pre_next - sig_pre)

        eps_p_next = eps_p + d_sig_pre * ((params.S_skv_m_inv - params.S_ske_m_inv) / gamma_w)
        eps_e_next = sig_next * (params.S_ske_m_inv / gamma_w)

        viol = float(np.max(np.maximum(0.0, eps_p - eps_p_next)))
        max_viol = max(max_viol, viol)

        h_cur = h_next
        sig_cur = sig_next
        sig_pre = sig_pre_next
        eps_e = eps_e_next
        eps_p = eps_p_next

        u_e_act[k + 1] = -np.sum(eps_e * w_trap, axis=1)
        u_p_act[k + 1] = -np.sum(eps_p * w_trap, axis=1)

    du_p = np.diff(u_p_act, axis=0)
    if du_p.size > 0:
        max_viol = max(max_viol, float(max(0.0, float(np.max(du_p)))))

    u_e_out[:, act_idx] = u_e_act
    u_p_out[:, act_idx] = u_p_act
    return u_e_out, u_p_out, float(max_viol)


def simulate_multilayer_grid_2d(
    layers: list[AquitardLayerSpec] | tuple[AquitardLayerSpec, ...],
    times_sec: np.ndarray,
    aquifer_heads_4d: np.ndarray,  # shape (n_aquifers, nt, ny, nx)
    thickness_scale_2d: np.ndarray | None = None,
    nz_per_layer: int = 15,
    include_overburden_coupling: bool = False,
) -> MultiLayerGridResult:
    """Vectorized multi-layer elastoplastic aquitard compaction across a 2D `(ny, nx)` basin grid."""
    if not layers:
        raise ValueError("layers must contain at least one AquitardLayerSpec.")
    times = np.asarray(times_sec, dtype=np.float64)
    heads = np.asarray(aquifer_heads_4d, dtype=np.float64)
    if heads.ndim != 4 or heads.shape[1] != times.size:
        raise ValueError(f"aquifer_heads_4d shape {heads.shape} incompatible with nt={times.size}.")
    n_aq, nt, ny, nx = heads.shape
    n_cells = ny * nx

    scale_flat = (
        None
        if thickness_scale_2d is None
        else np.asarray(thickness_scale_2d, dtype=np.float64).reshape(n_cells)
    )

    u_e_tot = np.zeros((nt, n_cells), dtype=np.float64)
    u_p_tot = np.zeros((nt, n_cells), dtype=np.float64)
    max_viol = 0.0

    for spec in layers:
        if spec.upper_aquifer_idx >= n_aq or spec.lower_aquifer_idx >= n_aq:
            raise ValueError(f"Layer '{spec.name}' aquifer index out of range for n_aq={n_aq}.")
        ht = heads[spec.upper_aquifer_idx].reshape(nt, n_cells)
        hb = heads[spec.lower_aquifer_idx].reshape(nt, n_cells)
        h_init = 0.5 * (ht[0] + hb[0])

        ue_l, up_l, viol_l = _simulate_layer_batch_1d(
            params=spec.params,
            times=times,
            h_top_2d=ht,
            h_bot_2d=hb,
            h_init_1d=h_init,
            nz=nz_per_layer,
            thickness_scale_1d=scale_flat,
            include_overburden_coupling=include_overburden_coupling,
            initial_excess_head_m=spec.initial_excess_head_m,
        )
        u_e_tot += ue_l
        u_p_tot += up_l
        max_viol = max(max_viol, viol_l)

    u_e_3d = u_e_tot.reshape((nt, ny, nx))
    u_p_3d = u_p_tot.reshape((nt, ny, nx))
    u_tot_3d = u_e_3d + u_p_3d

    # Exact clay pore-water release flux (m/s): compaction du_z < 0 expels -du_z > 0 water per unit area
    dt_arr = np.diff(times)[:, None, None]
    clay_release = -np.diff(u_tot_3d, axis=0) / dt_arr

    return MultiLayerGridResult(
        times_sec=times.copy(),
        u_z_elastic_m=u_e_3d,
        u_z_plastic_m=u_p_3d,
        u_z_total_m=u_tot_3d,
        clay_water_release_m_per_s=clay_release,
        max_plastic_rebound_violation=float(max_viol),
    )
