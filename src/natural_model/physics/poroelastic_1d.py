"""1D Terzaghi Delayed-Drainage & Hysteretic Elastoplastic Aquitard Consolidation Solver.

Pure NumPy/implicit-tridiagonal formulation (Stage 0-1 Mac CPU core; drop-in compatible
with JAX/Lineax implicit-adjoint migration). Enforces:
  1. Biot-Terzaghi effective stress with unconfined overburden coupling:
       d(sigma'_v) = rho_w * g * (S_y * dh_u - alpha_B * dh_a)
  2. Hysteretic elastoplastic constitutive law around preconsolidation stress sigma'_v,max:
       S_sk = S_ske (elastic rebound/reload) vs S_skv >> S_ske (virgin compaction)
  3. Strict thermodynamic irreversibility: d(eps_v^p) >= 0 everywhere.
  4. 1D vertical pore-head diffusion inside doubly-drained clay confining units,
     capturing hydrodynamic lag ("zombie subsidence").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


@dataclass(frozen=True)
class AquitardParams:
    thickness_m: float
    Kv_m_per_s: float
    S_ske_m_inv: float
    S_skv_m_inv: float
    S_sw_m_inv: float = 1.5e-6
    S_y: float = 0.12
    biot_alpha: float = 1.0
    rho_w: float = 1000.0
    g: float = 9.81

    def __post_init__(self) -> None:
        if self.thickness_m <= 0.0:
            raise ValueError("thickness_m must be > 0")
        if self.Kv_m_per_s <= 0.0:
            raise ValueError("Kv_m_per_s must be > 0")
        if not (0.0 < self.S_ske_m_inv < self.S_skv_m_inv):
            raise ValueError("Must satisfy 0 < S_ske_m_inv < S_skv_m_inv")

    @property
    def tau_c_elastic_sec(self) -> float:
        hd = 0.5 * self.thickness_m
        return (hd * hd * (self.S_ske_m_inv + self.S_sw_m_inv)) / self.Kv_m_per_s

    @property
    def tau_c_inelastic_sec(self) -> float:
        hd = 0.5 * self.thickness_m
        return (hd * hd * (self.S_skv_m_inv + self.S_sw_m_inv)) / self.Kv_m_per_s


@dataclass(frozen=True)
class ConsolidationResult:
    times_sec: np.ndarray
    z_nodes_m: np.ndarray
    h_profile_m: np.ndarray            # shape (nt, nz)
    sigma_eff_pa: np.ndarray           # shape (nt, nz)
    sigma_pre_pa: np.ndarray           # shape (nt, nz)
    u_z_elastic_m: np.ndarray          # shape (nt,) upward positive, subsidence negative
    u_z_plastic_m: np.ndarray          # shape (nt,) monotonically non-increasing <= 0
    u_z_total_m: np.ndarray            # shape (nt,) == u_z_elastic_m + u_z_plastic_m
    max_plastic_rebound_violation: float


def terzaghi_analytical_degree(time_factor_tv: float, n_terms: int = 200) -> float:
    """Exact 1D doubly-drained Terzaghi consolidation degree U(T_v) in [0, 1]."""
    if time_factor_tv <= 0.0:
        return 0.0
    acc = 0.0
    for m in range(n_terms):
        mm = (2 * m + 1) * math.pi / 2.0
        term = (2.0 / (mm * mm)) * math.exp(-(mm * mm) * time_factor_tv)
        acc += term
        if term < 1e-15:
            break
    return float(max(0.0, min(1.0, 1.0 - acc)))


def _solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Thomas algorithm for strictly diagonally dominant tridiagonal systems."""
    al = a.tolist()
    bl = b.tolist()
    cl = c.tolist()
    dl = d.tolist()
    n = len(bl)
    cp = [0.0] * (n - 1)
    dp = [0.0] * n
    inv0 = 1.0 / bl[0]
    cp[0] = cl[0] * inv0
    dp[0] = dl[0] * inv0
    for i in range(1, n - 1):
        ai = al[i - 1]
        inv = 1.0 / (bl[i] - ai * cp[i - 1])
        cp[i] = cl[i] * inv
        dp[i] = (dl[i] - ai * dp[i - 1]) * inv
    ai = al[n - 2]
    dp[n - 1] = (dl[n - 1] - ai * dp[n - 2]) / (bl[n - 1] - ai * cp[n - 2])
    x = dp
    for i in range(n - 2, -1, -1):
        x[i] -= cp[i] * x[i + 1]
    return np.array(x, dtype=np.float64)


def simulate_aquitard_1d(
    params: AquitardParams,
    times_sec: np.ndarray,
    h_top_m: np.ndarray,
    h_bot_m: np.ndarray,
    h_init_m: float,
    h_pre_init_m: float | None = None,
    nz: int = 41,
    include_overburden_coupling: bool = True,
    initial_excess_head_m: float = 0.0,
) -> ConsolidationResult:
    """Simulate 1D vertical aquitard diffusion + elastoplastic compaction.

    Boundary conditions:
      h_a(z=0, t) = h_bot_m(t)  (confined aquifer base)
      h_a(z=b, t) = h_top_m(t)  (unconfined aquifer top)

    Initial interior disequilibrium:
      When ``initial_excess_head_m > 0``, the interior aquitard pore head is
      initialized with the fundamental half-sine mode
      ``h_init_m + initial_excess_head_m * sin(pi * z / b)`` representing
      residual historical drawdown whose interior pore pressure has not yet
      equilibrated with current boundary heads.
    """
    times = np.asarray(times_sec, dtype=np.float64)
    ht = np.asarray(h_top_m, dtype=np.float64)
    hb = np.asarray(h_bot_m, dtype=np.float64)
    nt = len(times)
    if not (nt == len(ht) == len(hb) and nt >= 2):
        raise ValueError("times_sec, h_top_m, h_bot_m must share length >= 2")
    if nz < 5:
        raise ValueError("nz must be >= 5")
    excess_h = float(initial_excess_head_m)
    if not math.isfinite(excess_h) or excess_h < 0.0:
        raise ValueError("initial_excess_head_m must be finite and >= 0.0")

    z = np.linspace(0.0, params.thickness_m, nz, dtype=np.float64)
    dz = z[1] - z[0]
    inv_dz2 = 1.0 / (dz * dz)
    gamma_w = params.rho_w * params.g

    h_hist = np.zeros((nt, nz), dtype=np.float64)
    sig_hist = np.zeros((nt, nz), dtype=np.float64)
    sig_pre_hist = np.zeros((nt, nz), dtype=np.float64)
    uz_e = np.zeros(nt, dtype=np.float64)
    uz_p = np.zeros(nt, dtype=np.float64)

    # Reference initial aquitard pore-head profile BEFORE any t >= 0 boundary step
    if excess_h == 0.0:
        h_ref = np.full(nz, float(h_init_m), dtype=np.float64)
    else:
        h_ref = float(h_init_m) + excess_h * np.sin(np.pi * z / params.thickness_m)
        h_ref[0] = float(h_init_m)
        h_ref[-1] = float(h_init_m)
    h_curr = h_ref.copy()
    h_curr[0] = hb[0]
    h_curr[-1] = ht[0]
    ht_ref = float(h_init_m)

    # Baseline effective stress increment relative to reference state h_ref
    overburden0 = (gamma_w * params.S_y * (ht[0] - ht_ref)) if include_overburden_coupling else 0.0
    sig_curr = overburden0 - gamma_w * params.biot_alpha * (h_curr - h_ref)
    if h_pre_init_m is None:
        sig_pre_curr = np.maximum(0.0, sig_curr.copy())
    else:
        # Preconsolidation head lower than h_init means clay already experienced higher stress
        pre_margin_pa = max(0.0, gamma_w * params.biot_alpha * (float(h_init_m) - float(h_pre_init_m)))
        sig_pre_curr = np.full(nz, pre_margin_pa, dtype=np.float64)

    dsig_pre0 = np.maximum(0.0, sig_curr - sig_pre_curr)
    sig_pre_curr = sig_pre_curr + dsig_pre0
    eps_p_curr = ((params.S_skv_m_inv - params.S_ske_m_inv) / gamma_w) * dsig_pre0
    eps_e_curr = (params.S_ske_m_inv / gamma_w) * sig_curr
    uz_e[0] = -float(_TRAPZ(eps_e_curr, z))
    uz_p[0] = -float(_TRAPZ(eps_p_curr, z))

    h_hist[0] = h_curr
    sig_hist[0] = sig_curr
    sig_pre_hist[0] = sig_pre_curr

    max_plastic_violation = 0.0
    n_int = nz - 2
    zero_src = np.zeros(n_int, dtype=np.float64)

    for k in range(1, nt):
        dt = float(times[k] - times[k - 1])
        if dt <= 0.0:
            raise ValueError("times_sec must be strictly increasing")
        dh_u = float(ht[k] - ht[k - 1])

        # Predictor-corrector (3 fixed-point iterations) to handle elastoplastic S_sk switch
        h_trial = h_curr.copy()
        h_trial[0] = hb[k]
        h_trial[-1] = ht[k]
        overburden_pa = (gamma_w * params.S_y * (ht[k] - ht_ref)) if include_overburden_coupling else 0.0

        for _ in range(3):
            sig_trial = overburden_pa - gamma_w * params.biot_alpha * (h_trial - h_ref)
            inelastic_mask = (sig_trial > sig_pre_curr) & (sig_trial > sig_curr)
            s_sk = np.where(inelastic_mask, params.S_skv_m_inv, params.S_ske_m_inv)
            s_tot = s_sk + params.S_sw_m_inv
            cv = params.Kv_m_per_s / s_tot
            # Crank-Nicolson (theta=0.5) for interior nodes 1..nz-2
            r = 0.5 * cv[1:-1] * dt * inv_dz2

            # Undrained Skempton overburden source term on interior nodes
            src = (
                (s_sk[1:-1] / s_tot[1:-1]) * params.S_y * dh_u
                if include_overburden_coupling
                else zero_src
            )

            lower = -r[1:]
            diag = 1.0 + 2.0 * r
            upper = -r[:-1]
            rhs = (
                r * h_curr[:-2]
                + (1.0 - 2.0 * r) * h_curr[1:-1]
                + r * h_curr[2:]
                + src
            )
            rhs[0] += r[0] * hb[k]
            rhs[-1] += r[-1] * ht[k]

            h_next_int = _solve_tridiagonal(lower, diag, upper, rhs)
            h_next = np.empty(nz, dtype=np.float64)
            h_next[0] = hb[k]
            h_next[1:-1] = h_next_int
            h_next[-1] = ht[k]
            if np.max(np.abs(h_next - h_trial)) < 1e-9:
                h_trial = h_next
                break
            h_trial = h_next

        h_curr = h_trial
        sig_curr = overburden_pa - gamma_w * params.biot_alpha * (h_curr - h_ref)

        # Update hardening internal variable and strict non-negative plastic strain
        dsig_pre = np.maximum(0.0, sig_curr - sig_pre_curr)
        sig_pre_curr = sig_pre_curr + dsig_pre
        deps_p = ((params.S_skv_m_inv - params.S_ske_m_inv) / gamma_w) * dsig_pre
        min_deps_p = float(np.min(deps_p))
        if min_deps_p < 0.0:
            max_plastic_violation = max(max_plastic_violation, -min_deps_p)
        eps_p_curr = eps_p_curr + deps_p
        eps_e_curr = (params.S_ske_m_inv / gamma_w) * sig_curr

        # Integrate strain vertically (compression > 0 => surface displacement u_z < 0)
        uz_e[k] = -float(_TRAPZ(eps_e_curr, z))
        uz_p[k] = -float(_TRAPZ(eps_p_curr, z))

        h_hist[k] = h_curr
        sig_hist[k] = sig_curr
        sig_pre_hist[k] = sig_pre_curr

    return ConsolidationResult(
        times_sec=times,
        z_nodes_m=z,
        h_profile_m=h_hist,
        sigma_eff_pa=sig_hist,
        sigma_pre_pa=sig_pre_hist,
        u_z_elastic_m=uz_e,
        u_z_plastic_m=uz_p,
        u_z_total_m=uz_e + uz_p,
        max_plastic_rebound_violation=max_plastic_violation,
    )
