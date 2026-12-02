"""Task-Targeted Bayesian Expected Information Gain (EIG) & CELF Sensor Planner.

Implements NGI Principle 5: optimal experimental design for linear-Gaussian
subsurface inverse problems, targeting a decision/prediction functional ``z = G x``
rather than full-state variance.

Core equations:
  - Posterior covariance via exact Schur complement / Joseph-stabilized Kalman update:
        S = J Sigma J^T + R
        K = Sigma J^T S^{-1}
        Sigma_post = (I - K J) Sigma (I - K J)^T + K R K^T
  - Exact target mutual information (nats):
        EIG(J; G) = 0.5 * (logdet(G Sigma G^T) - logdet(G Sigma_post G^T))
  - Dual-Pass Cost-Normalized Lazy Greedy (CELF; Leskovec et al., 2007) batch
    selection maximizing EIG(S; G) subject to sum_{i in S} cost_i <= budget by
    evaluating both cost-normalized (gain / cost) and unnormalized (gain) lazy
    greedy passes and returning the higher exact stacked-batch EIG.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.linalg import cho_factor, cho_solve

_SYMMETRY_ATOL = 1e-8
_NEG_EIG_ROUNDING_TOL = 1e-11


def _as_2d_operator(mat: np.ndarray, n_state: int, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != n_state:
            raise ValueError(f"{name} length ({arr.size}) must match state dimension ({n_state}).")
        return arr.reshape(1, n_state)
    if arr.ndim == 2:
        if arr.shape[1] != n_state:
            raise ValueError(
                f"{name} must have {n_state} columns; got shape {arr.shape}."
            )
        return arr
    raise ValueError(f"{name} must be 1D or 2D; got {arr.ndim}D.")


def _validate_cov_prior(cov_prior: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov_prior, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError("cov_prior must be a non-empty square 2D array.")
    if not np.all(np.isfinite(cov)):
        raise ValueError("cov_prior must contain only finite values.")
    if np.max(np.abs(cov - cov.T)) > _SYMMETRY_ATOL * max(1.0, float(np.max(np.abs(cov)))):
        raise ValueError("cov_prior must be symmetric.")
    cov_sym = 0.5 * (cov + cov.T)
    min_eig = float(np.linalg.eigvalsh(cov_sym)[0])
    scale = max(1.0, float(np.max(np.abs(np.diag(cov_sym)))))
    if min_eig < -1e-9 * scale:
        raise ValueError(f"cov_prior must be positive semi-definite; min eigenvalue={min_eig:.3e}.")
    return cov_sym


def _validate_r_obs(R_obs: np.ndarray, n_obs: int) -> np.ndarray:
    r = np.asarray(R_obs, dtype=np.float64)
    if r.ndim == 1:
        if r.size != n_obs:
            raise ValueError(f"1D R_obs length ({r.size}) must match J_obs rows ({n_obs}).")
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("Diagonal R_obs variances must be finite and strictly positive.")
        return np.diag(r)
    if r.ndim != 2 or r.shape != (n_obs, n_obs):
        raise ValueError(f"R_obs must have shape ({n_obs}, {n_obs}); got {r.shape}.")
    if not np.all(np.isfinite(r)):
        raise ValueError("R_obs must contain only finite values.")
    if np.max(np.abs(r - r.T)) > _SYMMETRY_ATOL * max(1.0, float(np.max(np.abs(r)))):
        raise ValueError("R_obs must be symmetric.")
    r_sym = 0.5 * (r + r.T)
    try:
        cho_factor(r_sym, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("R_obs must be strictly positive definite.") from exc
    return r_sym


def _logdet_spd(mat: np.ndarray, label: str) -> float:
    """Compute log(det(mat)) for a symmetric positive definite matrix via Cholesky/slogdet."""
    mat_sym = 0.5 * (mat + mat.T)
    try:
        chol, _ = cho_factor(mat_sym, lower=True, check_finite=False)
        diag = np.diag(chol)
        if np.any(diag <= 0.0) or not np.all(np.isfinite(diag)):
            raise ValueError(f"{label} is not strictly positive definite.")
        return float(2.0 * np.sum(np.log(diag)))
    except np.linalg.LinAlgError:
        sign, logdet = np.linalg.slogdet(mat_sym)
        if sign <= 0.0 or not np.isfinite(logdet):
            raise ValueError(f"{label} is singular or not positive definite (sign={sign}).")
        return float(logdet)


def _kalman_posterior_cov(
    cov_prior: np.ndarray,
    J_obs: np.ndarray,
    R_obs: np.ndarray,
) -> np.ndarray:
    """Compute exact Joseph-stabilized posterior covariance Sigma_post."""
    cov_jt = cov_prior @ J_obs.T
    innov_cov = J_obs @ cov_jt + R_obs
    innov_cov = 0.5 * (innov_cov + innov_cov.T)
    c_fac = cho_factor(innov_cov, lower=True, check_finite=False)
    # K = Sigma J^T S^{-1}  <=>  K^T = S^{-1} (J Sigma)
    k_t = cho_solve(c_fac, cov_jt.T, check_finite=False)
    k_gain = k_t.T

    # Joseph form preserves symmetry and positive semi-definiteness even at extreme SNR
    eye_minus_kj = np.eye(cov_prior.shape[0], dtype=np.float64) - k_gain @ J_obs
    cov_post = eye_minus_kj @ cov_prior @ eye_minus_kj.T + k_gain @ R_obs @ k_gain.T
    return 0.5 * (cov_post + cov_post.T)


def _target_eig_unchecked(
    cov_prior: np.ndarray,
    J_obs: np.ndarray,
    R_obs: np.ndarray,
    G_target: np.ndarray,
    logdet_prior_target: float | None = None,
) -> float:
    """Fast internal Schur-complement/Joseph target EIG for validated inputs."""
    if J_obs.shape[0] == 0:
        return 0.0

    if logdet_prior_target is None:
        cov_z_prior = G_target @ cov_prior @ G_target.T
        logdet_prior_target = _logdet_spd(cov_z_prior, "G Sigma G^T")

    # Compute M = G Sigma J^T S^{-1} using Cholesky of S = J Sigma J^T + R
    cov_jt = cov_prior @ J_obs.T
    innov_cov = J_obs @ cov_jt + R_obs
    innov_cov = 0.5 * (innov_cov + innov_cov.T)
    c_fac = cho_factor(innov_cov, lower=True, check_finite=False)

    # C_yz = J Sigma G^T  (m x k)
    c_yz = (G_target @ cov_jt).T
    m_gain = cho_solve(c_fac, c_yz, check_finite=False).T  # (k x m)

    # Joseph-stabilized Schur complement:
    # G Sigma_post G^T = (G - M J) Sigma (G - M J)^T + M R M^T
    h_eff = G_target - m_gain @ J_obs
    cov_z_post = h_eff @ cov_prior @ h_eff.T + m_gain @ R_obs @ m_gain.T
    logdet_post_target = _logdet_spd(cov_z_post, "G Sigma_post G^T")

    eig = 0.5 * (logdet_prior_target - logdet_post_target)
    if eig < 0.0:
        if eig > -_NEG_EIG_ROUNDING_TOL:
            return 0.0
        raise ValueError(f"Numerical instability produced negative EIG: {eig:.3e}.")
    return float(eig)


def compute_target_eig(
    cov_prior: np.ndarray,
    J_obs: np.ndarray,
    R_obs: np.ndarray,
    G_target: np.ndarray,
) -> float:
    """Compute exact Task-Targeted Expected Information Gain (mutual information in nats).

    Evaluates the Schur-complement mutual information between target ``z = G_target x``
    and linear-Gaussian observations ``y = J_obs x + eps``, ``eps ~ N(0, R_obs)``:

        EIG = 0.5 * (logdet(G Sigma G^T) - logdet(G Sigma_post G^T))

    Uses Cholesky factorization of the innovation covariance and Joseph-form
    target posterior covariance for numerical stability across wide SNR regimes.
    """
    cov = _validate_cov_prior(cov_prior)
    n_state = cov.shape[0]
    g = _as_2d_operator(G_target, n_state, "G_target")
    if g.shape[0] == 0 or not np.all(np.isfinite(g)):
        raise ValueError("G_target must be non-empty and finite.")

    j_arr = np.asarray(J_obs, dtype=np.float64)
    if j_arr.ndim == 2 and j_arr.shape[0] == 0:
        if j_arr.shape[1] != n_state:
            raise ValueError(f"J_obs must have {n_state} columns; got shape {j_arr.shape}.")
        # Still validate that prior target covariance is well-defined SPD
        _logdet_spd(g @ cov @ g.T, "G Sigma G^T")
        return 0.0

    j = _as_2d_operator(j_arr, n_state, "J_obs")
    if not np.all(np.isfinite(j)):
        raise ValueError("J_obs must contain only finite values.")
    r = _validate_r_obs(R_obs, j.shape[0])

    return _target_eig_unchecked(cov, j, r, g)


def _run_celf_pass(
    cov0: np.ndarray,
    j_list: list[np.ndarray],
    r_list: list[np.ndarray],
    sigmas: np.ndarray,
    costs: np.ndarray,
    g: np.ndarray,
    budget_val: float,
    logdet_prior_target: float,
    initial_gains: list[tuple[int, float]],
    cost_normalized: bool,
) -> dict:
    """Execute a single CELF lazy-greedy pass (cost-normalized or unnormalized)."""
    # Heap entries: (-priority, candidate_idx, marginal_gain, last_eval_step)
    heap: list[tuple[float, int, float, int]] = []
    for idx, gain in initial_gains:
        priority = (gain / costs[idx]) if cost_normalized else gain
        heapq.heappush(heap, (-priority, idx, gain, 0))

    cov_curr = cov0.copy()
    logdet_curr_target = logdet_prior_target
    selected_indices: list[int] = []
    eig_trace: list[float] = []
    marginal_gains: list[float] = []
    total_cost = 0.0
    cum_eig = 0.0
    step = 0

    while heap:
        _neg_priority, idx, cached_gain, last_step = heapq.heappop(heap)
        if total_cost + costs[idx] > budget_val + 1e-12:
            continue

        if last_step == step:
            if cached_gain <= 0.0:
                break
            # Commit candidate idx and update posterior covariance sequentially
            selected_indices.append(int(idx))
            total_cost += float(costs[idx])
            marginal_gains.append(float(cached_gain))
            cum_eig += float(cached_gain)
            eig_trace.append(float(cum_eig))

            cov_curr = _kalman_posterior_cov(cov_curr, j_list[idx], r_list[idx])
            logdet_curr_target = _logdet_spd(g @ cov_curr @ g.T, "G Sigma_curr G^T")
            step += 1
        else:
            # Lazily re-evaluate candidate against the current posterior covariance
            new_gain = _target_eig_unchecked(
                cov_curr, j_list[idx], r_list[idx], g, logdet_curr_target
            )
            if new_gain > 0.0:
                new_priority = (new_gain / costs[idx]) if cost_normalized else new_gain
                heapq.heappush(heap, (-new_priority, idx, new_gain, step))

    # Recompute exact batch total_eig from stacked selected operators to prevent drift
    if selected_indices:
        j_batch = np.vstack([j_list[i] for i in selected_indices])
        r_blocks = [
            np.full(j_list[i].shape[0], sigmas[i] ** 2, dtype=np.float64)
            for i in selected_indices
        ]
        r_batch = np.diag(np.concatenate(r_blocks))
        total_eig = _target_eig_unchecked(cov0, j_batch, r_batch, g, logdet_prior_target)
    else:
        total_eig = 0.0

    return {
        "selected_indices": selected_indices,
        "total_cost": float(total_cost),
        "total_eig": float(total_eig),
        "eig_trace": eig_trace,
        "marginal_gains": marginal_gains,
    }


def select_sensors_celf(
    cov_prior: np.ndarray,
    candidate_J: list[np.ndarray],
    candidate_sigma: np.ndarray,
    candidate_costs: np.ndarray,
    G_target: np.ndarray,
    budget: float,
) -> dict:
    """Select a batch of sensors via classic Dual-Pass CELF (Leskovec et al., 2007).

    Maximizes task-targeted ``EIG(S; G_target)`` subject to ``sum(cost_i) <= budget``
    by running BOTH:
      1. The cost-normalized (``gain / cost``) lazy-greedy pass under ``budget``; and
      2. The unnormalized (``gain``) lazy-greedy pass under ``budget`` (whose first
         selection is always the exact best feasible single sensor).

    Both candidate batches are evaluated with exact stacked-batch ``EIG(S; G_target)``
    and whichever achieves the higher exact ``total_eig`` is returned (breaking exact
    ties by lower ``total_cost``), satisfying the classic ``(1 - 1/e) / 2``
    approximation guarantee for monotone submodular objectives with heterogeneous costs.

    Notes
    -----
    For full-rank ``G_target``, target mutual information is monotone and submodular,
    so lazy heap upper bounds are mathematically exact. For rank-deficient ``G_target``
    (linear projections onto a strict subspace), target mutual information remains
    strictly monotone in ``S`` but is not guaranteed submodular in all configurations;
    in that regime, CELF lazy upper bounds act as an empirical heuristic, and every
    returned solution is verified via final exact stacked-batch EIG evaluation.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``selected_indices``: list[int] of chosen candidate sensor indices in selection order
        - ``total_cost``: float sum of selected sensor costs (<= budget)
        - ``total_eig``: float exact batch EIG(S; G_target) in nats
        - ``eig_trace``: list[float] cumulative EIG after each selected sensor
        - ``marginal_gains``: list[float] marginal EIG added by each selected sensor
    """
    cov0 = _validate_cov_prior(cov_prior)
    n_state = cov0.shape[0]
    g = _as_2d_operator(G_target, n_state, "G_target")
    if g.shape[0] == 0 or not np.all(np.isfinite(g)):
        raise ValueError("G_target must be non-empty and finite.")

    budget_val = float(budget)
    if not np.isfinite(budget_val) or budget_val < 0.0:
        raise ValueError("budget must be finite and non-negative.")

    n_cand = len(candidate_J)
    sigmas = np.asarray(candidate_sigma, dtype=np.float64)
    costs = np.asarray(candidate_costs, dtype=np.float64)
    if sigmas.ndim != 1 or sigmas.size != n_cand:
        raise ValueError("candidate_sigma must be a 1D array matching len(candidate_J).")
    if costs.ndim != 1 or costs.size != n_cand:
        raise ValueError("candidate_costs must be a 1D array matching len(candidate_J).")
    if n_cand > 0:
        if not np.all(np.isfinite(sigmas)) or np.any(sigmas <= 0.0):
            raise ValueError("All candidate_sigma values must be finite and strictly positive.")
        if not np.all(np.isfinite(costs)) or np.any(costs <= 0.0):
            raise ValueError("All candidate_costs values must be finite and strictly positive.")

    # Validate prior target covariance up front
    logdet_prior_target = _logdet_spd(g @ cov0 @ g.T, "G Sigma G^T")

    j_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    for idx, j_raw in enumerate(candidate_J):
        j_i = _as_2d_operator(j_raw, n_state, f"candidate_J[{idx}]")
        if j_i.shape[0] == 0 or not np.all(np.isfinite(j_i)):
            raise ValueError(f"candidate_J[{idx}] must be non-empty and finite.")
        r_i = (sigmas[idx] ** 2) * np.eye(j_i.shape[0], dtype=np.float64)
        j_list.append(j_i)
        r_list.append(r_i)

    if n_cand == 0 or budget_val == 0.0:
        return {
            "selected_indices": [],
            "total_cost": 0.0,
            "total_eig": 0.0,
            "eig_trace": [],
            "marginal_gains": [],
        }

    # Evaluate initial single-sensor marginal gains once and share across both CELF passes
    initial_gains: list[tuple[int, float]] = []
    for idx in range(n_cand):
        if costs[idx] <= budget_val + 1e-12:
            gain = _target_eig_unchecked(cov0, j_list[idx], r_list[idx], g, logdet_prior_target)
            if gain > 0.0:
                initial_gains.append((idx, gain))

    if not initial_gains:
        return {
            "selected_indices": [],
            "total_cost": 0.0,
            "total_eig": 0.0,
            "eig_trace": [],
            "marginal_gains": [],
        }

    # Pass 1: cost-normalized lazy greedy (gain / cost)
    ratio_res = _run_celf_pass(
        cov0=cov0,
        j_list=j_list,
        r_list=r_list,
        sigmas=sigmas,
        costs=costs,
        g=g,
        budget_val=budget_val,
        logdet_prior_target=logdet_prior_target,
        initial_gains=initial_gains,
        cost_normalized=True,
    )

    # Pass 2: unnormalized lazy greedy (gain; starts from exact best feasible single sensor)
    unit_res = _run_celf_pass(
        cov0=cov0,
        j_list=j_list,
        r_list=r_list,
        sigmas=sigmas,
        costs=costs,
        g=g,
        budget_val=budget_val,
        logdet_prior_target=logdet_prior_target,
        initial_gains=initial_gains,
        cost_normalized=False,
    )

    # Return whichever pass achieves higher exact stacked-batch total_eig
    if unit_res["total_eig"] > ratio_res["total_eig"] + 1e-12:
        return unit_res
    if ratio_res["total_eig"] > unit_res["total_eig"] + 1e-12:
        return ratio_res
    if unit_res["total_cost"] < ratio_res["total_cost"] - 1e-12:
        return unit_res
    return ratio_res
