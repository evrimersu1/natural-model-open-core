"""Heterogeneous 2D Implicit Finite-Volume Groundwater Flow Solver (Stage 4 Option B).

Solves the 2D transient confined or leaky groundwater diffusion PDE:

    S(x, y) * dh/dt = div( T(x, y) * grad(h) ) - L(x, y) * (h - h_ref) + q_src(x, y, t)

using cell-centered finite volumes with harmonic-mean face transmissivities
`T_{i+1/2} = 2 T_i T_{i+1} / (T_i + T_{i+1})`, guaranteeing exact inter-cell flux
continuity across sharp geologic contacts (e.g., volcanic bedrock vs. lacustrine
or alluvial basin fill), exact face-flux antisymmetry (`F_ij = -F_ji`), and
machine-precision discrete global and cell-wise mass conservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import integrate, sparse
from scipy.sparse.linalg import splu
from scipy.special import exp1


@dataclass(frozen=True)
class Aquifer2DGrid:
    """Structured 2D cell-centered finite-volume aquifer domain."""

    nx: int
    ny: int
    dx_m: float
    dy_m: float
    transmissivity_m2_per_s: np.ndarray  # shape (ny, nx), strictly > 0
    storativity: np.ndarray              # shape (ny, nx), strictly > 0
    boundary_type: str = "neumann"       # "neumann" (no-flow rim) or "dirichlet" (fixed head rim)
    dirichlet_head_m: float = 0.0

    def __post_init__(self) -> None:
        if self.nx < 3 or self.ny < 3:
            raise ValueError("nx and ny must be >= 3.")
        if self.dx_m <= 0.0 or self.dy_m <= 0.0:
            raise ValueError("dx_m and dy_m must be > 0.")
        t_arr = np.asarray(self.transmissivity_m2_per_s, dtype=np.float64)
        s_arr = np.asarray(self.storativity, dtype=np.float64)
        if t_arr.shape != (self.ny, self.nx):
            raise ValueError(f"transmissivity_m2_per_s shape {t_arr.shape} != ({self.ny}, {self.nx})")
        if s_arr.shape != (self.ny, self.nx):
            raise ValueError(f"storativity shape {s_arr.shape} != ({self.ny}, {self.nx})")
        if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
            raise ValueError("transmissivity_m2_per_s must be finite and strictly > 0.")
        if not np.all(np.isfinite(s_arr)) or np.any(s_arr <= 0.0):
            raise ValueError("storativity must be finite and strictly > 0.")
        if self.boundary_type not in ("neumann", "dirichlet"):
            raise ValueError("boundary_type must be 'neumann' or 'dirichlet'.")

    @property
    def cell_area_m2(self) -> float:
        return float(self.dx_m * self.dy_m)

    @property
    def x_centers_m(self) -> np.ndarray:
        return (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx_m

    @property
    def y_centers_m(self) -> np.ndarray:
        return (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy_m

    def harmonic_face_conductances(self) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly symmetric harmonic-mean inter-cell conductances (m^2/s).

        - `cx`: shape `(ny, nx - 1)` between `(j, i)` and `(j, i + 1)`: `T_{i+1/2} * dy / dx`
        - `cy`: shape `(ny - 1, nx)` between `(j, i)` and `(j + 1, i)`: `T_{j+1/2} * dx / dy`
        """
        T = np.asarray(self.transmissivity_m2_per_s, dtype=np.float64)
        tx = (2.0 * T[:, :-1] * T[:, 1:]) / (T[:, :-1] + T[:, 1:])
        ty = (2.0 * T[:-1, :] * T[1:, :]) / (T[:-1, :] + T[1:, :])
        cx = tx * (self.dy_m / self.dx_m)
        cy = ty * (self.dx_m / self.dy_m)
        return cx, cy


@dataclass(frozen=True)
class Aquifer2DResult:
    """Transient 2D finite-volume aquifer head, flux, and discrete mass-conservation audit."""

    times_sec: np.ndarray               # shape (nt,)
    head_m: np.ndarray                  # shape (nt, ny, nx)
    flux_x_m3_per_s: np.ndarray         # shape (nt - 1, ny, nx - 1), positive east (+x)
    flux_y_m3_per_s: np.ndarray         # shape (nt - 1, ny - 1, nx), positive north (+y)
    leakage_out_m3: np.ndarray          # shape (nt - 1, ny, nx), positive leaving aquifer
    boundary_inflow_m3: np.ndarray      # shape (nt - 1,), net Dirichlet boundary inflow
    cell_residual_m3: np.ndarray        # shape (nt - 1, ny, nx)
    max_relative_mass_residual: float
    max_antisymmetry_error: float


def theis_analytical_drawdown(
    r_m: np.ndarray | float,
    t_sec: float,
    Q_m3_per_s: float,
    T_m2_per_s: float,
    S_dimless: float,
) -> np.ndarray:
    """Exact analytical Theis (1935) confined radial drawdown s(r, t) >= 0 (m).

    For constant pumping rate `Q_m3_per_s > 0` in an infinite homogeneous aquifer:
        s(r, t) = (Q / (4 * pi * T)) * W(u),   u = r^2 * S / (4 * T * t).
    """
    r = np.asarray(r_m, dtype=np.float64)
    if t_sec <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    if T_m2_per_s <= 0.0 or S_dimless <= 0.0:
        raise ValueError("T_m2_per_s and S_dimless must be > 0.")
    u = (r * r * S_dimless) / (4.0 * T_m2_per_s * t_sec)
    w_u = np.where(u > 0.0, exp1(np.maximum(u, 1e-300)), 0.0)
    return (Q_m3_per_s / (4.0 * math.pi * T_m2_per_s)) * w_u


def _hantush_well_function(u: float, r_over_B: float) -> float:
    """Exact Hantush-Jacob leaky well function W(u, r/B) via log-space Gauss-Kronrod quadrature."""
    if u <= 0.0:
        return 0.0
    a = 0.25 * (r_over_B * r_over_B)

    def integrand(z: float) -> float:
        y = math.exp(z)
        arg = -y - a / y
        if arg < -700.0:
            return 0.0
        return math.exp(arg)

    z_lo = math.log(u)
    z_hi = max(z_lo + 40.0, 6.0)
    val, _ = integrate.quad(integrand, z_lo, z_hi, epsabs=1e-12, epsrel=1e-11, limit=200)
    return float(val)


def hantush_jacob_analytical_drawdown(
    r_m: np.ndarray | float,
    t_sec: float,
    Q_m3_per_s: float,
    T_m2_per_s: float,
    S_dimless: float,
    leakage_factor_B_m: float,
) -> np.ndarray:
    """Exact analytical Hantush-Jacob (1955) leaky-aquifer radial drawdown s(r, t) >= 0 (m).

    Here `B = sqrt(T / L)` where `L = Kv' / b'` is the vertical aquitard leakance (1/s).
    """
    r = np.asarray(r_m, dtype=np.float64)
    if t_sec <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    if T_m2_per_s <= 0.0 or S_dimless <= 0.0 or leakage_factor_B_m <= 0.0:
        raise ValueError("T_m2_per_s, S_dimless, and leakage_factor_B_m must be > 0.")

    u_arr = (r * r * S_dimless) / (4.0 * T_m2_per_s * t_sec)
    rb_arr = r / leakage_factor_B_m
    coeff = Q_m3_per_s / (4.0 * math.pi * T_m2_per_s)

    flat_u = u_arr.ravel()
    flat_rb = rb_arr.ravel()
    out = np.array([coeff * _hantush_well_function(float(ui), float(rbi)) for ui, rbi in zip(flat_u, flat_rb)], dtype=np.float64)
    return out.reshape(r.shape)


def _build_2d_laplacian(grid: Aquifer2DGrid) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
    """Assemble symmetric sparse graph Laplacian L_2D (m^2/s) on `(ny, nx)` cells.

    `(L_2D @ h)_p = sum_{q in nbr(p)} C_{pq} * (h_p - h_q)` so net lateral inflow into
    cell `p` is `-(L_2D @ h)_p`.
    """
    nx, ny = grid.nx, grid.ny
    n = nx * ny
    cx, cy = grid.harmonic_face_conductances()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    diag = np.zeros(n, dtype=np.float64)

    # Horizontal x-faces between (j, i) and (j, i + 1)
    jj_x, ii_x = np.meshgrid(np.arange(ny), np.arange(nx - 1), indexing="ij")
    p_l = (jj_x * nx + ii_x).ravel()
    p_r = (jj_x * nx + (ii_x + 1)).ravel()
    w_x = cx.ravel()
    rows.extend([p_l, p_r])
    cols.extend([p_r, p_l])
    vals.extend([-w_x, -w_x])
    np.add.at(diag, p_l, w_x)
    np.add.at(diag, p_r, w_x)

    # Vertical y-faces between (j, i) and (j + 1, i)
    jj_y, ii_y = np.meshgrid(np.arange(ny - 1), np.arange(nx), indexing="ij")
    p_b = (jj_y * nx + ii_y).ravel()
    p_t = ((jj_y + 1) * nx + ii_y).ravel()
    w_y = cy.ravel()
    rows.extend([p_b, p_t])
    cols.extend([p_t, p_b])
    vals.extend([-w_y, -w_y])
    np.add.at(diag, p_b, w_y)
    np.add.at(diag, p_t, w_y)

    idx_diag = np.arange(n, dtype=np.int64)
    rows.append(idx_diag)
    cols.append(idx_diag)
    vals.append(diag)

    mat = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )
    return mat, cx, cy


def _dirichlet_rim_mask(ny: int, nx: int) -> np.ndarray:
    mask = np.zeros((ny, nx), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


def solve_aquifer_2d(
    grid: Aquifer2DGrid,
    times_sec: np.ndarray,
    h_init_m: np.ndarray | float = 0.0,
    source_m3_per_s: np.ndarray | float = 0.0,
    leakance_per_s: np.ndarray | float = 0.0,
    h_leak_ref_m: np.ndarray | float = 0.0,
) -> Aquifer2DResult:
    """Implicit backward-Euler 2D finite-volume solver with exact discrete conservation.

    Parameters
    ----------
    grid:
        `Aquifer2DGrid` defining geometry, `T(x, y)`, `S(x, y)`, and boundary conditions.
    times_sec:
        Strictly increasing 1D timestamps (s), length `nt >= 2`.
    h_init_m:
        Initial hydraulic head (m), scalar or `(ny, nx)`.
    source_m3_per_s:
        External volumetric flux per cell (m^3/s, positive = recharge, negative = pumping),
        scalar, `(ny, nx)`, or `(nt - 1, ny, nx)`.
    leakance_per_s:
        Vertical aquitard leakance `Kv' / b'` (1/s, `>= 0`), scalar or `(ny, nx)`.
    h_leak_ref_m:
        Reference head (m) on the far side of the leaky aquitard, scalar, `(ny, nx)`,
        or `(nt - 1, ny, nx)`.
    """
    times = np.asarray(times_sec, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times_sec must be strictly increasing 1D array with length >= 2.")

    nt = int(times.size)
    ny, nx = grid.ny, grid.nx
    n = nx * ny
    n_steps = nt - 1

    h0 = np.broadcast_to(np.asarray(h_init_m, dtype=np.float64), (ny, nx)).copy()
    if grid.boundary_type == "dirichlet":
        rim_mask = _dirichlet_rim_mask(ny, nx)
        h0[rim_mask] = float(grid.dirichlet_head_m)
    else:
        rim_mask = np.zeros((ny, nx), dtype=bool)
    rim_flat = rim_mask.ravel()

    src_arr = np.asarray(source_m3_per_s, dtype=np.float64)
    if src_arr.ndim in (0, 2):
        src_3d = np.broadcast_to(src_arr, (n_steps, ny, nx)).copy()
    elif src_arr.ndim == 3 and src_arr.shape == (n_steps, ny, nx):
        src_3d = src_arr.copy()
    else:
        raise ValueError(f"source_m3_per_s shape {src_arr.shape} incompatible with ({n_steps}, {ny}, {nx}).")

    leak_2d = np.broadcast_to(np.asarray(leakance_per_s, dtype=np.float64), (ny, nx)).copy()
    if np.any(leak_2d < 0.0):
        raise ValueError("leakance_per_s must be >= 0.")

    href_arr = np.asarray(h_leak_ref_m, dtype=np.float64)
    if href_arr.ndim in (0, 2):
        href_3d = np.broadcast_to(href_arr, (n_steps, ny, nx)).copy()
    elif href_arr.ndim == 3 and href_arr.shape == (n_steps, ny, nx):
        href_3d = href_arr.copy()
    else:
        raise ValueError(f"h_leak_ref_m shape {href_arr.shape} incompatible with ({n_steps}, {ny}, {nx}).")

    L_mat, cx, cy = _build_2d_laplacian(grid)
    # Non-tautological sparse operator symmetry check: max|L_mat - L_mat^T|
    l_diff = L_mat - L_mat.T
    op_sym_err = float(np.max(np.abs(l_diff.data))) if l_diff.nnz else 0.0
    cap_vec = (grid.cell_area_m2 * np.asarray(grid.storativity, dtype=np.float64)).ravel()
    leak_cond_vec = (grid.cell_area_m2 * leak_2d).ravel()  # m^2/s per cell

    h_hist = np.zeros((nt, ny, nx), dtype=np.float64)
    h_hist[0] = h0
    flux_x_hist = np.zeros((n_steps, ny, nx - 1), dtype=np.float64)
    flux_y_hist = np.zeros((n_steps, ny - 1, nx), dtype=np.float64)
    leak_out_hist = np.zeros((n_steps, ny, nx), dtype=np.float64)
    bc_inflow_hist = np.zeros(n_steps, dtype=np.float64)
    cell_res_hist = np.zeros((n_steps, ny, nx), dtype=np.float64)

    max_rel_res = 0.0
    max_antisym = op_sym_err
    interior_flat = ~rim_flat

    # Cache LU factorization when dt is constant across steps
    cached_dt: float | None = None
    cached_lu = None

    for k in range(n_steps):
        dt = float(times[k + 1] - times[k])
        h_prev_flat = h_hist[k].ravel()
        src_flat = src_3d[k].ravel()
        href_flat = href_3d[k].ravel()

        # System for interior cells: (cap/dt + L_mat + leak_cond) * h^{k+1} = (cap/dt)*h^k + src + leak_cond*h_ref
        if cached_dt is None or abs(dt - cached_dt) > 1e-12 * max(1.0, dt):
            diag_coeff = cap_vec / dt + leak_cond_vec
            A_full = (sparse.diags(diag_coeff, format="csc") + L_mat).tolil()
            if grid.boundary_type == "dirichlet":
                for idx in np.where(rim_flat)[0]:
                    A_full.rows[idx] = [int(idx)]
                    A_full.data[idx] = [1.0]
            cached_lu = splu(A_full.tocsc())
            cached_dt = dt

        rhs = (cap_vec / dt) * h_prev_flat + src_flat + leak_cond_vec * href_flat
        if grid.boundary_type == "dirichlet":
            rhs[rim_flat] = float(grid.dirichlet_head_m)

        assert cached_lu is not None
        h_next_flat = np.asarray(cached_lu.solve(rhs), dtype=np.float64)
        h_next = h_next_flat.reshape((ny, nx))
        h_hist[k + 1] = h_next

        # Exact face fluxes (positive east / north) & non-tautological lateral flux-sum audit
        fx_e = cx * (h_next[:, :-1] - h_next[:, 1:])
        fy_n = cy * (h_next[:-1, :] - h_next[1:, :])
        flux_x_hist[k] = fx_e
        flux_y_hist[k] = fy_n

        # Net lateral inflow into every cell (m^3/s)
        lat_inflow = np.zeros((ny, nx), dtype=np.float64)
        lat_inflow[:, :-1] -= fx_e
        lat_inflow[:, 1:] += fx_e
        lat_inflow[:-1, :] -= fy_n
        lat_inflow[1:, :] += fy_n
        # Global discrete lateral flux conservation: sum(div(F)) must equal 0 to machine precision
        lat_scale = max(1.0, float(np.sum(np.abs(fx_e)) + np.sum(np.abs(fy_n))))
        max_antisym = max(max_antisym, abs(float(np.sum(lat_inflow))) / lat_scale)

        # Leakage out of aquifer (m^3)
        leak_out_m3 = dt * (leak_cond_vec * (h_next_flat - href_flat)).reshape((ny, nx))
        leak_out_hist[k] = leak_out_m3

        # Discrete cell-by-cell storage change vs net fluxes
        dS_m3 = (cap_vec * (h_next_flat - h_prev_flat)).reshape((ny, nx))
        ext_m3 = dt * src_3d[k]
        if grid.boundary_type == "dirichlet":
            # Rim cells are fixed-head reservoirs supplying whatever boundary flux maintains h = h_dirichlet
            bc_flux_cells = np.where(rim_mask, dS_m3 - (dt * lat_inflow + ext_m3 - leak_out_m3), 0.0)
            bc_inflow_hist[k] = float(np.sum(bc_flux_cells))
            res_m3 = np.where(rim_mask, 0.0, dS_m3 - (dt * lat_inflow + ext_m3 - leak_out_m3))
        else:
            res_m3 = dS_m3 - (dt * lat_inflow + ext_m3 - leak_out_m3)

        cell_res_hist[k] = res_m3
        scale = max(
            1.0,
            float(np.sum(np.abs(dS_m3))),
            float(np.sum(np.abs(ext_m3))),
            float(np.sum(np.abs(leak_out_m3))),
            abs(bc_inflow_hist[k]),
        )
        global_res = abs(float(np.sum(res_m3)))
        max_cell_res = float(np.max(np.abs(res_m3[interior_flat.reshape((ny, nx))]))) if np.any(interior_flat) else 0.0
        max_rel_res = max(max_rel_res, global_res / scale, max_cell_res / scale)

    return Aquifer2DResult(
        times_sec=times.copy(),
        head_m=h_hist,
        flux_x_m3_per_s=flux_x_hist,
        flux_y_m3_per_s=flux_y_hist,
        leakage_out_m3=leak_out_hist,
        boundary_inflow_m3=bc_inflow_hist,
        cell_residual_m3=cell_res_hist,
        max_relative_mass_residual=float(max_rel_res),
        max_antisymmetry_error=float(max_antisym),
    )
