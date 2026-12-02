"""Multi-zone discrete finite-volume control-volume water mass balance.

Enforces exact discrete conservation over arbitrary timesteps dt with strictly
antisymmetric inter-zone Darcy exchange fluxes (F_ij = -F_ji) and explicit
hydrologic budget terms (P_eff, Q_in, Q_import, ET_a, Q_out, Q_pump).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MassBalanceResult:
    """Discrete multi-zone water-balance trajectory and conservation audit."""

    storage_m3: np.ndarray               # shape (n_steps + 1, n_zones)
    head_m: np.ndarray                   # shape (n_steps + 1, n_zones)
    delta_storage_m3: np.ndarray         # shape (n_steps, n_zones)
    net_flux_m3: np.ndarray              # shape (n_steps, n_zones)
    external_net_flux_m3: np.ndarray     # shape (n_steps, n_zones)
    exchange_flux_m3_per_s: np.ndarray   # shape (n_steps, n_zones, n_zones), F_ij = -F_ji
    zone_residual_m3: np.ndarray         # shape (n_steps, n_zones)
    basin_residual_m3: np.ndarray        # shape (n_steps,)
    max_relative_residual: float
    max_antisymmetry_error: float


def _as_2d_flux(
    arr: np.ndarray | float,
    n_steps: int,
    n_zones: int,
    name: str,
) -> np.ndarray:
    """Broadcast scalar, 1D, or 2D flux input to shape (n_steps, n_zones)."""
    val = np.asarray(arr, dtype=np.float64)
    if val.ndim == 0:
        return np.full((n_steps, n_zones), float(val), dtype=np.float64)
    if val.ndim == 1:
        if n_zones == 1 and len(val) == n_steps:
            return val.reshape(n_steps, 1)
        if len(val) == n_zones and n_steps > 1:
            return np.broadcast_to(val.reshape(1, n_zones), (n_steps, n_zones)).copy()
        if len(val) == n_zones and n_steps == 1:
            return val.reshape(1, n_zones)
        raise ValueError(
            f"{name} 1D shape {val.shape} is incompatible with (n_steps={n_steps}, n_zones={n_zones})"
        )
    if val.ndim == 2 and val.shape == (n_steps, n_zones):
        return val.copy()
    raise ValueError(
        f"{name} shape {val.shape} does not match expected ({n_steps}, {n_zones})"
    )


class ControlVolumeMassBalance:
    """Multi-zone implicit finite-volume water-balance integrator.

    For each control volume i at timestep k of length dt_k:
        S_i^{k+1} - S_i^k = dt_k * (
            P_eff_i^k + Q_in_i^k + Q_import_i^k
            - ET_a_i^k - Q_out_i^k - Q_pump_i^k
            + sum_j F_{ij}^{k+1}
        )
    where F_{ij}^{k+1} = C_{ij} * (h_j^{k+1} - h_i^{k+1}) = -F_{ji}^{k+1} is the
    strictly antisymmetric inter-zone Darcy exchange flux (m^3/s, positive into zone i),
    and storage relates linearly to zone hydraulic head via storage capacity V_i = A_i * S_i:
        S_i^{k+1} - S_i^k = V_i * (h_i^{k+1} - h_i^k).
    """

    def __init__(
        self,
        n_zones: int | None = None,
        conductance_m2_per_s: np.ndarray | None = None,
        storage_coeff_m2: np.ndarray | None = None,
        zone_names: list[str] | None = None,
        zone_areas_m2: np.ndarray | None = None,
        specific_yield: np.ndarray | float | None = None,
    ) -> None:
        if n_zones is None:
            if zone_areas_m2 is not None:
                n_zones = int(np.asarray(zone_areas_m2).shape[0])
            elif conductance_m2_per_s is not None:
                n_zones = int(np.asarray(conductance_m2_per_s).shape[0])
            elif storage_coeff_m2 is not None and np.ndim(storage_coeff_m2) > 0:
                n_zones = int(np.asarray(storage_coeff_m2).shape[0])
            elif zone_names is not None:
                n_zones = len(zone_names)
            else:
                n_zones = 1
        if n_zones < 1:
            raise ValueError("n_zones must be >= 1")
        self.n_zones = int(n_zones)

        if conductance_m2_per_s is None:
            cond = np.zeros((self.n_zones, self.n_zones), dtype=np.float64)
        else:
            cond = np.asarray(conductance_m2_per_s, dtype=np.float64)
            if cond.shape != (self.n_zones, self.n_zones):
                raise ValueError(
                    f"conductance_m2_per_s must have shape ({self.n_zones}, {self.n_zones})"
                )
            if np.any(cond < 0.0):
                raise ValueError("conductance_m2_per_s entries must be >= 0")
            if not np.allclose(cond, cond.T, rtol=1e-10, atol=1e-12):
                raise ValueError("conductance_m2_per_s must be symmetric (C_ij == C_ji)")
            cond = 0.5 * (cond + cond.T)
            np.fill_diagonal(cond, 0.0)
        self.conductance_m2_per_s = cond

        if storage_coeff_m2 is None and zone_areas_m2 is not None:
            areas = np.asarray(zone_areas_m2, dtype=np.float64)
            sy_arr = (
                np.ones(self.n_zones, dtype=np.float64)
                if specific_yield is None
                else np.broadcast_to(np.asarray(specific_yield, dtype=np.float64), (self.n_zones,))
            )
            storage_coeff_m2 = areas * sy_arr

        if storage_coeff_m2 is None:
            sc = np.ones(self.n_zones, dtype=np.float64)
        else:
            sc = np.asarray(storage_coeff_m2, dtype=np.float64)
            if sc.ndim == 0:
                sc = np.full(self.n_zones, float(sc), dtype=np.float64)
            if sc.shape != (self.n_zones,):
                raise ValueError(f"storage_coeff_m2 must have shape ({self.n_zones},)")
            if np.any(sc <= 0.0):
                raise ValueError("storage_coeff_m2 must be strictly > 0")
        self.storage_coeff_m2 = sc

        if zone_names is not None and len(zone_names) != self.n_zones:
            raise ValueError(f"zone_names length {len(zone_names)} != n_zones {self.n_zones}")
        self.zone_names = zone_names or [f"zone_{i}" for i in range(self.n_zones)]

        # Symmetric graph Laplacian L_C: (L_C @ h)_i = sum_j C_ij * (h_i - h_j)
        self._laplacian = np.diag(np.sum(self.conductance_m2_per_s, axis=1)) - self.conductance_m2_per_s

    def run_balance(
        self,
        dt_sec: np.ndarray | float,
        initial_storage_m3: np.ndarray | float,
        P_eff: np.ndarray | float = 0.0,
        Q_in: np.ndarray | float = 0.0,
        Q_import: np.ndarray | float = 0.0,
        ET_a: np.ndarray | float = 0.0,
        Q_out: np.ndarray | float = 0.0,
        Q_pump: np.ndarray | float = 0.0,
        initial_head_m: np.ndarray | None = None,
    ) -> MassBalanceResult:
        """Integrate multi-zone discrete water balance over arbitrary timesteps dt_sec."""
        dt_arr = np.asarray(dt_sec, dtype=np.float64)
        if dt_arr.ndim == 0:
            # Infer n_steps from the first non-scalar flux input if dt_sec is scalar
            n_steps = 1
            for cand in (P_eff, Q_in, Q_import, ET_a, Q_out, Q_pump):
                ca = np.asarray(cand, dtype=np.float64)
                if ca.ndim == 2:
                    n_steps = ca.shape[0]
                    break
                if ca.ndim == 1 and self.n_zones == 1:
                    n_steps = ca.shape[0]
                    break
            dt = np.full(n_steps, float(dt_arr), dtype=np.float64)
        elif dt_arr.ndim == 1:
            dt = dt_arr.copy()
            n_steps = len(dt)
        else:
            raise ValueError("dt_sec must be scalar or 1D array of positive timesteps")

        if n_steps < 1 or np.any(dt <= 0.0):
            raise ValueError("dt_sec must be non-empty and strictly > 0")

        s0 = np.asarray(initial_storage_m3, dtype=np.float64)
        if s0.ndim == 0:
            s0 = np.full(self.n_zones, float(s0), dtype=np.float64)
        if s0.shape != (self.n_zones,):
            raise ValueError(f"initial_storage_m3 must have shape ({self.n_zones},)")

        if initial_head_m is None:
            h0 = s0 / self.storage_coeff_m2
        else:
            h0 = np.asarray(initial_head_m, dtype=np.float64)
            if h0.ndim == 0:
                h0 = np.full(self.n_zones, float(h0), dtype=np.float64)
            if h0.shape != (self.n_zones,):
                raise ValueError(f"initial_head_m must have shape ({self.n_zones},)")

        p_eff = _as_2d_flux(P_eff, n_steps, self.n_zones, "P_eff")
        q_in = _as_2d_flux(Q_in, n_steps, self.n_zones, "Q_in")
        q_imp = _as_2d_flux(Q_import, n_steps, self.n_zones, "Q_import")
        et_a = _as_2d_flux(ET_a, n_steps, self.n_zones, "ET_a")
        q_out = _as_2d_flux(Q_out, n_steps, self.n_zones, "Q_out")
        q_pump = _as_2d_flux(Q_pump, n_steps, self.n_zones, "Q_pump")

        q_ext = p_eff + q_in + q_imp - et_a - q_out - q_pump
        ext_vol = dt[:, None] * q_ext

        storage = np.empty((n_steps + 1, self.n_zones), dtype=np.float64)
        head = np.empty((n_steps + 1, self.n_zones), dtype=np.float64)
        exch = np.zeros((n_steps, self.n_zones, self.n_zones), dtype=np.float64)
        net_flux = np.empty((n_steps, self.n_zones), dtype=np.float64)

        storage[0] = s0
        head[0] = h0

        cap = self.storage_coeff_m2
        cap_diag = np.diag(cap)
        cond = self.conductance_m2_per_s
        lap = self._laplacian

        for k in range(n_steps):
            dt_k = float(dt[k])
            h_prev = head[k]
            rhs = cap * h_prev + ext_vol[k]

            if self.n_zones == 1:
                h_next = rhs / cap
            else:
                mat = cap_diag + dt_k * lap
                h_next = np.linalg.solve(mat, rhs)

            head[k + 1] = h_next
            # Derive storage directly from solved hydraulic head so residual test is non-tautological
            storage[k + 1] = storage[k] + cap * (h_next - h_prev)

            # Strictly antisymmetric Darcy exchange matrix F_ij = C_ij * (h_j - h_i) = -F_ji
            f_k = np.zeros((self.n_zones, self.n_zones), dtype=np.float64)
            for i in range(self.n_zones):
                for j in range(i + 1, self.n_zones):
                    c_ij = cond[i, j]
                    if c_ij > 0.0:
                        flux_ij = c_ij * (h_next[j] - h_next[i])
                        f_k[i, j] = flux_ij
                        f_k[j, i] = -flux_ij
            exch[k] = f_k
            q_exch_in = np.sum(f_k, axis=1)
            net_flux[k] = ext_vol[k] + dt_k * q_exch_in

        delta_storage = storage[1:] - storage[:-1]
        zone_residual = delta_storage - net_flux
        basin_residual = np.sum(delta_storage, axis=1) - np.sum(ext_vol, axis=1)

        # Characteristic volume scale per step for honest relative conservation error
        gross_flux_vol = dt[:, None] * (
            np.abs(p_eff)
            + np.abs(q_in)
            + np.abs(q_imp)
            + np.abs(et_a)
            + np.abs(q_out)
            + np.abs(q_pump)
            + np.sum(np.abs(exch), axis=2)
        )
        zone_scale = np.maximum.reduce(
            [
                gross_flux_vol,
                np.abs(delta_storage),
                np.abs(storage[:-1]) * 1e-6,
                np.ones_like(gross_flux_vol),
            ]
        )
        basin_scale = np.maximum.reduce(
            [
                np.sum(gross_flux_vol, axis=1),
                np.abs(np.sum(delta_storage, axis=1)),
                np.abs(np.sum(storage[:-1], axis=1)) * 1e-6,
                np.ones(n_steps, dtype=np.float64),
            ]
        )

        max_zone_rel = float(np.max(np.abs(zone_residual) / zone_scale))
        max_basin_rel = float(np.max(np.abs(basin_residual) / basin_scale))
        max_antisym = float(np.max(np.abs(exch + np.swapaxes(exch, 1, 2))))

        return MassBalanceResult(
            storage_m3=storage,
            head_m=head,
            delta_storage_m3=delta_storage,
            net_flux_m3=net_flux,
            external_net_flux_m3=ext_vol,
            exchange_flux_m3_per_s=exch,
            zone_residual_m3=zone_residual,
            basin_residual_m3=basin_residual,
            max_relative_residual=max(max_zone_rel, max_basin_rel),
            max_antisymmetry_error=max_antisym,
        )

    def simulate(
        self,
        times_sec: np.ndarray,
        h_init_m: np.ndarray | float,
        inflow_m3_per_s: np.ndarray | float = 0.0,
        outflow_m3_per_s: np.ndarray | float = 0.0,
        et_m3_per_s: np.ndarray | float = 0.0,
    ) -> MassBalanceResult:
        """Convenience wrapper around `run_balance` accepting time grid and initial heads."""
        t = np.asarray(times_sec, dtype=np.float64)
        if t.ndim != 1 or len(t) < 2:
            raise ValueError("times_sec must be a 1D array with length >= 2")
        dt_sec = np.diff(t)
        h0 = np.broadcast_to(np.asarray(h_init_m, dtype=np.float64), (self.n_zones,)).copy()
        s0 = self.storage_coeff_m2 * h0
        return self.run_balance(
            dt_sec=dt_sec,
            initial_storage_m3=s0,
            Q_in=inflow_m3_per_s,
            Q_pump=outflow_m3_per_s,
            ET_a=et_m3_per_s,
            initial_head_m=h0,
        )
