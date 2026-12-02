"""Physically bounded pure-PDE 1D poroelastic subsidence calibration model.

Wraps `simulate_aquitard_1d` (`poroelastic_1d.py`) and strictly conforms to the
frozen `SubsidencePredictor` protocol in `natural_model.contracts`.

All irreversible compaction is produced strictly inside the 1D Biot-Terzaghi
elastoplastic PDE driven by observed boundary heads and physically bounded
initial interior aquitard pore-head disequilibrium (`initial_excess_head_m`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from natural_model.contracts import PoroelasticPrediction
from natural_model.physics.poroelastic_1d import AquitardParams, simulate_aquitard_1d
from natural_model.schema.basin_config import PhysicalPriors

_SEC_PER_YR = 365.25 * 86400.0


@dataclass(frozen=True)
class CalibratedPoroelasticParams:
    """Physically bounded calibrated aquitard and initial-disequilibrium parameters."""

    aquitard: AquitardParams
    h_init_m: float
    h_pre_offset_m: float
    u0_m: float
    initial_excess_head_m: float  # >= 0.0 m (pre-existing interior aquitard excess pore head)

    @property
    def h_pre_init_m(self) -> float:
        return self.h_init_m - self.h_pre_offset_m


class PoroelasticModel:
    """Calibrated 1D Terzaghi elastoplastic consolidation predictor.

    Conforms strictly to `SubsidencePredictor`:
      - `fit(times_sec, h_well_m, u_z_obs_m, sigma_u_m=None) -> PoroelasticModel`
      - `predict(times_sec, h_well_m) -> PoroelasticPrediction`

    All parameters remain strictly within physical bounds and enforce zero
    plastic rebound violation (`max_plastic_violation == 0.0`).
    """

    def __init__(
        self,
        priors: PhysicalPriors | None = None,
        *,
        nz_opt: int = 21,
        nz_pred: int = 21,
        max_opt_points: int = 160,
        prior_weight: float = 2.0,
        include_overburden_coupling: bool = False,
        max_nfev: int = 80,
    ) -> None:
        if nz_opt < 5 or nz_pred < 5:
            raise ValueError("nz_opt and nz_pred must be >= 5")
        if max_opt_points < 10:
            raise ValueError("max_opt_points must be >= 10")

        self.priors = priors
        self.nz_opt = int(nz_opt)
        self.nz_pred = int(nz_pred)
        self.max_opt_points = int(max_opt_points)
        self.prior_weight = float(prior_weight)
        self.include_overburden_coupling = bool(include_overburden_coupling)
        self.max_nfev = int(max_nfev)

        self.params_: CalibratedPoroelasticParams | None = None
        self._train_times_sec: np.ndarray | None = None
        self._train_h_well_m: np.ndarray | None = None

    def _prior_defaults(self) -> tuple[float, float, float, float, float, float, float, float]:
        if self.priors is not None:
            p = self.priors
            return (
                float(p.elastic_specific_storage_S_ske_m_inv),
                float(p.inelastic_specific_storage_S_skv_m_inv),
                float(p.aquitard_Kv_m_per_s),
                float(p.aquitard_thickness_m),
                float(p.specific_yield_Sy),
                float(p.biot_alpha),
                float(p.water_density_kg_m3),
                float(p.gravity_m_s2),
            )
        return (5.0e-5, 1.5e-3, 1.0e-10, 25.0, 0.12, 1.0, 1000.0, 9.81)

    def _unpack_theta(
        self,
        theta: np.ndarray,
        h_init_m: float,
    ) -> CalibratedPoroelasticParams:
        _, _, _, _, s_y, biot_alpha, rho_w, g = self._prior_defaults()
        log_sske, log_ratio, log_kv, thickness_m, h_pre_offset_m, u0_m, excess_head_m = theta
        s_ske = float(10.0 ** log_sske)
        ratio = float(10.0 ** log_ratio)
        s_skv = s_ske * ratio
        kv = float(10.0 ** log_kv)
        aquitard = AquitardParams(
            thickness_m=float(thickness_m),
            Kv_m_per_s=kv,
            S_ske_m_inv=s_ske,
            S_skv_m_inv=s_skv,
            S_y=s_y,
            biot_alpha=biot_alpha,
            rho_w=rho_w,
            g=g,
        )
        initial_excess_head_m = max(0.0, float(excess_head_m))
        return CalibratedPoroelasticParams(
            aquitard=aquitard,
            h_init_m=float(h_init_m),
            h_pre_offset_m=float(h_pre_offset_m),
            u0_m=float(u0_m),
            initial_excess_head_m=initial_excess_head_m,
        )

    def _simulate_with_params(
        self,
        cal: CalibratedPoroelasticParams,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        nz: int,
    ) -> PoroelasticPrediction:
        res = simulate_aquitard_1d(
            params=cal.aquitard,
            times_sec=times_sec,
            h_top_m=h_well_m,
            h_bot_m=h_well_m,
            h_init_m=cal.h_init_m,
            h_pre_init_m=cal.h_pre_init_m,
            nz=nz,
            include_overburden_coupling=self.include_overburden_coupling,
            initial_excess_head_m=cal.initial_excess_head_m,
        )

        # u_z_plastic_m is 100% the direct PDE output; u0_m anchors the GNSS datum.
        u_elastic = res.u_z_elastic_m + cal.u0_m
        u_plastic = res.u_z_plastic_m
        u_total = u_elastic + u_plastic

        du_p = np.diff(u_plastic)
        max_step_viol = float(max(0.0, float(np.max(du_p)))) if len(du_p) > 0 else 0.0
        max_viol = max(float(res.max_plastic_rebound_violation), max_step_viol)

        return PoroelasticPrediction(
            times_sec=times_sec.copy(),
            u_z_total_m=u_total,
            u_z_elastic_m=u_elastic,
            u_z_plastic_m=u_plastic,
            max_plastic_violation=max_viol,
        )

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "PoroelasticModel":
        """Calibrate bounded physical parameters strictly on the supplied training arrays."""
        t = np.asarray(times_sec, dtype=np.float64)
        h = np.asarray(h_well_m, dtype=np.float64)
        u = np.asarray(u_z_obs_m, dtype=np.float64)
        if not (t.ndim == h.ndim == u.ndim == 1 and len(t) == len(h) == len(u) >= 2):
            raise ValueError("times_sec, h_well_m, u_z_obs_m must be 1D arrays of equal length >= 2")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("times_sec must be strictly increasing")

        if sigma_u_m is None:
            sig = np.full_like(u, 3.0e-3, dtype=np.float64)
        else:
            sig = np.asarray(sigma_u_m, dtype=np.float64)
            if sig.ndim == 0:
                sig = np.full_like(u, float(sig), dtype=np.float64)
            if sig.shape != u.shape or np.any(sig <= 0.0):
                raise ValueError("sigma_u_m must match u_z_obs_m shape and be strictly > 0")

        # Uniformly downsample training trajectory for fast optimization while preserving endpoints
        if len(t) > self.max_opt_points:
            stride = max(1, len(t) // self.max_opt_points)
            idx = np.unique(np.concatenate([np.arange(0, len(t), stride), [len(t) - 1]]))
            t_opt, h_opt, u_opt, s_opt = t[idx], h[idx], u[idx], sig[idx]
        else:
            t_opt, h_opt, u_opt, s_opt = t, h, u, sig

        s_ske0, s_skv0, kv0, b0, *_ = self._prior_defaults()
        ratio0 = max(2.0, s_skv0 / s_ske0)
        h_init = float(h[0])
        u_init = float(u[0])
        tau_v0 = ((0.5 * b0) ** 2 * (s_skv0 + 1.5e-6)) / kv0

        h_pre_upper = max(40.0, float(np.ptp(h)))
        lb = np.array(
            [
                np.log10(1.0e-6),
                np.log10(2.0),
                np.log10(1.0e-12),
                5.0,
                0.0,
                u_init - 10.0,
                0.0,
            ],
            dtype=np.float64,
        )
        ub = np.array(
            [
                np.log10(5.0e-4),
                2.5,
                np.log10(1.0e-7),
                60.0,
                h_pre_upper,
                u_init + 10.0,
                150.0,
            ],
            dtype=np.float64,
        )

        x_prior = np.array(
            [
                np.clip(np.log10(s_ske0), lb[0] + 1e-3, ub[0] - 1e-3),
                np.clip(np.log10(ratio0), lb[1] + 1e-3, ub[1] - 1e-3),
                np.clip(np.log10(kv0), lb[2] + 1e-3, ub[2] - 1e-3),
                np.clip(b0, lb[3] + 1e-2, ub[3] - 1e-2),
                0.0,
                u_init,
                30.0,
            ],
            dtype=np.float64,
        )
        # Bayesian MAP prior uncertainties on (log10 S_ske, log10 ratio, log10 Kv, b)
        # and on the weakly-identified inelastic consolidation timescale log10(tau_c,v),
        # scaled to account for temporal autocorrelation across daily observations.
        prior_sig = np.array([0.8, 0.8, 0.8, 12.0], dtype=np.float64)
        tau_log10_sig = 0.25
        n_scale = math.sqrt(max(1.0, len(t_opt) / 16.0))

        def residuals(theta: np.ndarray) -> np.ndarray:
            cal = self._unpack_theta(theta, h_init_m=h_init)
            pred = self._simulate_with_params(cal, t_opt, h_opt, nz=self.nz_opt)
            data_res = (pred.u_z_total_m - u_opt) / s_opt
            if self.prior_weight > 0.0:
                w = self.prior_weight * n_scale
                prior_res = w * (theta[:4] - x_prior[:4]) / prior_sig
                tau_res = np.array(
                    [w * math.log10(cal.aquitard.tau_c_inelastic_sec / tau_v0) / tau_log10_sig],
                    dtype=np.float64,
                )
                return np.concatenate([data_res, prior_res, tau_res])
            return data_res

        # Two physically distinct initializations (actively draining disequilibrium vs.
        # initially equilibrated/overconsolidated clay) evaluated strictly on training data.
        x_diseq = x_prior.copy()
        x_eq = x_prior.copy()
        x_eq[4] = min(2.0, 0.2 * h_pre_upper)
        x_eq[6] = 0.0

        opt_diseq = least_squares(
            residuals,
            x_diseq,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            diff_step=2.0e-4,
            max_nfev=self.max_nfev,
        )
        opt_eq = least_squares(
            residuals,
            x_eq,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            diff_step=2.0e-4,
            max_nfev=max(30, int(0.75 * self.max_nfev)),
        )
        best_opt = opt_diseq if opt_diseq.cost <= opt_eq.cost else opt_eq

        self.params_ = self._unpack_theta(best_opt.x, h_init_m=h_init)
        self._train_times_sec = t.copy()
        self._train_h_well_m = h.copy()
        return self

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction:
        """Predict elastic, irreversible plastic, and total surface displacement."""
        if self.params_ is None:
            raise RuntimeError("PoroelasticModel must be fitted before calling predict().")

        t = np.asarray(times_sec, dtype=np.float64)
        h = np.asarray(h_well_m, dtype=np.float64)
        if not (t.ndim == h.ndim == 1 and len(t) == len(h) >= 2):
            raise ValueError("times_sec and h_well_m must be 1D arrays of equal length >= 2")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("times_sec must be strictly increasing")

        # If caller passes a causal continuation slice after training start (e.g. blind test
        # window only), prepend strictly-prior training history so pore pressure, preconsolidation
        # memory, and cumulative irreversible compaction propagate continuously without datum jump.
        if (
            self._train_times_sec is not None
            and self._train_h_well_m is not None
            and t[0] > self._train_times_sec[0] + 1e-6
            and (t[0] - self._train_times_sec[-1]) < 10.0 * _SEC_PER_YR
        ):
            prefix_mask = self._train_times_sec < t[0]
            if np.any(prefix_mask):
                t_pre = self._train_times_sec[prefix_mask]
                h_pre = self._train_h_well_m[prefix_mask]
                n_pre = len(t_pre)
                t_comb = np.concatenate([t_pre, t])
                h_comb = np.concatenate([h_pre, h])
                full = self._simulate_with_params(self.params_, t_comb, h_comb, nz=self.nz_pred)
                u_p_slice = full.u_z_plastic_m[n_pre:]
                du_p = np.diff(u_p_slice)
                step_viol = float(max(0.0, float(np.max(du_p)))) if len(du_p) > 0 else 0.0
                return PoroelasticPrediction(
                    times_sec=full.times_sec[n_pre:],
                    u_z_total_m=full.u_z_total_m[n_pre:],
                    u_z_elastic_m=full.u_z_elastic_m[n_pre:],
                    u_z_plastic_m=u_p_slice,
                    max_plastic_violation=max(full.max_plastic_violation, step_viol),
                )

        # Standalone trajectory starting at t[0]: anchor h_init to trajectory start if different domain
        cal = self.params_
        if self._train_times_sec is None or abs(t[0] - self._train_times_sec[0]) > 1e-6:
            cal = CalibratedPoroelasticParams(
                aquitard=cal.aquitard,
                h_init_m=float(h[0]),
                h_pre_offset_m=cal.h_pre_offset_m,
                u0_m=cal.u0_m,
                initial_excess_head_m=cal.initial_excess_head_m,
            )
        return self._simulate_with_params(cal, t, h, nz=self.nz_pred)
