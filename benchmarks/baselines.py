"""Strictly independent Stage 1 subsidence baselines (B0, B1, B1b, B2).

All baselines conform to the frozen ``SubsidencePredictor`` protocol in
``natural_model.contracts`` and return ``PoroelasticPrediction`` with
``u_z_elastic_m = u_z_total_m``, ``u_z_plastic_m = 0``, and
``max_plastic_violation = 0.0``.

None of these baselines contain an elastoplastic preconsolidation ratchet,
hydrodynamic aquitard diffusion lag, or control-volume mass conservation.
"""

from __future__ import annotations

import math

import numpy as np

from natural_model.contracts import PoroelasticPrediction

_SECONDS_PER_DAY = 86_400.0
_SECONDS_PER_YEAR = 365.25 * _SECONDS_PER_DAY
_OMEGA_ANNUAL = 2.0 * math.pi / _SECONDS_PER_YEAR


def _validate_series(
    times_sec: np.ndarray,
    h_well_m: np.ndarray,
    u_z_obs_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    t = np.asarray(times_sec, dtype=np.float64).ravel()
    h = np.asarray(h_well_m, dtype=np.float64).ravel()
    if t.size < 2 or t.size != h.size:
        raise ValueError("times_sec and h_well_m must be 1D arrays of equal length >= 2")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(h))):
        raise ValueError("times_sec and h_well_m must contain only finite values")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times_sec must be strictly increasing")
    u: np.ndarray | None = None
    if u_z_obs_m is not None:
        u = np.asarray(u_z_obs_m, dtype=np.float64).ravel()
        if u.size != t.size or not np.all(np.isfinite(u)):
            raise ValueError("u_z_obs_m must be finite and match times_sec length")
    return t, h, u


def _wrap_prediction(times_sec: np.ndarray, u_z_total_m: np.ndarray) -> PoroelasticPrediction:
    u_total = np.asarray(u_z_total_m, dtype=np.float64)
    return PoroelasticPrediction(
        times_sec=np.asarray(times_sec, dtype=np.float64),
        u_z_total_m=u_total,
        u_z_elastic_m=u_total.copy(),
        u_z_plastic_m=np.zeros_like(u_total),
        max_plastic_violation=0.0,
    )


class B0LinearTrend:
    """B0: Pure OLS linear trend in time: u_z(t) = a + b * (t - t0)."""

    name: str = "B0LinearTrend"

    def __init__(self) -> None:
        self.t0_sec_: float | None = None
        self.intercept_m_: float | None = None
        self.slope_m_per_sec_: float | None = None

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "B0LinearTrend":
        del sigma_u_m  # Strictly unweighted OLS trend on training epochs
        t, _, u = _validate_series(times_sec, h_well_m, u_z_obs_m)
        assert u is not None
        t0 = float(t[0])
        dt_yr = (t - t0) / _SECONDS_PER_YEAR
        design = np.column_stack([np.ones_like(dt_yr), dt_yr])
        coef, *_ = np.linalg.lstsq(design, u, rcond=None)
        self.t0_sec_ = t0
        self.intercept_m_ = float(coef[0])
        self.slope_m_per_sec_ = float(coef[1]) / _SECONDS_PER_YEAR
        return self

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction:
        if self.t0_sec_ is None or self.intercept_m_ is None or self.slope_m_per_sec_ is None:
            raise RuntimeError("B0LinearTrend must be fit before calling predict()")
        t, _, _ = _validate_series(times_sec, h_well_m)
        u_pred = self.intercept_m_ + self.slope_m_per_sec_ * (t - self.t0_sec_)
        return _wrap_prediction(t, u_pred)


class B1UnconstrainedML:
    """B1: L2-regularized nonlinear ML regressor without hysteresis or conservation.

    Maps stationary groundwater head + lag + annual Fourier features:
        [h(t), h(t - 30d), h(t - 90d), h(t)^2, sin(w*t), cos(w*t)] -> u_z(t)
    using ridge regression (L2 penalty on standardized non-intercept features).
    Represents a naive purely data-driven ML model trained on moderate/normal years
    with no elastoplastic preconsolidation ratchet and no mass conservation law.
    """

    name: str = "B1UnconstrainedML"

    def __init__(
        self,
        ridge_alpha: float = 1.0,
        lag_days: tuple[float, float] = (30.0, 90.0),
    ) -> None:
        if ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be >= 0")
        self.ridge_alpha = float(ridge_alpha)
        self.lag_days = (float(lag_days[0]), float(lag_days[1]))
        self.t0_sec_: float | None = None
        self.h_center_: float | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_scale_: np.ndarray | None = None
        self.intercept_m_: float | None = None
        self.weights_: np.ndarray | None = None
        self._train_times_sec: np.ndarray | None = None
        self._train_h_well_m: np.ndarray | None = None

    def _raw_features(self, t: np.ndarray, h: np.ndarray, t0: float, h_center: float) -> np.ndarray:
        lag30 = self.lag_days[0] * _SECONDS_PER_DAY
        lag90 = self.lag_days[1] * _SECONDS_PER_DAY
        # Strictly causal backward interpolation along the supplied head history
        h_lag30 = np.interp(t - lag30, t, h, left=h[0], right=h[-1])
        h_lag90 = np.interp(t - lag90, t, h, left=h[0], right=h[-1])
        h_c = h - h_center
        phase = _OMEGA_ANNUAL * (t - t0)
        return np.column_stack(
            [
                h_c,
                h_lag30 - h_center,
                h_lag90 - h_center,
                h_c * h_c,
                np.sin(phase),
                np.cos(phase),
            ]
        )

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "B1UnconstrainedML":
        del sigma_u_m  # Pure data-driven L2 ridge fit on training epochs
        t, h, u = _validate_series(times_sec, h_well_m, u_z_obs_m)
        assert u is not None
        t0 = float(t[0])
        h_center = float(np.mean(h))
        x_raw = self._raw_features(t, h, t0=t0, h_center=h_center)

        feat_mean = np.mean(x_raw, axis=0)
        feat_scale = np.std(x_raw, axis=0)
        feat_scale = np.where(feat_scale > 1e-12, feat_scale, 1.0)
        x_std = (x_raw - feat_mean) / feat_scale

        # Unpenalized intercept + L2-penalized standardized nonlinear features
        n_samples, n_feat = x_std.shape
        design = np.column_stack([np.ones(n_samples, dtype=np.float64), x_std])
        reg = np.zeros((n_feat + 1, n_feat + 1), dtype=np.float64)
        reg[1:, 1:] = self.ridge_alpha * np.eye(n_feat, dtype=np.float64)
        lhs = design.T @ design + reg
        rhs = design.T @ u
        theta = np.linalg.solve(lhs, rhs)

        self.t0_sec_ = t0
        self.h_center_ = h_center
        self.feat_mean_ = feat_mean
        self.feat_scale_ = feat_scale
        self.intercept_m_ = float(theta[0])
        self.weights_ = theta[1:].copy()
        self._train_times_sec = t.copy()
        self._train_h_well_m = h.copy()
        return self

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction:
        if (
            self.t0_sec_ is None
            or self.h_center_ is None
            or self.feat_mean_ is None
            or self.feat_scale_ is None
            or self.intercept_m_ is None
            or self.weights_ is None
        ):
            raise RuntimeError("B1UnconstrainedML must be fit before calling predict()")
        t, h, _ = _validate_series(times_sec, h_well_m)
        if self._train_times_sec is not None and self._train_h_well_m is not None:
            prefix_mask = self._train_times_sec < t[0]
            if np.any(prefix_mask):
                t_pre = self._train_times_sec[prefix_mask]
                h_pre = self._train_h_well_m[prefix_mask]
                n_pre = int(t_pre.size)
                t_comb = np.concatenate([t_pre, t])
                h_comb = np.concatenate([h_pre, h])
                x_raw = self._raw_features(
                    t_comb,
                    h_comb,
                    t0=self.t0_sec_,
                    h_center=self.h_center_,
                )[n_pre:]
            else:
                x_raw = self._raw_features(t, h, t0=self.t0_sec_, h_center=self.h_center_)
        else:
            x_raw = self._raw_features(t, h, t0=self.t0_sec_, h_center=self.h_center_)
        x_std = (x_raw - self.feat_mean_) / self.feat_scale_
        u_pred = self.intercept_m_ + x_std @ self.weights_
        return _wrap_prediction(t, u_pred)


class B1bMLWithTimeAndCumHead:
    """B1b: Stronger adversarial pure-ML L2 ridge baseline with time trend & cumulative drawdown.

    Maps standardized features:
        [h(t), h(t - 30d), h(t - 90d), h(t)^2, sin(w*t), cos(w*t), dt_yr, cum_drawdown_m_yr]
    where ``cum_drawdown_m_yr = trapezoid(max(0, h_init - h), dt_yr)``.
    Gives unconstrained ML both a secular time trend and cumulative drawdown memory,
    still without a Biot-Terzaghi aquitard diffusion PDE or elastoplastic return-mapping.
    Supports causal training-tail warm-start on ``predict()``.
    """

    name: str = "B1bMLWithTimeAndCumHead"

    def __init__(
        self,
        ridge_alpha: float = 1.0,
        lag_days: tuple[float, float] = (30.0, 90.0),
    ) -> None:
        if ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be >= 0")
        self.ridge_alpha = float(ridge_alpha)
        self.lag_days = (float(lag_days[0]), float(lag_days[1]))
        self.t0_sec_: float | None = None
        self.h_init_: float | None = None
        self.h_center_: float | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_scale_: np.ndarray | None = None
        self.intercept_m_: float | None = None
        self.weights_: np.ndarray | None = None
        self._train_times_sec: np.ndarray | None = None
        self._train_h_well_m: np.ndarray | None = None

    def _raw_features(
        self,
        t: np.ndarray,
        h: np.ndarray,
        t0: float,
        h_center: float,
        h_init: float,
    ) -> np.ndarray:
        lag30 = self.lag_days[0] * _SECONDS_PER_DAY
        lag90 = self.lag_days[1] * _SECONDS_PER_DAY
        h_lag30 = np.interp(t - lag30, t, h, left=h[0], right=h[-1])
        h_lag90 = np.interp(t - lag90, t, h, left=h[0], right=h[-1])
        h_c = h - h_center
        phase = _OMEGA_ANNUAL * (t - t0)
        dt_yr = (t - t0) / _SECONDS_PER_YEAR
        drawdown = np.maximum(0.0, h_init - h)
        trap = 0.5 * (drawdown[:-1] + drawdown[1:]) * np.diff(dt_yr)
        cum_drawdown_m_yr = np.concatenate(
            [np.zeros(1, dtype=np.float64), np.cumsum(trap, dtype=np.float64)]
        )
        return np.column_stack(
            [
                h_c,
                h_lag30 - h_center,
                h_lag90 - h_center,
                h_c * h_c,
                np.sin(phase),
                np.cos(phase),
                dt_yr,
                cum_drawdown_m_yr,
            ]
        )

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "B1bMLWithTimeAndCumHead":
        del sigma_u_m  # Pure data-driven L2 ridge fit on training epochs
        t, h, u = _validate_series(times_sec, h_well_m, u_z_obs_m)
        assert u is not None
        t0 = float(t[0])
        h_init = float(h[0])
        h_center = float(np.mean(h))
        x_raw = self._raw_features(t, h, t0=t0, h_center=h_center, h_init=h_init)

        feat_mean = np.mean(x_raw, axis=0)
        feat_scale = np.std(x_raw, axis=0)
        feat_scale = np.where(feat_scale > 1e-12, feat_scale, 1.0)
        x_std = (x_raw - feat_mean) / feat_scale

        n_samples, n_feat = x_std.shape
        design = np.column_stack([np.ones(n_samples, dtype=np.float64), x_std])
        reg = np.zeros((n_feat + 1, n_feat + 1), dtype=np.float64)
        reg[1:, 1:] = self.ridge_alpha * np.eye(n_feat, dtype=np.float64)
        lhs = design.T @ design + reg
        rhs = design.T @ u
        theta = np.linalg.solve(lhs, rhs)

        self.t0_sec_ = t0
        self.h_init_ = h_init
        self.h_center_ = h_center
        self.feat_mean_ = feat_mean
        self.feat_scale_ = feat_scale
        self.intercept_m_ = float(theta[0])
        self.weights_ = theta[1:].copy()
        self._train_times_sec = t.copy()
        self._train_h_well_m = h.copy()
        return self

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction:
        if (
            self.t0_sec_ is None
            or self.h_init_ is None
            or self.h_center_ is None
            or self.feat_mean_ is None
            or self.feat_scale_ is None
            or self.intercept_m_ is None
            or self.weights_ is None
        ):
            raise RuntimeError("B1bMLWithTimeAndCumHead must be fit before calling predict()")
        t, h, _ = _validate_series(times_sec, h_well_m)
        if self._train_times_sec is not None and self._train_h_well_m is not None:
            prefix_mask = self._train_times_sec < t[0]
            if np.any(prefix_mask):
                t_pre = self._train_times_sec[prefix_mask]
                h_pre = self._train_h_well_m[prefix_mask]
                n_pre = int(t_pre.size)
                t_comb = np.concatenate([t_pre, t])
                h_comb = np.concatenate([h_pre, h])
                x_raw = self._raw_features(
                    t_comb,
                    h_comb,
                    t0=self.t0_sec_,
                    h_center=self.h_center_,
                    h_init=self.h_init_,
                )[n_pre:]
            else:
                x_raw = self._raw_features(
                    t,
                    h,
                    t0=self.t0_sec_,
                    h_center=self.h_center_,
                    h_init=self.h_init_,
                )
        else:
            x_raw = self._raw_features(
                t,
                h,
                t0=self.t0_sec_,
                h_center=self.h_center_,
                h_init=self.h_init_,
            )
        x_std = (x_raw - self.feat_mean_) / self.feat_scale_
        u_pred = self.intercept_m_ + x_std @ self.weights_
        return _wrap_prediction(t, u_pred)


class B2StaticLinearSlope:
    """B2: Static linear subsidence-per-head GSP approximation: u_z(t) = u0 + S_static * (h(t) - h0)."""

    name: str = "B2StaticLinearSlope"

    def __init__(self) -> None:
        self.h0_m_: float | None = None
        self.u0_m_: float | None = None
        self.s_static_: float | None = None

    def fit(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
        u_z_obs_m: np.ndarray,
        sigma_u_m: np.ndarray | None = None,
    ) -> "B2StaticLinearSlope":
        del sigma_u_m  # Standard static OLS slope fit
        _, h, u = _validate_series(times_sec, h_well_m, u_z_obs_m)
        assert u is not None
        h0 = float(h[0])
        dh = h - h0
        design = np.column_stack([np.ones_like(dh), dh])
        coef, *_ = np.linalg.lstsq(design, u, rcond=None)
        self.h0_m_ = h0
        self.u0_m_ = float(coef[0])
        self.s_static_ = float(coef[1])
        return self

    def predict(
        self,
        times_sec: np.ndarray,
        h_well_m: np.ndarray,
    ) -> PoroelasticPrediction:
        if self.h0_m_ is None or self.u0_m_ is None or self.s_static_ is None:
            raise RuntimeError("B2StaticLinearSlope must be fit before calling predict()")
        t, h, _ = _validate_series(times_sec, h_well_m)
        u_pred = self.u0_m_ + self.s_static_ * (h - self.h0_m_)
        return _wrap_prediction(t, u_pred)


__all__ = [
    "B0LinearTrend",
    "B1UnconstrainedML",
    "B1bMLWithTimeAndCumHead",
    "B2StaticLinearSlope",
]
