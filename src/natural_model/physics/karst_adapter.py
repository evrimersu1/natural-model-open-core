"""Karst cover-collapse (obruk) susceptibility adapter for soluble carbonate basins.

Designed for `GeomechanicalRegime.ALLUVIAL_PLUS_KARST_OBRUK` (e.g., Konya Closed Basin,
`configs/basins/konya_kcb.json`). Computes calibrated cover-collapse susceptibility in
[0, 1] that is strictly monotonically non-decreasing in:
  1. Effective overburden stress surge (`delta_sigma_eff_pa`, Pa)
  2. Groundwater drawdown rate (`drawdown_rate_m_yr`, m/yr, positive downward)
  3. Local spatial InSAR subsidence gradient (`insar_grad_mm_per_km_yr`, mm/(km*yr))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from natural_model.schema.basin_config import BasinConfig, GeomechanicalRegime


@dataclass(frozen=True)
class KarstHazardResult:
    """Calibrated karst cover-collapse susceptibility and hazard diagnostics."""

    susceptibility: np.ndarray           # values strictly in [0, 1]
    hazard_logit: np.ndarray             # monotonic dimensionless hazard index
    stress_term: np.ndarray
    drawdown_term: np.ndarray
    gradient_term: np.ndarray


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid bounded in [0, 1]."""
    z_arr = np.asarray(z, dtype=np.float64)
    pos = z_arr >= 0.0
    out = np.empty_like(z_arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return np.clip(out, 0.0, 1.0)


class KarstHazardModel:
    """Monotonic cover-collapse (obruk) susceptibility model for karst-alluvial basins."""

    def __init__(
        self,
        *,
        critical_stress_surge_pa: float = 1.5e5,
        critical_drawdown_rate_m_yr: float = 1.5,
        critical_insar_grad_mm_per_km_yr: float = 25.0,
        weight_stress: float = 1.2,
        weight_drawdown: float = 1.4,
        weight_gradient: float = 1.2,
        intercept: float = -3.2,
    ) -> None:
        if critical_stress_surge_pa <= 0.0:
            raise ValueError("critical_stress_surge_pa must be > 0")
        if critical_drawdown_rate_m_yr <= 0.0:
            raise ValueError("critical_drawdown_rate_m_yr must be > 0")
        if critical_insar_grad_mm_per_km_yr <= 0.0:
            raise ValueError("critical_insar_grad_mm_per_km_yr must be > 0")
        if weight_stress < 0.0 or weight_drawdown < 0.0 or weight_gradient < 0.0:
            raise ValueError("Hazard weights must be >= 0 to guarantee monotonicity")

        self.critical_stress_surge_pa = float(critical_stress_surge_pa)
        self.critical_drawdown_rate_m_yr = float(critical_drawdown_rate_m_yr)
        self.critical_insar_grad_mm_per_km_yr = float(critical_insar_grad_mm_per_km_yr)
        self.weight_stress = float(weight_stress)
        self.weight_drawdown = float(weight_drawdown)
        self.weight_gradient = float(weight_gradient)
        self.intercept = float(intercept)

    @classmethod
    def from_basin_config(cls, config: BasinConfig) -> "KarstHazardModel":
        """Instantiate from a declarative `BasinConfig` with karst priors."""
        if config.geomechanical_regime != GeomechanicalRegime.ALLUVIAL_PLUS_KARST_OBRUK:
            raise ValueError(
                f"KarstHazardModel requires regime ALLUVIAL_PLUS_KARST_OBRUK, "
                f"got {config.geomechanical_regime.value} for basin '{config.basin_id}'."
            )
        priors = config.karst_adapter_priors or {}
        if not priors.get("enabled", False):
            raise ValueError(f"karst_adapter_priors not enabled for basin '{config.basin_id}'.")

        crit_dd = float(priors.get("critical_drawdown_rate_m_yr", 1.5))
        crit_grad = float(priors.get("insar_gradient_precursor_mm_per_km_yr", 25.0))
        # Characteristic critical effective stress surge equivalent to ~10 years at critical drawdown
        gamma_w = config.physical_priors.water_density_kg_m3 * config.physical_priors.gravity_m_s2
        crit_stress_pa = float(priors.get("critical_stress_surge_pa", gamma_w * 10.0 * crit_dd))

        return cls(
            critical_stress_surge_pa=crit_stress_pa,
            critical_drawdown_rate_m_yr=crit_dd,
            critical_insar_grad_mm_per_km_yr=crit_grad,
        )

    def evaluate(
        self,
        delta_sigma_eff_pa: np.ndarray | float,
        drawdown_rate_m_yr: np.ndarray | float,
        insar_grad_mm_per_km_yr: np.ndarray | float,
    ) -> KarstHazardResult:
        """Compute susceptibility in [0, 1] and individual monotonic driver contributions."""
        sig, dd, grad = np.broadcast_arrays(
            np.asarray(delta_sigma_eff_pa, dtype=np.float64),
            np.asarray(drawdown_rate_m_yr, dtype=np.float64),
            np.asarray(insar_grad_mm_per_km_yr, dtype=np.float64),
        )
        stress_term = self.weight_stress * (sig / self.critical_stress_surge_pa)
        drawdown_term = self.weight_drawdown * (dd / self.critical_drawdown_rate_m_yr)
        gradient_term = self.weight_gradient * (grad / self.critical_insar_grad_mm_per_km_yr)
        logit = stress_term + drawdown_term + gradient_term + self.intercept
        susceptibility = _stable_sigmoid(logit)
        return KarstHazardResult(
            susceptibility=susceptibility,
            hazard_logit=logit,
            stress_term=stress_term,
            drawdown_term=drawdown_term,
            gradient_term=gradient_term,
        )

    def predict_susceptibility(
        self,
        delta_sigma_eff_pa: np.ndarray | float,
        drawdown_rate_m_yr: np.ndarray | float,
        insar_grad_mm_per_km_yr: np.ndarray | float,
    ) -> np.ndarray:
        """Return cover-collapse susceptibility in [0, 1]."""
        return self.evaluate(
            delta_sigma_eff_pa=delta_sigma_eff_pa,
            drawdown_rate_m_yr=drawdown_rate_m_yr,
            insar_grad_mm_per_km_yr=insar_grad_mm_per_km_yr,
        ).susceptibility

    def __call__(
        self,
        delta_sigma_eff_pa: np.ndarray | float,
        drawdown_rate_m_yr: np.ndarray | float,
        insar_grad_mm_per_km_yr: np.ndarray | float,
    ) -> np.ndarray:
        return self.predict_susceptibility(
            delta_sigma_eff_pa=delta_sigma_eff_pa,
            drawdown_rate_m_yr=drawdown_rate_m_yr,
            insar_grad_mm_per_km_yr=insar_grad_mm_per_km_yr,
        )

    def fit(
        self,
        delta_sigma_eff_pa: np.ndarray,
        drawdown_rate_m_yr: np.ndarray,
        insar_grad_mm_per_km_yr: np.ndarray,
        obruk_event: np.ndarray,
        l2_reg: float = 0.05,
    ) -> "KarstHazardModel":
        """Fit non-negative hazard weights on labeled obruk collapse/non-collapse observations."""
        x_sig = np.asarray(delta_sigma_eff_pa, dtype=np.float64) / self.critical_stress_surge_pa
        x_dd = np.asarray(drawdown_rate_m_yr, dtype=np.float64) / self.critical_drawdown_rate_m_yr
        x_grad = np.asarray(insar_grad_mm_per_km_yr, dtype=np.float64) / self.critical_insar_grad_mm_per_km_yr
        y = np.asarray(obruk_event, dtype=np.float64)
        if not (x_sig.shape == x_dd.shape == x_grad.shape == y.shape and x_sig.ndim == 1 and len(y) >= 4):
            raise ValueError("Inputs must be 1D arrays of matching length >= 4")
        if np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("obruk_event labels must lie in [0, 1]")

        w0 = np.array(
            [self.weight_stress, self.weight_drawdown, self.weight_gradient, self.intercept],
            dtype=np.float64,
        )

        def nll(params: np.ndarray) -> float:
            ws, wd, wg, b = params
            z = ws * x_sig + wd * x_dd + wg * x_grad + b
            # Numerically stable binary cross-entropy: log(1 + exp(z)) - y * z
            loss = np.mean(np.logaddexp(0.0, z) - y * z)
            reg = 0.5 * l2_reg * float(ws * ws + wd * wd + wg * wg)
            return float(loss + reg)

        res = minimize(
            nll,
            w0,
            method="L-BFGS-B",
            bounds=[(0.0, 20.0), (0.0, 20.0), (0.0, 20.0), (-20.0, 10.0)],
        )
        self.weight_stress = float(res.x[0])
        self.weight_drawdown = float(res.x[1])
        self.weight_gradient = float(res.x[2])
        self.intercept = float(res.x[3])
        return self
