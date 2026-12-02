"""Unit and contract tests for Stage 1 baselines, alignment, and leakage guards."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.baselines import (  # noqa: E402
    B0LinearTrend,
    B1bMLWithTimeAndCumHead,
    B1UnconstrainedML,
    B2StaticLinearSlope,
)
from benchmarks.run_stage1_benchmark import (  # noqa: E402
    AlignedWellGnssSeries,
    LeakageError,
    TemporalSplitBounds,
    align_well_and_gnss,
    assert_no_provenance_leakage,
    assert_no_temporal_leakage,
    evaluate_models_on_station,
    load_temporal_splits,
    run_counterfactual_recharge_diagnostic,
)
from natural_model.contracts import PoroelasticPrediction, SubsidencePredictor  # noqa: E402

FIXTURE_PARQUET = REPO_ROOT / "data/fixtures/tule_5_022_13_fixture.parquet"


@pytest.fixture(scope="module")
def tule_fixture_df() -> pd.DataFrame:
    assert FIXTURE_PARQUET.exists(), f"Missing committed offline fixture: {FIXTURE_PARQUET}"
    return pd.read_parquet(FIXTURE_PARQUET)


@pytest.fixture(scope="module")
def aligned_p056(tule_fixture_df: pd.DataFrame):
    return align_well_and_gnss(
        df=tule_fixture_df,
        well_station="355933119062001",
        gnss_station="P056",
        max_gap_days=10.0,
    )


def test_real_fixture_alignment_and_provenance(tule_fixture_df: pd.DataFrame, aligned_p056) -> None:
    assert_no_provenance_leakage(tule_fixture_df)
    assert aligned_p056.times_sec.size > 1500
    assert np.all(np.diff(aligned_p056.times_sec) > 0.0)
    assert np.all(np.isfinite(aligned_p056.h_well_m))
    assert np.all(np.isfinite(aligned_p056.u_z_obs_m))
    assert np.all(aligned_p056.sigma_u_m > 0.0)
    assert abs(aligned_p056.u_z_obs_m[0]) < 1e-12


@pytest.mark.parametrize(
    "baseline_cls",
    [B0LinearTrend, B1UnconstrainedML, B1bMLWithTimeAndCumHead, B2StaticLinearSlope],
)
def test_baseline_contracts_on_real_fixture(baseline_cls, aligned_p056) -> None:
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    in_window = (aligned_p056.times_sec >= splits.train_start_utc) & (
        aligned_p056.times_sec <= splits.rebound_end_utc
    )
    t = aligned_p056.times_sec[in_window]
    h = aligned_p056.h_well_m[in_window]
    u = aligned_p056.u_z_obs_m[in_window]
    sig = aligned_p056.sigma_u_m[in_window]

    m_train = (t >= splits.train_start_utc) & (t <= splits.train_end_utc)
    m_holdout = (t >= splits.drought_start_utc) & (t <= splits.rebound_end_utc)
    assert_no_temporal_leakage(
        t[m_train],
        t[m_holdout],
        splits.train_end_utc,
        train_start_utc=splits.train_start_utc,
    )

    model = baseline_cls()
    with pytest.raises(RuntimeError):
        model.predict(t, h)

    fitted = model.fit(t[m_train], h[m_train], u[m_train], sigma_u_m=sig[m_train])
    assert fitted is model

    pred = fitted.predict(t, h)
    assert isinstance(pred, PoroelasticPrediction)
    assert pred.times_sec.shape == t.shape
    assert pred.u_z_total_m.shape == t.shape
    assert pred.u_z_elastic_m.shape == t.shape
    assert pred.u_z_plastic_m.shape == t.shape
    assert np.all(np.isfinite(pred.u_z_total_m))
    assert np.allclose(pred.u_z_elastic_m, pred.u_z_total_m)
    assert np.all(pred.u_z_plastic_m == 0.0)
    assert pred.max_plastic_violation == 0.0

    # Predictions must be deterministic
    pred2 = fitted.predict(t, h)
    assert np.array_equal(pred.u_z_total_m, pred2.u_z_total_m)

    # Sanity bounds on real P056 holdout RMSE (non-trivial, finite, < 1000 mm)
    holdout_rmse_mm = float(
        np.sqrt(np.mean((pred.u_z_total_m[m_holdout] - u[m_holdout]) ** 2)) * 1000.0
    )
    assert 5.0 < holdout_rmse_mm < 500.0


def test_b1_and_b2_fail_wet_rebound_hysteresis_on_real_p056(aligned_p056) -> None:
    """B1 and B2 lack a preconsolidation ratchet, so they suffer large error during 2023-2024 rebound."""
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    in_window = aligned_p056.times_sec <= splits.rebound_end_utc
    t = aligned_p056.times_sec[in_window]
    h = aligned_p056.h_well_m[in_window]
    u = aligned_p056.u_z_obs_m[in_window]

    m_train = t <= splits.train_end_utc
    m_rebound = (t >= splits.rebound_start_utc) & (t <= splits.rebound_end_utc)

    for cls in (B1UnconstrainedML, B2StaticLinearSlope):
        pred = cls().fit(t[m_train], h[m_train], u[m_train]).predict(t, h)
        rebound_rmse_mm = float(
            np.sqrt(np.mean((pred.u_z_total_m[m_rebound] - u[m_rebound]) ** 2)) * 1000.0
        )
        # Because head rebounds near 2018 levels while real subsidence stays permanent, RMSE > 200 mm
        assert rebound_rmse_mm > 200.0


def test_temporal_leakage_guard_rejects_post_2020_train_timestamps(aligned_p056) -> None:
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    t = aligned_p056.times_sec
    m_train = t <= splits.train_end_utc
    m_holdout = (t >= splits.drought_start_utc) & (t <= splits.rebound_end_utc)

    # Valid split passes
    assert_no_temporal_leakage(t[m_train], t[m_holdout], splits.train_end_utc)

    # Inject a single 2021-01-01 timestamp into training -> MUST raise LeakageError
    leaked_ts = float(pd.Timestamp("2021-01-01T00:00:00Z").timestamp())
    t_train_leaked = np.append(t[m_train], leaked_ts)
    with pytest.raises(LeakageError, match="Temporal leakage"):
        assert_no_temporal_leakage(t_train_leaked, t[m_holdout], splits.train_end_utc)

    # Inject a training timestamp into holdout test set -> MUST raise LeakageError
    t_test_leaked = np.insert(t[m_holdout], 0, float(pd.Timestamp("2020-12-31T00:00:00Z").timestamp()))
    with pytest.raises(LeakageError, match="Temporal leakage"):
        assert_no_temporal_leakage(t[m_train], t_test_leaked, splits.train_end_utc)


def test_provenance_leakage_guard_rejects_physics_simulated_rows(tule_fixture_df: pd.DataFrame) -> None:
    contaminated = tule_fixture_df.head(5).copy()
    contaminated.loc[contaminated.index[0], "provenance_class"] = "PHYSICS_SIMULATED"
    with pytest.raises(LeakageError, match="PHYSICS_SIMULATED"):
        assert_no_provenance_leakage(contaminated)


@pytest.mark.parametrize("baseline_cls", [B1UnconstrainedML, B1bMLWithTimeAndCumHead])
def test_ml_baselines_causal_warm_start_parity(baseline_cls, aligned_p056) -> None:
    """predict(t_holdout, h_holdout) must match predict(t_full, h_full)[holdout] to < 1e-9."""
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    in_window = (aligned_p056.times_sec >= splits.train_start_utc) & (
        aligned_p056.times_sec <= splits.rebound_end_utc
    )
    t_full = aligned_p056.times_sec[in_window]
    h_full = aligned_p056.h_well_m[in_window]
    u_full = aligned_p056.u_z_obs_m[in_window]
    sig_full = aligned_p056.sigma_u_m[in_window]

    m_train = (t_full >= splits.train_start_utc) & (t_full <= splits.train_end_utc)
    m_holdout = (t_full >= splits.drought_start_utc) & (t_full <= splits.rebound_end_utc)

    model = baseline_cls().fit(
        t_full[m_train],
        h_full[m_train],
        u_full[m_train],
        sigma_u_m=sig_full[m_train],
    )
    pred_full = model.predict(t_full, h_full)
    pred_holdout = model.predict(t_full[m_holdout], h_full[m_holdout])

    max_diff = float(np.max(np.abs(pred_full.u_z_total_m[m_holdout] - pred_holdout.u_z_total_m)))
    assert max_diff < 1e-9, f"{baseline_cls.__name__} warm-start mismatch: {max_diff:.3e}"


def test_b1b_conforms_strictly_to_subsidence_predictor_protocol(aligned_p056) -> None:
    """B1bMLWithTimeAndCumHead must strictly match the SubsidencePredictor protocol."""
    import inspect

    model = B1bMLWithTimeAndCumHead()
    # Verify method signatures match SubsidencePredictor exactly
    proto_fit = inspect.signature(SubsidencePredictor.fit)
    model_fit = inspect.signature(type(model).fit)
    assert list(model_fit.parameters.keys()) == list(proto_fit.parameters.keys())
    assert model_fit.parameters["sigma_u_m"].default is None

    proto_pred = inspect.signature(SubsidencePredictor.predict)
    model_pred = inspect.signature(type(model).predict)
    assert list(model_pred.parameters.keys()) == list(proto_pred.parameters.keys())

    # Verify 8 features: [h, h_lag30, h_lag90, h^2, sin, cos, dt_yr, cum_drawdown_m_yr]
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    in_window = (aligned_p056.times_sec >= splits.train_start_utc) & (
        aligned_p056.times_sec <= splits.rebound_end_utc
    )
    t = aligned_p056.times_sec[in_window]
    h = aligned_p056.h_well_m[in_window]
    u = aligned_p056.u_z_obs_m[in_window]
    m_train = (t >= splits.train_start_utc) & (t <= splits.train_end_utc)

    fitted = model.fit(t[m_train], h[m_train], u[m_train])
    assert fitted is model
    assert fitted.weights_ is not None and fitted.weights_.shape == (8,)
    pred = fitted.predict(t, h)
    assert isinstance(pred, PoroelasticPrediction)
    assert pred.max_plastic_violation == 0.0
    assert np.all(pred.u_z_plastic_m == 0.0)


def test_train_start_utc_lower_bound_enforced(aligned_p056) -> None:
    """Training split MUST enforce both train_start_utc lower bound and train_end_utc upper bound."""
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)
    t = aligned_p056.times_sec
    m_train = (t >= splits.train_start_utc) & (t <= splits.train_end_utc)
    m_holdout = (t >= splits.drought_start_utc) & (t <= splits.rebound_end_utc)

    # Guard rejects timestamps earlier than train_start_utc
    pre_start_ts = float(pd.Timestamp("2014-06-01T00:00:00Z").timestamp())
    t_train_early = np.insert(t[m_train], 0, pre_start_ts)
    with pytest.raises(LeakageError, match="precedes train_start_utc"):
        assert_no_temporal_leakage(
            t_train_early,
            t[m_holdout],
            splits.train_end_utc,
            train_start_utc=splits.train_start_utc,
        )

    # evaluate_models_on_station excludes epochs earlier than a shifted train_start_utc
    shifted_start = float(pd.Timestamp("2019-01-01T00:00:00Z").timestamp())
    shifted_splits = TemporalSplitBounds(
        train_start_utc=shifted_start,
        train_end_utc=splits.train_end_utc,
        drought_start_utc=splits.drought_start_utc,
        drought_end_utc=splits.drought_end_utc,
        rebound_start_utc=splits.rebound_start_utc,
        rebound_end_utc=splits.rebound_end_utc,
    )
    expected_n_train = int(
        np.sum((t >= shifted_start) & (t <= splits.train_end_utc))
    )
    assert expected_n_train < int(np.sum(m_train))

    metrics, preds, eval_mask = evaluate_models_on_station(
        aligned=aligned_p056,
        splits=shifted_splits,
        models={"B1bMLWithTimeAndCumHead": B1bMLWithTimeAndCumHead()},
    )
    assert metrics["B1bMLWithTimeAndCumHead"]["n_train"] == expected_n_train
    assert float(np.min(aligned_p056.times_sec[eval_mask])) >= shifted_start
    assert float(np.min(preds["B1bMLWithTimeAndCumHead"].times_sec)) >= shifted_start


def test_align_well_and_gnss_propagates_provenance_value_error(tule_fixture_df: pd.DataFrame) -> None:
    """align_well_and_gnss must not swallow ValueError raised by align_ungridded_well_gnss."""
    contaminated = tule_fixture_df.copy()
    contaminated.loc[contaminated.index[0], "provenance_class"] = "PHYSICS_SIMULATED"
    with pytest.raises(ValueError, match="PHYSICS_SIMULATED"):
        align_well_and_gnss(
            df=contaminated,
            well_station="355933119062001",
            gnss_station="P056",
        )


def test_counterfactual_recharge_diagnostic_schema(aligned_p056) -> None:
    """Counterfactual +50 m recharge diagnostic reports all required numeric and bool keys."""
    splits = load_temporal_splits("tule_5_022_13", repo_root=REPO_ROOT)

    class _DummyPlasticModel:
        def __init__(self) -> None:
            self.params_ = type("P", (), {"creep_rate_m_per_s": 0.0})()

        def fit(self, times_sec, h_well_m, u_z_obs_m, sigma_u_m=None):
            return self

        def predict(self, times_sec, h_well_m):
            # Simple monotonic plastic drawdown proxy: only compacts when h < h[0]
            dd = np.maximum(0.0, h_well_m[0] - h_well_m)
            u_p = -1e-4 * np.cumsum(dd) / max(len(dd), 1)
            return PoroelasticPrediction(
                times_sec=times_sec,
                u_z_total_m=u_p,
                u_z_elastic_m=np.zeros_like(u_p),
                u_z_plastic_m=u_p,
                max_plastic_violation=0.0,
            )

    dummy = _DummyPlasticModel()
    _, preds, eval_mask = evaluate_models_on_station(
        aligned=aligned_p056,
        splits=splits,
        models={"PoroelasticModel": dummy},
    )
    diag = run_counterfactual_recharge_diagnostic(
        fitted_poro=dummy,
        aligned=aligned_p056,
        eval_mask=eval_mask,
        splits=splits,
        baseline_pred=preds["PoroelasticModel"],
        recharge_delta_head_m=50.0,
    )
    for key in (
        "baseline_holdout_plastic_mm",
        "plus50m_holdout_plastic_mm",
        "plastic_arrest_reduction_pct",
        "pure_pde_no_external_creep",
    ):
        assert key in diag
    assert isinstance(diag["pure_pde_no_external_creep"], bool)
    assert diag["pure_pde_no_external_creep"] is True
    assert diag["plastic_arrest_reduction_pct"] > 50.0
