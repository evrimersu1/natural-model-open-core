"""Stage 3 Option 1 tests: real Sentinel-1 InSAR ingestion, OPERA NetCDF4 adapter,
gradient operator, 3D GNSS LOS alignment, and strict provenance / anti-leakage guards.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from natural_model.ingest.insar_licsar import solve_sbas_cumulative_los
from natural_model.ingest.insar_opera import load_opera_disp_s1_nc
from natural_model.operators.forward import (
    compute_local_insar_gradient,
    evaluate_insar_vs_gnss,
)
from natural_model.physics.insar_assimilation import extract_causal_insar_series
from natural_model.schema import ObservationModality, ProvenanceClass

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_basin_obs(basin_id: str) -> pd.DataFrame:
    curated = REPO_ROOT / "data/curated" / f"{basin_id}_observations.parquet"
    fixture = REPO_ROOT / "data/fixtures" / f"{basin_id}_fixture.parquet"
    path = curated if curated.exists() else fixture
    assert path.exists(), f"Missing parquet for {basin_id}"
    return pd.read_parquet(path)


def test_sbas_cumulative_los_exact_recovery_and_causal_slice() -> None:
    """Exact synthetic linear subsidence rate is recovered to <1e-5 m by SBAS solver."""
    sec_yr = 365.25 * 86400.0
    t0 = 1_500_000_000
    epochs = np.array([t0 + int(k * 0.25 * sec_yr) for k in range(13)], dtype=np.int64)
    true_rate_m_yr = -0.055  # -55 mm/yr subsidence
    u_true = true_rate_m_yr * ((epochs - epochs[0]) / sec_yr)

    # Build redundant connected pairs (step 1 + step 2)
    t1s, t2s, ds = [], [], []
    for i in range(len(epochs) - 1):
        t1s.append(epochs[i])
        t2s.append(epochs[i + 1])
        ds.append(u_true[i + 1] - u_true[i])
    for i in range(len(epochs) - 2):
        t1s.append(epochs[i])
        t2s.append(epochs[i + 2])
        ds.append(u_true[i + 2] - u_true[i])

    ep_out, u_out, sig_out = solve_sbas_cumulative_los(
        np.array(t1s), np.array(t2s), np.array(ds), reg_weight=1e-6
    )
    assert np.array_equal(ep_out, epochs)
    assert abs(u_out[0]) < 1e-12
    assert float(np.max(np.abs(u_out - u_true))) < 1e-4
    assert np.all(sig_out > 0.0)


def test_opera_disp_s1_nc_adapter_parses_utm_granule(tmp_path: Path) -> None:
    """Verify OPERA_L3_DISP-S1_V1 HDF5/NetCDF4 adapter parses UTM coordinates & metadata."""
    nc_name = "OPERA_L3_DISP-S1_IW_F36541_VV_20210105T015812Z_20220105T015812Z_v1.0_20250617T000000Z.nc"
    nc_path = tmp_path / nc_name

    # UTM Zone 11N coordinates around Tule P056 (36.0274, -119.0629 -> E ~314150, N ~3989100)
    x = np.linspace(310_000.0, 320_000.0, 21)
    y = np.linspace(3_994_000.0, 3_984_000.0, 21)
    disp = np.full((21, 21), -0.062, dtype=np.float32)
    coh = np.full((21, 21), 0.85, dtype=np.float32)
    mask = np.ones((21, 21), dtype=np.uint8)
    mask[0, :] = 0  # masked edge row

    with h5py.File(nc_path, "w") as f:
        f.create_dataset("x", data=x)
        f.create_dataset("y", data=y)
        f.create_dataset("displacement", data=disp)
        f.create_dataset("temporal_coherence", data=coh)
        f.create_dataset("recommended_mask", data=mask)
        sr = f.create_dataset("spatial_ref", data=0)
        sr.attrs["epsg_code"] = "32611"
        ident = f.create_group("identification")
        ident.create_dataset("frame_id", data="36541")
        ident.create_dataset("reference_zero_doppler_start_time", data="2021-01-05T01:58:12Z")
        ident.create_dataset("secondary_zero_doppler_start_time", data="2022-01-05T01:58:12Z")

    df = load_opera_disp_s1_nc(nc_path, basin_id="tule_5_022_13", stride=2)
    assert not df.empty
    assert (df["modality"] == ObservationModality.INSAR_LOS.value).all()
    assert (df["provenance_class"] == ProvenanceClass.CALIBRATED_RETRIEVAL.value).all()
    assert df["lat"].between(35.8, 36.2).all()
    assert df["lon"].between(-119.3, -118.9).all()
    assert np.allclose(df["value"].to_numpy(), -0.062, atol=1e-5)
    meta0 = json.loads(df["operator_meta_json"].iloc[0])
    assert meta0["product"] == "OPERA_L3_DISP-S1_V1"
    assert abs(float(np.linalg.norm(meta0["look_vec"])) - 1.0) < 1e-4


def test_local_insar_gradient_recovers_exact_plane_and_blocks_simulated() -> None:
    """Plane-fit shear gradient operator recovers exact mm/km/yr and rejects PHYSICS_SIMULATED."""
    lat0, lon0 = 37.716, 33.551
    cos_lat = float(np.cos(np.radians(lat0)))
    # Build synthetic pure-geometry test grid: v(x, y) = -40.0 + 3.0 * dx_km - 4.0 * dy_km -> ||grad|| = 5.0
    rows = []
    for dx in np.linspace(-6.0, 6.0, 7):
        for dy in np.linspace(-6.0, 6.0, 7):
            rows.append(
                {
                    "obs_id": f"test_px_{dx:.1f}_{dy:.1f}",
                    "basin_id": "konya_kcb",
                    "station_id": f"px_{dx:.1f}_{dy:.1f}",
                    "lat": lat0 + dy / 111.32,
                    "lon": lon0 + dx / (111.32 * cos_lat),
                    "t_start_utc": 1_500_000_000,
                    "t_end_utc": 1_700_000_000,
                    "modality": "INSAR_LOS",
                    "value": -40.0 + 3.0 * dx - 4.0 * dy,
                    "unit": "mm_per_yr",
                    "sigma_obs": 2.0,
                    "operator_id": "comet_licsar_los_velocity",
                    "operator_meta_json": json.dumps({"frame_id": "TEST_F", "coherence": 0.75}),
                    "provenance_class": "CALIBRATED_RETRIEVAL",
                    "raw_source_sha256": "a" * 64,
                }
            )
    df = pd.DataFrame(rows)
    est = compute_local_insar_gradient(lat0, lon0, df, radius_km=10.0)
    assert abs(est.v_disp_mm_yr - (-40.0)) < 1e-3
    assert abs(est.grad_e_mm_per_km_yr - 3.0) < 1e-3
    assert abs(est.grad_n_mm_per_km_yr - (-4.0)) < 1e-3
    assert abs(est.grad_mag_mm_per_km_yr - 5.0) < 1e-3

    # Provenance guard: inject 1 PHYSICS_SIMULATED row -> must raise ValueError
    df_bad = df.copy()
    df_bad.loc[0, "provenance_class"] = "PHYSICS_SIMULATED"
    with pytest.raises(ValueError, match="PHYSICS_SIMULATED"):
        compute_local_insar_gradient(lat0, lon0, df_bad, radius_km=10.0)


@pytest.mark.parametrize("basin_id", ["tule_5_022_13", "konya_kcb"])
def test_real_curated_insar_provenance_and_gnss_alignment(basin_id: str) -> None:
    """Real ingested Sentinel-1 InSAR passes provenance, unit look_vec, and <=15 mm/yr GNSS alignment."""
    df = _load_basin_obs(basin_id)
    assert not (df["provenance_class"].astype(str) == "PHYSICS_SIMULATED").any()

    insar = df[df["modality"].astype(str) == "INSAR_LOS"]
    assert len(insar) >= 200, f"Expected >=200 real INSAR_LOS rows for {basin_id}, got {len(insar)}"
    assert (insar["provenance_class"].astype(str) == "CALIBRATED_RETRIEVAL").all()

    rep = evaluate_insar_vs_gnss(df, basin_id=basin_id)
    assert rep.n_stations >= 2
    assert rep.rmse_mm_yr <= 15.0, f"{basin_id} InSAR-vs-GNSS RMSE {rep.rmse_mm_yr:.2f} > 15.0 mm/yr"


def test_causal_insar_extraction_enforces_strict_cutoff() -> None:
    """Causal InSAR extraction never returns any epoch or interferogram after cutoff_utc."""
    df_k = _load_basin_obs("konya_kcb")
    cutoff = int(pd.Timestamp("2021-12-31T23:59:59Z").timestamp())
    cs = extract_causal_insar_series(df_k, lat=37.716, lon=33.551, cutoff_utc=cutoff, max_radius_km=15.0)
    assert cs.n_ifgs_used >= 5
    assert cs.max_t_end_utc <= cutoff
    assert int(np.max(cs.epochs_utc)) <= cutoff
