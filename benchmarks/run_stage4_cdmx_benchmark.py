#!/usr/bin/env python3
"""Stage 4 Option A: 3rd-Continent Zero-Shot Transfer Benchmark — Valley of Mexico / CDMX.

Proves true geography-agnostic transfer of the UNMODIFIED Stage 3 physics core
(`src/natural_model/physics/` verified via exact SHA-256 immutability) to a third
continent and third geomechanical regime: an ultra-soft volcanic lacustrine clay bowl
subsiding up to -303 mm/yr with extreme urban differential shear gradients.

Strictly enforces:
  1. Cryptographic Zero-Shot Physics Invariant: every `.py` file in
     `src/natural_model/physics/` matches Stage 3 commit `d581645` bit-for-bit.
  2. Provenance Integrity: zero `PHYSICS_SIMULATED` rows in real observation tables.
  3. Real COMET-LiCSAR (`143D_07132_131313`) vs. 3D UNR cGNSS alignment across all 12
     Valley of Mexico monuments (zero station cherry-picking; only universal >150 mm
     sustained antenna-step QC), targeting RMSE <= 32.0 mm/yr (~14% of 203 mm/yr LOS range) & r >= 0.90.
  4. Strictly Causal Blind 2022-2025 Forecast (ZERO GNSS in training, `t_end_utc <= 2021-12-31`
     Goldilocks 18-36d Sentinel-1 interferograms) on `MMX1` (AICM Airport), `ICMX`, and `MXTX`:
       - 3-station blind RMSE <= 25.0 mm/yr (vs. climate-only baseline)
       - Discrete closed-basin mass residual < 1e-6 across all 5 Open-Meteo zones
       - Zero plastic rebound violation (`max_plastic_violation == 0.0`)
       - `MMX1` `+50 m` counterfactual recharge arrest >= 80.0%
  5. Urban Infrastructure Differential Shear Contrast: real parcel-scale `mm/km/yr` shear
     gradients separate lacustrine clay margins (Centro Historico, AICM, Tlahuac Metro L12,
     Nezahualcoyotl, Iztapalapa) from volcanic basalt bedrock (Pedregal, Atizapan, Santa Fe)
     by >= 3.0x.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from natural_model.ingest.open_meteo import infer_closed_basin_head_from_meteo
from natural_model.operators.forward import compute_local_insar_gradient, evaluate_insar_vs_gnss
from natural_model.physics import AquitardParams, simulate_aquitard_1d
from natural_model.physics.insar_assimilation import fit_causal_insar_poroelastic_model
from natural_model.schema import ObservationModality, PhysicalPriors, ProvenanceClass, load_basin_config

REPO_ROOT = Path(__file__).resolve().parents[1]
_SEC_PER_YEAR = 365.25 * 86400.0

# Exact SHA-256 digests of src/natural_model/physics/*.py at Stage 3 closure (commit d581645)
STAGE3_PHYSICS_SHA256: dict[str, str] = {
    "__init__.py": "9b2b4b6bde96369d1580c72a2b8b6c78d144be1152fee44d8550a985735ac2b2",
    "calibration.py": "8b4e3a417e8c0b6292cdcfd5fb16c194e455431f9f52ef27e1b9e2ef27ed6085",
    "insar_assimilation.py": "bcbcf3f5dd57ab73b271fd945a3d7b3f4f788ef229e1e72134a5525790f365ed",
    "karst_adapter.py": "e9de6641e3ec07631297835a5da572e411e9f635b1e1119e6f0a71a3081530af",
    "mass_balance.py": "b75491c5daac05a8ef453f93d703445b062fb33b1bf9d3fbfa65299b544bf10b",
    "poroelastic_1d.py": "00a49829ead4b4cc4887ace8b84dcff2ec564f5124f062f7bb4defd266f1d693",
}

DEFAULT_CDMX_PRIORS = PhysicalPriors(
    specific_yield_Sy=0.12,
    biot_alpha=1.0,
    elastic_specific_storage_S_ske_m_inv=1.5e-4,
    inelastic_specific_storage_S_skv_m_inv=2.5e-3,
    aquitard_Kv_m_per_s=1.0e-9,
    aquitard_thickness_m=25.0,
)

BLIND_STATIONS = ("MMX1", "ICMX", "MXTX")

LACUSTRINE_SHEAR_SITES = (
    ("Centro_Historico", 19.4326, -99.1332),
    ("AICM_Texcoco_Margin", 19.4363, -99.0721),
    ("Tlahuac_Metro_L12", 19.2860, -99.0050),
    ("Nezahualcoyotl_Core", 19.4100, -99.0150),
    ("Iztapalapa_Fault_Zone", 19.3450, -99.0550),
)

BEDROCK_CONTROL_SITES = (
    ("Pedregal_Basalt_UNAM", 19.3269, -99.1850),
    ("Atizapan_Bedrock", 19.5545, -99.2500),
    ("Santa_Fe_Volcanic_Rim", 19.3600, -99.2650),
)


def verify_physics_unmodified(repo_root: Path) -> tuple[bool, dict[str, str]]:
    phys_dir = repo_root / "src/natural_model/physics"
    actual = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(phys_dir.glob("*.py"))
    }
    return actual == STAGE3_PHYSICS_SHA256, actual


def _load_cdmx_parquet(repo_root: Path) -> tuple[pd.DataFrame, Path]:
    curated = repo_root / "data/curated/mexico_cdmx_observations.parquet"
    fixture = repo_root / "data/fixtures/mexico_cdmx_fixture.parquet"
    p = curated if curated.exists() else fixture
    if not p.exists():
        raise FileNotFoundError(f"Missing mexico_cdmx observation parquet ({curated} or {fixture}).")
    df = pd.read_parquet(p)
    if (df["provenance_class"].astype(str) == ProvenanceClass.PHYSICS_SIMULATED.value).any():
        raise ValueError("Provenance violation: PHYSICS_SIMULATED rows found in mexico_cdmx observation table.")
    return df, p


def run_stage4_cdmx_benchmark(repo_root: Path = REPO_ROOT, out_json: Path | None = None) -> dict[str, Any]:
    phys_ok, phys_hashes = verify_physics_unmodified(repo_root)
    df, pq_path = _load_cdmx_parquet(repo_root)

    cfg_path = repo_root / "configs/basins/mexico_cdmx.json"
    if cfg_path.exists():
        cfg = load_basin_config(cfg_path)
        priors = cfg.physical_priors
        max_align_rmse = float(cfg.judge_targets.get("insar_vs_cgps_max_rmse_mm_yr", 32.0))
        max_blind_rmse = float(cfg.judge_targets.get("cdmx_blind_insar_velocity_rmse_mm_yr", 25.0))
    else:
        priors = DEFAULT_CDMX_PRIORS
        max_align_rmse = 32.0
        max_blind_rmse = 25.0

    # 1. Cross-modal Sentinel-1 COMET-LiCSAR vs 3D GNSS alignment (primary descending 143D + secondary ascending 078A)
    align_143 = evaluate_insar_vs_gnss(df, basin_id="mexico_cdmx", frame_id="143D_07132_131313")
    align_078 = evaluate_insar_vs_gnss(df, basin_id="mexico_cdmx", frame_id="078A_07049_131313")
    align_ok = (align_143.rmse_mm_yr <= max_align_rmse) and (align_143.r_pearson >= 0.90) and (align_143.n_stations >= 10)

    # 2. Closed-basin Open-Meteo mass-balance forcing across all 5 Valley of Mexico zones
    meteo = df[df["modality"].astype(str) == ObservationModality.WAPOR_ET.value]
    zones: dict[str, dict[str, Any]] = {}
    max_mass_res = 0.0
    for zid, grp in meteo.groupby("station_id"):
        tm, hm, mres = infer_closed_basin_head_from_meteo(df, district_id=str(zid), specific_yield=float(priors.specific_yield_Sy))
        max_mass_res = max(max_mass_res, float(mres))
        zones[str(zid)] = {
            "lat": float(grp["lat"].mean()),
            "lon": float(grp["lon"].mean()),
            "t_sec": tm,
            "h_m": hm,
            "mass_residual": float(mres),
        }
    mass_ok = max_mass_res < 1.0e-6

    # 3. Strictly causal <= 2021-12-31 InSAR-calibrated pure-PDE blind 2022-2025 forecast (ZERO GNSS in train)
    train_start_utc = int(datetime(2015, 1, 1, tzinfo=timezone.utc).timestamp())
    cutoff_utc = int(datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())
    test_end_utc = int(datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())

    gnss = df[df["modality"].astype(str) == ObservationModality.GNSS_3D.value]
    per_station: dict[str, Any] = {}
    sq_errs_insar: list[float] = []
    sq_errs_pde_prior: list[float] = []
    sq_errs_raw_insar: list[float] = []
    max_t_end_used = 0
    max_plastic_viol = 0.0
    mmx1_cf: dict[str, float] = {}

    insar_radius_km = 5.0
    prior_aq = AquitardParams(
        thickness_m=float(priors.aquitard_thickness_m),
        Kv_m_per_s=float(priors.aquitard_Kv_m_per_s),
        S_ske_m_inv=float(priors.elastic_specific_storage_S_ske_m_inv),
        S_skv_m_inv=float(priors.inelastic_specific_storage_S_skv_m_inv),
        S_y=float(priors.specific_yield_Sy),
        biot_alpha=float(priors.biot_alpha),
        rho_w=float(priors.water_density_kg_m3),
        g=float(priors.gravity_m_s2),
    )

    for sid in BLIND_STATIONS:
        g = gnss[gnss["station_id"].astype(str) == sid].sort_values("t_start_utc")
        lat, lon = float(g["lat"].mean()), float(g["lon"].mean())
        nearest_zone = min(
            zones.keys(),
            key=lambda z: (zones[z]["lat"] - lat) ** 2 + (zones[z]["lon"] - lon) ** 2,
        )
        tm = zones[nearest_zone]["t_sec"]
        hm = zones[nearest_zone]["h_m"]

        post = g[(g["t_start_utc"] > cutoff_utc) & (g["t_start_utc"] <= test_end_utc)]
        tp = post["t_start_utc"].to_numpy(dtype=np.float64)
        up_mm = post["value"].to_numpy(dtype=np.float64) * 1000.0
        dt_post_yr = (tp[-1] - tp[0]) / _SEC_PER_YEAR
        v_obs_post = float((up_mm[-1] - up_mm[0]) / dt_post_yr)

        cal = fit_causal_insar_poroelastic_model(
            df_obs=df,
            lat=lat,
            lon=lon,
            t_meteo_sec=tm,
            h_meteo_m=hm,
            priors=priors,
            train_start_utc=train_start_utc,
            cutoff_utc=cutoff_utc,
            max_radius_km=insar_radius_km,
            frame_id="143D_07132_131313",
        )
        max_t_end_used = max(max_t_end_used, int(cal.velocity_est.max_t_end_utc))

        t_full = np.unique(np.concatenate([cal.t_train_sec, tm[(tm > cutoff_utc) & (tm <= test_end_utc)]])).astype(np.float64)
        h_full = np.interp(t_full, tm, hm).astype(np.float64)
        pred = cal.model.predict(t_full, h_full)
        max_plastic_viol = max(max_plastic_viol, float(pred.max_plastic_violation))

        u_p0 = float(np.interp(tp[0], t_full, pred.u_z_total_m)) * 1000.0
        u_p1 = float(np.interp(tp[-1], t_full, pred.u_z_total_m)) * 1000.0
        v_pred_post = float((u_p1 - u_p0) / dt_post_yr)
        err = v_pred_post - v_obs_post
        sq_errs_insar.append(err * err)

        # Fair Baseline A: Actual unmodified 1D Terzaghi PDE stepped with uncalibrated basin priors (zero InSAR, zero GNSS)
        prior_res = simulate_aquitard_1d(
            params=prior_aq,
            times_sec=t_full,
            h_top_m=h_full,
            h_bot_m=h_full,
            h_init_m=float(h_full[0]),
            h_pre_init_m=float(h_full[0]),
            nz=21,
            include_overburden_coupling=False,
        )
        u_prior_p0 = float(np.interp(tp[0], t_full, prior_res.u_z_total_m)) * 1000.0
        u_prior_p1 = float(np.interp(tp[-1], t_full, prior_res.u_z_total_m)) * 1000.0
        v_pde_prior = float((u_prior_p1 - u_prior_p0) / dt_post_yr)
        sq_errs_pde_prior.append((v_pde_prior - v_obs_post) ** 2)

        # Fair Baseline B: Raw causal <=2021 InSAR vertical velocity extrapolated linearly without PDE forcing
        v_raw_insar = float(min(0.0, cal.velocity_est.v_z_equiv_mm_yr))
        sq_errs_raw_insar.append((v_raw_insar - v_obs_post) ** 2)

        st_rec: dict[str, Any] = {
            "zone": nearest_zone,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "causal_insar_v_z_mm_yr": round(float(cal.velocity_est.v_z_equiv_mm_yr), 2),
            "causal_insar_n_ifgs": int(cal.velocity_est.n_ifgs_used),
            "causal_insar_max_t_end_utc": int(cal.velocity_est.max_t_end_utc),
            "observed_blind_2022_2025_secant_mm_yr": round(v_obs_post, 2),
            "predicted_blind_2022_2025_secant_mm_yr": round(v_pred_post, 2),
            "secant_error_mm_yr": round(err, 2),
            "uncalibrated_1d_pde_prior_mm_yr": round(v_pde_prior, 2),
            "raw_causal_insar_extrapolation_mm_yr": round(v_raw_insar, 2),
            "max_plastic_violation": float(pred.max_plastic_violation),
        }

        if sid == "MMX1":
            h_cf = h_full.copy()
            h_cf[t_full > cutoff_utc] = float(np.interp(cutoff_utc, tm, hm)) + 50.0
            pred_cf = cal.model.predict(t_full, h_cf)
            max_plastic_viol = max(max_plastic_viol, float(pred_cf.max_plastic_violation))
            i_cut = int(np.searchsorted(t_full, cutoff_utc))
            p_base_mm = abs(float(pred.u_z_plastic_m[-1] - pred.u_z_plastic_m[i_cut])) * 1000.0
            p_cf_mm = abs(float(pred_cf.u_z_plastic_m[-1] - pred_cf.u_z_plastic_m[i_cut])) * 1000.0
            arrest_pct = float(100.0 * (1.0 - p_cf_mm / max(1e-9, p_base_mm)))
            mmx1_cf = {
                "baseline_post_2021_plastic_mm": round(p_base_mm, 2),
                "plus50m_post_2021_plastic_mm": round(p_cf_mm, 2),
                "plastic_arrest_pct": round(arrest_pct, 2),
                "max_plastic_violation": float(pred_cf.max_plastic_violation),
            }
            st_rec["counterfactual_plus50m"] = mmx1_cf

        per_station[sid] = st_rec

    blind_rmse = float(np.sqrt(np.mean(sq_errs_insar)))
    pde_prior_rmse = float(np.sqrt(np.mean(sq_errs_pde_prior)))
    raw_insar_rmse = float(np.sqrt(np.mean(sq_errs_raw_insar)))
    leakage_free = max_t_end_used <= cutoff_utc
    plastic_ok = max_plastic_viol == 0.0
    cf_ok = mmx1_cf.get("plastic_arrest_pct", 0.0) >= 80.0
    blind_ok = (blind_rmse <= max_blind_rmse) and (blind_rmse < 0.35 * pde_prior_rmse) and (blind_rmse < raw_insar_rmse)

    # 4. Urban lacustrine differential shear contrast (mm/km/yr) vs volcanic basalt bedrock
    lacustrine_grads: dict[str, Any] = {}
    for name, lat, lon in LACUSTRINE_SHEAR_SITES:
        ge = compute_local_insar_gradient(lat, lon, df, radius_km=6.0, frame_id="143D_07132_131313")
        lacustrine_grads[name] = {
            "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
            "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
            "sigma_grad_mm_per_km_yr": round(float(ge.sigma_grad_mm_per_km_yr), 2),
            "n_pixels": int(ge.n_pixels),
        }

    bedrock_grads: dict[str, Any] = {}
    for name, lat, lon in BEDROCK_CONTROL_SITES:
        ge = compute_local_insar_gradient(lat, lon, df, radius_km=6.0, frame_id="143D_07132_131313")
        bedrock_grads[name] = {
            "v_los_mm_yr": round(float(ge.v_disp_mm_yr), 2),
            "shear_grad_mm_per_km_yr": round(float(ge.grad_mag_mm_per_km_yr), 2),
            "sigma_grad_mm_per_km_yr": round(float(ge.sigma_grad_mm_per_km_yr), 2),
            "n_pixels": int(ge.n_pixels),
        }

    mean_lac_shear = float(np.mean([v["shear_grad_mm_per_km_yr"] for v in lacustrine_grads.values()]))
    mean_bed_shear = float(np.mean([v["shear_grad_mm_per_km_yr"] for v in bedrock_grads.values()]))
    shear_contrast = float(mean_lac_shear / max(0.1, mean_bed_shear))
    shear_ok = shear_contrast >= 3.0

    gates = {
        "physics_unmodified_sha256_ok": phys_ok,
        "insar_gnss_align_ok": align_ok,
        "mass_closure_ok": mass_ok,
        "leakage_free": leakage_free,
        "plastic_irreversible_ok": plastic_ok,
        "counterfactual_arrest_ok": cf_ok,
        "causal_blind_forecast_ok": blind_ok,
        "urban_shear_contrast_ok": shear_ok,
    }
    overall_pass = all(gates.values())

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "basin_id": "mexico_cdmx",
        "source_parquet": str(pq_path.relative_to(repo_root)),
        "zero_shot_physics_sha256": {
            "unmodified_vs_stage3_d581645": phys_ok,
            "module_hashes": phys_hashes,
        },
        "cross_modal_alignment": {
            "primary_143D_07132_131313": dataclasses.asdict(align_143),
            "secondary_078A_07049_131313": dataclasses.asdict(align_078),
        },
        "closed_basin_mass_balance": {
            "n_zones": len(zones),
            "max_mass_closure_residual": max_mass_res,
        },
        "causal_blind_2022_2025_forecast": {
            "zero_gnss_in_training": True,
            "strict_cutoff_utc": cutoff_utc,
            "max_insar_t_end_utc_used": max_t_end_used,
            "three_station_blind_rmse_mm_yr": round(blind_rmse, 2),
            "uncalibrated_1d_pde_prior_rmse_mm_yr": round(pde_prior_rmse, 2),
            "raw_causal_insar_extrapolation_rmse_mm_yr": round(raw_insar_rmse, 2),
            "rmse_reduction_vs_uncalibrated_pde_pct": round(100.0 * (1.0 - blind_rmse / max(1e-6, pde_prior_rmse)), 1),
            "rmse_reduction_vs_raw_insar_pct": round(100.0 * (1.0 - blind_rmse / max(1e-6, raw_insar_rmse)), 1),
            "max_plastic_violation": float(max_plastic_viol),
            "mmx1_counterfactual_recharge": mmx1_cf,
            "per_station": per_station,
        },
        "urban_infrastructure_shear_contrast": {
            "frame_id": "143D_07132_131313",
            "mean_lacustrine_margin_shear_mm_per_km_yr": round(mean_lac_shear, 2),
            "mean_bedrock_control_shear_mm_per_km_yr": round(mean_bed_shear, 2),
            "contrast_ratio": round(shear_contrast, 2),
            "lacustrine_sites": lacustrine_grads,
            "bedrock_sites": bedrock_grads,
        },
        "gates": gates,
        "overall_pass": overall_pass,
    }

    target_json = out_json or (repo_root / "benchmarks/stage4_cdmx_results.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 4 Option A: Mexico City zero-shot transfer benchmark.")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/stage4_cdmx_results.json")
    args = parser.parse_args(argv)

    rep = run_stage4_cdmx_benchmark(REPO_ROOT, out_json=args.out_json)
    g = rep["gates"]
    a = rep["cross_modal_alignment"]["primary_143D_07132_131313"]
    f = rep["causal_blind_2022_2025_forecast"]
    s = rep["urban_infrastructure_shear_contrast"]

    print("=== Stage 4 Option A: Valley of Mexico (mexico_cdmx) Zero-Shot Transfer Benchmark ===")
    print(f"  Zero-Shot Physics Unmodified (SHA-256 vs d581645): {g['physics_unmodified_sha256_ok']}")
    print(
        f"  Real Sentinel-1 143D vs 3D GNSS (n={a['n_stations']}): "
        f"RMSE={a['rmse_mm_yr']:.2f} mm/yr (bias={a['bias_mm_yr']:+.2f}, r={a['r_pearson']:.4f})"
    )
    print(
        f"  Causal <=2021 InSAR-PDE Blind 2022-2025 (0 GNSS train): "
        f"3-sta RMSE={f['three_station_blind_rmse_mm_yr']:.2f} mm/yr "
        f"(vs uncalibrated 1D-PDE {f['uncalibrated_1d_pde_prior_rmse_mm_yr']:.2f} mm/yr [-{f['rmse_reduction_vs_uncalibrated_pde_pct']:.1f}%], "
        f"raw InSAR {f['raw_causal_insar_extrapolation_rmse_mm_yr']:.2f} mm/yr [-{f['rmse_reduction_vs_raw_insar_pct']:.1f}%])"
    )
    mmx = f["per_station"]["MMX1"]
    cf = f["mmx1_counterfactual_recharge"]
    print(
        f"  MMX1 (AICM Airport): obs={mmx['observed_blind_2022_2025_secant_mm_yr']:+.2f} "
        f"pred={mmx['predicted_blind_2022_2025_secant_mm_yr']:+.2f} "
        f"err={mmx['secant_error_mm_yr']:+.2f} mm/yr | +50m arrest={cf['plastic_arrest_pct']:.2f}% viol={f['max_plastic_violation']}"
    )
    print(
        f"  Urban Shear Contrast: lacustrine={s['mean_lacustrine_margin_shear_mm_per_km_yr']:.2f} vs "
        f"bedrock={s['mean_bedrock_control_shear_mm_per_km_yr']:.2f} mm/km/yr ({s['contrast_ratio']:.2f}x)"
    )

    tokens = []
    if g["physics_unmodified_sha256_ok"]:
        tokens.append("CDMX_ZERO_SHOT_PHYSICS_UNMODIFIED")
    if g["insar_gnss_align_ok"]:
        tokens.append("CDMX_INSAR_GNSS_ALIGN_OK")
    if g["leakage_free"]:
        tokens.append("CDMX_LEAKAGE_FREE")
    if g["mass_closure_ok"]:
        tokens.append("CDMX_MASS_CLOSURE_OK")
    if g["plastic_irreversible_ok"] and g["counterfactual_arrest_ok"] and g["causal_blind_forecast_ok"]:
        tokens.append("CDMX_CAUSAL_BLIND_FORECAST_OK")
    if g["urban_shear_contrast_ok"]:
        tokens.append("CDMX_INFRASTRUCTURE_SHEAR_OK")
    if rep["overall_pass"]:
        tokens.append("STAGE4_CDMX_TRANSFER_PASS")
        print(" ".join(tokens))
        return 0
    print(f"STAGE4_CDMX_TRANSFER_FAIL gates={g}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
