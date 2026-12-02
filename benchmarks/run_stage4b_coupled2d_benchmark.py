#!/usr/bin/env python3
"""Stage 4 Option B Benchmark: Coupled 2D Lateral Groundwater Flow + Multi-Layer Aquitard PDE.

Verifies two groups of executable outside judges (100% offline, zero edits to `physics/`):
  1. Analytical & Conservation Verification (`--mode analytical` or `--mode all`):
       - Exact 2D confined radial Theis (1935) benchmark (`L2 rel err < 3.5%`)
       - Exact 2D leaky radial Hantush-Jacob (1955) benchmark (`L2 rel err < 4.0%`)
       - Multi-layer 2-clay Terzaghi analytical superposition (`max err < 1.0%`, `plastic_viol == 0.0`)
       - Two-way coupled 2D multi-aquifer + multi-layer aquitard mass closure (`< 1e-10`)
         and face-flux antisymmetry (`< 1e-12`)
       - Zero-shot `src/natural_model/physics/*.py` SHA-256 immutability intact
  2. Tri-Basin Lateral Interference & MAR Counterfactual (`--mode interference` or `--mode all`):
       - Runs geography-agnostic `CoupledBasin2DSolver.from_basin_config` across all 3
         configured basins (`tule_5_022_13`, `konya_kcb`, `mexico_cdmx`)
       - Verifies monotonic radial cone-of-depression decay (`1 km > 3 km > 6 km`)
       - Verifies Managed Aquifer Recharge (MAR) buffer arrests `>= 40%` of target-parcel
         irreversible plastic compaction with `max_plastic_violation == 0.0`
       - Verifies heterogeneous bedrock-to-clay lateral margin produces `>= 3.0x` differential
         compaction tilt contrast (`mm/km/yr`) vs. bedrock interior
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_stage4_cdmx_benchmark import verify_physics_unmodified
from natural_model.coupled2d import (
    Aquifer2DGrid,
    AquitardLayerSpec,
    CoupledBasin2DSolver,
    hantush_jacob_analytical_drawdown,
    simulate_multilayer_stack_1d,
    solve_aquifer_2d,
    theis_analytical_drawdown,
)
from natural_model.physics.poroelastic_1d import AquitardParams, terzaghi_analytical_degree
from natural_model.schema import load_basin_config

_SEC_PER_DAY = 86400.0
_SEC_PER_YEAR = 365.25 * _SEC_PER_DAY


def run_analytical_suite() -> dict[str, Any]:
    # 1. Exact 2D Confined Radial Theis (1935) Verification
    nx = ny = 51
    dx = dy = 500.0  # 25.5 km x 25.5 km domain -> far-field rim at 12.75 km (>> 5.88 km 10-day diffusion length)
    T0 = 1.0e-2      # m^2/s
    S0 = 1.0e-3
    Q_pump = 0.20    # m^3/s
    t_end = 10.0 * _SEC_PER_DAY
    times = np.geomspace(0.05 * _SEC_PER_DAY, t_end, 40)
    times = np.concatenate([[0.0], times])

    grid_theis = Aquifer2DGrid(
        nx=nx,
        ny=ny,
        dx_m=dx,
        dy_m=dy,
        transmissivity_m2_per_s=np.full((ny, nx), T0),
        storativity=np.full((ny, nx), S0),
        boundary_type="dirichlet",
        dirichlet_head_m=0.0,
    )
    src = np.zeros((ny, nx), dtype=np.float64)
    c = nx // 2
    src[c, c] = -Q_pump
    res_theis = solve_aquifer_2d(grid_theis, times, h_init_m=0.0, source_m3_per_s=src)

    # Compare numerical drawdown vs exact Theis W(u) along east radial transect r in [1.5 km, 6.0 km]
    # (far enough from single-cell well singularity dx=500m and Dirichlet rim r=10.25km)
    offsets = np.arange(3, 13)  # 1.5 km .. 6.0 km
    r_m = offsets * dx
    s_num_theis = -res_theis.head_m[-1, c, c + offsets]
    s_ana_theis = theis_analytical_drawdown(r_m, t_end, Q_pump, T0, S0)
    theis_rel_l2 = float(np.linalg.norm(s_num_theis - s_ana_theis) / np.linalg.norm(s_ana_theis))

    # 2. Exact 2D Leaky Radial Hantush-Jacob (1955) Verification
    leakance = 2.0e-9  # 1/s -> B = sqrt(T0 / L) = 2236 m
    B_m = float(np.sqrt(T0 / leakance))
    res_hj = solve_aquifer_2d(
        grid_theis,
        times,
        h_init_m=0.0,
        source_m3_per_s=src,
        leakance_per_s=leakance,
        h_leak_ref_m=0.0,
    )
    s_num_hj = -res_hj.head_m[-1, c, c + offsets]
    s_ana_hj = hantush_jacob_analytical_drawdown(r_m, t_end, Q_pump, T0, S0, B_m)
    hj_rel_l2 = float(np.linalg.norm(s_num_hj - s_ana_hj) / np.linalg.norm(s_ana_hj))

    # 3. Multi-Layer 2-Clay Terzaghi Analytical Superposition + Elastoplastic Irreversibility
    p1 = AquitardParams(thickness_m=12.0, Kv_m_per_s=2.0e-9, S_ske_m_inv=1.0e-4, S_skv_m_inv=1.0e-3, S_sw_m_inv=0.0)
    p2 = AquitardParams(thickness_m=24.0, Kv_m_per_s=1.0e-9, S_ske_m_inv=8.0e-5, S_skv_m_inv=8.0e-4, S_sw_m_inv=0.0)
    layers = [
        AquitardLayerSpec("upper_clay", p1, upper_aquifer_idx=0, lower_aquifer_idx=1),
        AquitardLayerSpec("lower_clay", p2, upper_aquifer_idx=1, lower_aquifer_idx=2),
    ]
    tau_max = max(p1.tau_c_elastic_sec, p2.tau_c_elastic_sec)
    t_ml = np.linspace(0.0, 1.5 * tau_max, 241)
    dh = -10.0
    aq_heads = np.full((3, t_ml.size), dh, dtype=np.float64)
    ml_res = simulate_multilayer_stack_1d(
        layers=layers,
        times_sec=t_ml,
        aquifer_heads_m=aq_heads,
        h_init_aquifers_m=np.zeros(3),
        h_pre_init_layers_m=[-50.0, -50.0],
        nz_per_layer=51,
        include_overburden_coupling=False,
    )
    u1_inf = -p1.S_ske_m_inv * p1.thickness_m * (-dh)
    u2_inf = -p2.S_ske_m_inv * p2.thickness_m * (-dh)
    u_tot_inf = u1_inf + u2_inf
    ml_max_err = 0.0
    for idx in (20, 60, 120, 180, 240):
        u_exact = u1_inf * terzaghi_analytical_degree(t_ml[idx] / p1.tau_c_elastic_sec) + u2_inf * terzaghi_analytical_degree(
            t_ml[idx] / p2.tau_c_elastic_sec
        )
        ml_max_err = max(ml_max_err, abs(ml_res.u_z_total_m[idx] - u_exact) / abs(u_tot_inf))

    # Cyclic virgin drawdown + full rebound test for 2-layer plastic irreversibility
    t_cyc = np.linspace(0.0, 2.0 * _SEC_PER_YEAR, 121)
    h_cyc = -15.0 * np.sin(np.pi * t_cyc / (2.0 * _SEC_PER_YEAR))
    aq_cyc = np.vstack([0.3 * h_cyc, h_cyc, 1.2 * h_cyc])
    ml_cyc = simulate_multilayer_stack_1d(layers=layers, times_sec=t_cyc, aquifer_heads_m=aq_cyc, nz_per_layer=31)

    # 4. Two-Way Coupled 2D Multi-Aquifer + Multi-Layer Conservation Check
    tule_cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")
    solver = CoupledBasin2DSolver.from_basin_config(tule_cfg, nx=21, ny=21, domain_km=20.0)
    t_2d = np.linspace(0.0, 3.0 * _SEC_PER_YEAR, 19)
    q_l = np.zeros((21, 21), dtype=np.float64)
    q_l[10, 10] = -0.35
    coupled_res = solver.run_coupled(times_sec=t_2d, q_lower_m3_per_s=q_l, n_picard=10)

    return {
        "theis_2d": {
            "rel_l2_error": round(theis_rel_l2, 5),
            "target_max": 0.035,
            "mass_residual": float(res_theis.max_relative_mass_residual),
            "antisymmetry_error": float(res_theis.max_antisymmetry_error),
            "pass": theis_rel_l2 < 0.035 and res_theis.max_relative_mass_residual < 1e-10,
        },
        "hantush_jacob_2d": {
            "leakage_factor_B_m": round(B_m, 1),
            "rel_l2_error": round(hj_rel_l2, 5),
            "target_max": 0.040,
            "mass_residual": float(res_hj.max_relative_mass_residual),
            "antisymmetry_error": float(res_hj.max_antisymmetry_error),
            "pass": hj_rel_l2 < 0.040 and res_hj.max_relative_mass_residual < 1e-10,
        },
        "multilayer_terzaghi": {
            "max_normalized_error": round(ml_max_err, 5),
            "target_max": 0.01,
            "cyclic_max_plastic_violation": float(ml_cyc.max_plastic_rebound_violation),
            "cyclic_final_plastic_mm": round(float(ml_cyc.u_z_plastic_m[-1] * 1000.0), 3),
            "pass": bool(ml_max_err < 0.01 and ml_cyc.max_plastic_rebound_violation == 0.0 and float(ml_cyc.u_z_plastic_m[-1]) < 0.0),
        },
        "coupled_2d_mass_closure": {
            "max_relative_mass_residual": float(coupled_res.max_relative_mass_residual),
            "max_antisymmetry_error": float(coupled_res.max_antisymmetry_error),
            "picard_coupling_residual": float(coupled_res.picard_coupling_residual),
            "n_picard_iterations": int(coupled_res.n_picard_iterations),
            "max_plastic_violation": float(coupled_res.max_plastic_rebound_violation),
            "max_h_upper_m": float(np.max(coupled_res.h_upper_m)),
            "min_h_upper_m": float(np.min(coupled_res.h_upper_m)),
            "max_h_lower_m": float(np.max(coupled_res.h_lower_m)),
            "min_h_lower_m": float(np.min(coupled_res.h_lower_m)),
            "pass": bool(
                coupled_res.max_relative_mass_residual < 1e-10
                and coupled_res.max_antisymmetry_error < 1e-12
                and coupled_res.picard_coupling_residual < 1e-8
                and coupled_res.max_plastic_rebound_violation == 0.0
                and float(np.max(coupled_res.h_upper_m)) <= 1e-12
                and float(np.max(coupled_res.h_lower_m)) <= 1e-12
                and float(np.min(coupled_res.h_upper_m)) < 0.0
                and float(np.min(coupled_res.h_lower_m)) < -1.0
            ),
        },
    }


def run_tri_basin_interference_suite() -> dict[str, Any]:
    cfg_dir = REPO_ROOT / "configs/basins"
    per_basin: dict[str, Any] = {}
    all_monotonic = True
    all_mar_ok = True
    all_mass_ok = True
    all_plastic_ok = True

    for cfg_path in sorted(cfg_dir.glob("*.json")):
        cfg = load_basin_config(cfg_path)
        solver = CoupledBasin2DSolver.from_basin_config(cfg, nx=21, ny=21, domain_km=20.0)
        res = solver.simulate_neighbor_pumping_interference(
            neighbor_pump_m3_per_s=0.35,
            mar_recharge_m3_per_s=0.25,
            horizon_years=3.0,
            n_steps=18,
            distances_km=(1.0, 3.0, 6.0),
            target_distance_km=3.0,
        )
        dd = res.drawdown_by_distance_m
        pl = res.plastic_compaction_by_distance_mm
        mono = (dd[1.0] > dd[3.0] > dd[6.0] > 0.0) and (pl[1.0] > pl[3.0] > pl[6.0] > 0.0)
        mar_ok = res.mar_plastic_arrest_pct >= 40.0
        mass_ok = res.max_relative_mass_residual < 1e-10 and res.max_antisymmetry_error < 1e-12
        plas_ok = res.max_plastic_rebound_violation == 0.0

        all_monotonic = all_monotonic and mono
        all_mar_ok = all_mar_ok and mar_ok
        all_mass_ok = all_mass_ok and mass_ok
        all_plastic_ok = all_plastic_ok and plas_ok

        rec = dataclasses.asdict(res)
        rec["monotonic_decay_ok"] = mono
        rec["mar_arrest_ok"] = mar_ok
        per_basin[cfg.basin_id] = rec

    # Heterogeneous bedrock-to-clay lateral contact tilt contrast on mexico_cdmx config
    cdmx_cfg = load_basin_config(cfg_dir / "mexico_cdmx.json")
    het_solver = CoupledBasin2DSolver.from_basin_config(
        cdmx_cfg, nx=21, ny=21, domain_km=20.0, heterogeneous_margin=True
    )
    t_het = np.linspace(0.0, 3.0 * _SEC_PER_YEAR, 19)
    q_het = np.zeros((21, 21), dtype=np.float64)
    # Pump in the lacustrine clay fill east of the x_frac=0.35..0.45 bedrock contact
    q_het[10, 12] = -0.35
    het_res = het_solver.run_coupled(times_sec=t_het, q_lower_m3_per_s=q_het, n_picard=10)
    # Compare tilt gradient along the bedrock/clay transition margin (cols 7..10) vs bedrock interior (cols 1..4)
    margin_tilt = float(np.mean(het_res.tilt_gradient_mm_per_km_yr[8:13, 7:11]))
    bedrock_tilt = float(np.mean(het_res.tilt_gradient_mm_per_km_yr[8:13, 1:5]))
    tilt_contrast = float(margin_tilt / max(1e-6, bedrock_tilt))
    tilt_ok = bool(
        tilt_contrast >= 3.0
        and het_res.max_relative_mass_residual < 1e-10
        and het_res.picard_coupling_residual < 1e-8
        and het_res.max_plastic_rebound_violation == 0.0
        and float(np.max(het_res.h_upper_m)) <= 1e-12
        and float(np.max(het_res.h_lower_m)) <= 1e-12
    )

    return {
        "basins": per_basin,
        "heterogeneous_margin_tilt": {
            "basin_id": cdmx_cfg.basin_id,
            "margin_tilt_mm_per_km_yr": round(margin_tilt, 3),
            "bedrock_tilt_mm_per_km_yr": round(bedrock_tilt, 3),
            "contrast_ratio": round(tilt_contrast, 2),
            "target_min": 3.0,
            "mass_residual": float(het_res.max_relative_mass_residual),
            "max_plastic_violation": float(het_res.max_plastic_rebound_violation),
            "pass": tilt_ok,
        },
        "gates": {
            "all_basins_monotonic_decay_ok": all_monotonic,
            "all_basins_mar_arrest_ok": all_mar_ok,
            "all_basins_mass_closure_ok": all_mass_ok,
            "all_basins_plastic_irreversible_ok": all_plastic_ok,
            "heterogeneous_margin_tilt_ok": tilt_ok,
        },
    }


def run_stage4b_coupled2d_benchmark(
    repo_root: Path = REPO_ROOT,
    out_json: Path | None = None,
) -> dict[str, Any]:
    phys_ok, phys_hashes = verify_physics_unmodified(repo_root)
    analytical = run_analytical_suite()
    interference = run_tri_basin_interference_suite()

    gates = {
        "zero_shot_physics_intact": phys_ok,
        "theis_analytical_ok": analytical["theis_2d"]["pass"],
        "hantush_leaky_ok": analytical["hantush_jacob_2d"]["pass"],
        "multilayer_terzaghi_ok": analytical["multilayer_terzaghi"]["pass"],
        "coupled2d_mass_closure_ok": analytical["coupled_2d_mass_closure"]["pass"],
        **interference["gates"],
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zero_shot_physics_sha256_intact": phys_ok,
        "physics_hashes": phys_hashes,
        "analytical_suite": analytical,
        "tri_basin_interference": interference,
        "gates": gates,
        "overall_pass": all(gates.values()),
    }
    target = out_json or (repo_root / "benchmarks/stage4b_coupled2d_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Option B: Coupled 2D Lateral Flow + Multi-Layer Aquitard Benchmark.")
    parser.add_argument("--mode", choices=["all", "analytical", "interference"], default="all")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/stage4b_coupled2d_results.json")
    args = parser.parse_args(argv)

    if args.mode == "analytical":
        phys_ok, _ = verify_physics_unmodified(REPO_ROOT)
        ana = run_analytical_suite()
        g = {
            "zero_shot_physics_intact": phys_ok,
            "theis_analytical_ok": ana["theis_2d"]["pass"],
            "hantush_leaky_ok": ana["hantush_jacob_2d"]["pass"],
            "multilayer_terzaghi_ok": ana["multilayer_terzaghi"]["pass"],
            "coupled2d_mass_closure_ok": ana["coupled_2d_mass_closure"]["pass"],
        }
        inf: dict[str, Any] = {}
        rep = {"gates": g, "analytical_suite": ana, "tri_basin_interference": inf, "overall_pass": all(g.values())}
    elif args.mode == "interference":
        inf = run_tri_basin_interference_suite()
        g = dict(inf["gates"])
        ana = {}
        rep = {"gates": g, "analytical_suite": ana, "tri_basin_interference": inf, "overall_pass": all(g.values())}
    else:
        rep = run_stage4b_coupled2d_benchmark(REPO_ROOT, out_json=args.out_json)
        g = rep["gates"]
        ana = rep["analytical_suite"]
        inf = rep["tri_basin_interference"]

    if args.mode in ("all", "analytical"):
        c2d = ana["coupled_2d_mass_closure"]
        print("=== Stage 4 Option B: Coupled 2D Analytical & Conservation Suite ===")
        print(f"  2D Theis W(u) L2 error: {ana['theis_2d']['rel_l2_error']*100:.2f}% (< 3.5%) | mass_res={ana['theis_2d']['mass_residual']:.2e}")
        print(f"  2D Hantush-Jacob W(u,r/B) L2 error: {ana['hantush_jacob_2d']['rel_l2_error']*100:.2f}% (< 4.0%) | B={ana['hantush_jacob_2d']['leakage_factor_B_m']:.0f} m")
        print(f"  2-Layer Terzaghi max err: {ana['multilayer_terzaghi']['max_normalized_error']*100:.3f}% (< 1.0%) | cyclic_viol={ana['multilayer_terzaghi']['cyclic_max_plastic_violation']}")
        print(
            f"  2-Way Coupled 2D 3-Reservoir Closure: rel_res={c2d['max_relative_mass_residual']:.2e} "
            f"| sym={c2d['max_antisymmetry_error']:.2e} "
            f"| fp_res={c2d['picard_coupling_residual']:.2e} "
            f"| h_u=[{c2d['min_h_upper_m']:.3f}, {c2d['max_h_upper_m']:.2e}] m "
            f"| h_l=[{c2d['min_h_lower_m']:.2f}, {c2d['max_h_lower_m']:.2e}] m "
            f"| viol={c2d['max_plastic_violation']}"
        )

    if args.mode in ("all", "interference"):
        print("=== Stage 4 Option B: Tri-Basin Lateral Pumping Interference & MAR Buffer ===")
        for bid, b in inf["basins"].items():
            dd = b["drawdown_by_distance_m"]
            pl = b["plastic_compaction_by_distance_mm"]
            print(
                f"  [{bid}] dd(1/3/6km)={dd[1.0]:.2f}/{dd[3.0]:.2f}/{dd[6.0]:.2f} m | "
                f"plastic(1/3/6km)={pl[1.0]:.1f}/{pl[3.0]:.1f}/{pl[6.0]:.1f} mm | "
                f"MAR arrest={b['mar_plastic_arrest_pct']:.1f}% | viol={b['max_plastic_rebound_violation']}"
            )
        hm = inf["heterogeneous_margin_tilt"]
        print(
            f"  Heterogeneous Bedrock/Clay Tilt Contrast ({hm['basin_id']}): "
            f"margin={hm['margin_tilt_mm_per_km_yr']:.2f} vs bedrock={hm['bedrock_tilt_mm_per_km_yr']:.2f} mm/km/yr "
            f"({hm['contrast_ratio']:.2f}x >= 3.0x)"
        )

    tokens: list[str] = []
    if args.mode in ("all", "analytical"):
        if g["theis_analytical_ok"]:
            tokens.append("THEIS_ANALYTICAL_OK")
        if g["hantush_leaky_ok"]:
            tokens.append("HANTUSH_LEAKY_OK")
        if g["multilayer_terzaghi_ok"]:
            tokens.append("MULTILAYER_TERZAGHI_OK")
        if g["coupled2d_mass_closure_ok"]:
            tokens.append("COUPLED2D_MASS_CLOSURE_OK")
        if g["zero_shot_physics_intact"]:
            tokens.append("ZERO_SHOT_PHYSICS_INTACT")
        ana_ok = all(
            g[k]
            for k in (
                "theis_analytical_ok",
                "hantush_leaky_ok",
                "multilayer_terzaghi_ok",
                "coupled2d_mass_closure_ok",
                "zero_shot_physics_intact",
            )
        )
        if args.mode == "analytical":
            if ana_ok:
                tokens.append("STAGE4B_ANALYTICAL_PASS")
                print(" ".join(tokens))
                return 0
            print(f"STAGE4B_ANALYTICAL_FAIL gates={g}")
            return 1

    if args.mode in ("all", "interference"):
        if g["all_basins_monotonic_decay_ok"]:
            tokens.append("TRI_BASIN_LATERAL_DECAY_OK")
        if g["all_basins_mar_arrest_ok"]:
            tokens.append("TRI_BASIN_MAR_ARREST_OK")
        if g["heterogeneous_margin_tilt_ok"]:
            tokens.append("HETEROGENEOUS_TILT_CONTRAST_OK")
        if g["all_basins_mass_closure_ok"] and g["all_basins_plastic_irreversible_ok"]:
            tokens.append("TRI_BASIN_CONSERVATION_OK")
        inf_ok = all(inf["gates"].values())
        if args.mode == "interference":
            if inf_ok:
                tokens.append("STAGE4B_INTERFERENCE_PASS")
                print(" ".join(tokens))
                return 0
            print(f"STAGE4B_INTERFERENCE_FAIL gates={inf['gates']}")
            return 1

    if rep["overall_pass"]:
        tokens.extend(["STAGE4B_ANALYTICAL_PASS", "STAGE4B_INTERFERENCE_PASS", "STAGE4B_COUPLED2D_PASS"])
        print(" ".join(tokens))
        return 0
    print(f"STAGE4B_COUPLED2D_FAIL gates={g}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
