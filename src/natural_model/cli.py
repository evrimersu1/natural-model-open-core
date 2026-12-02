"""Open-Core CLI entrypoint for natural-model validation, curation, and auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from natural_model.ingest import (
    audit_curated_parquet,
    build_curated_parquet_for_basin,
    build_offline_fixtures,
)
from natural_model.operators.forward import evaluate_insar_vs_gnss
from natural_model.physics import AquitardParams, simulate_aquitard_1d, terzaghi_analytical_degree
from natural_model.schema import ObservationModality, ProvenanceClass, load_basin_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def cmd_validate_configs() -> int:
    cfg_dir = REPO_ROOT / "configs/basins"
    files = sorted(cfg_dir.glob("*.json"))
    if not files:
        print("CONFIG_FAIL: No basin configs found")
        return 1
    ids = [load_basin_config(f).basin_id for f in files]
    splits = json.loads((REPO_ROOT / "benchmarks/splits.json").read_text(encoding="utf-8"))
    for bid in ids:
        if bid not in splits.get("basins", {}):
            print(f"CONFIG_FAIL: Basin {bid} missing from benchmarks/splits.json")
            return 1
    print(f"CONFIGS_VALID: {len(ids)} basins ({', '.join(ids)}) aligned with benchmarks/splits.json")
    return 0


def cmd_physics_sanity() -> int:
    p = AquitardParams(thickness_m=20.0, Kv_m_per_s=1e-9, S_ske_m_inv=1e-4, S_skv_m_inv=1e-3, S_sw_m_inv=0.0)
    tau = p.tau_c_elastic_sec
    times = np.linspace(0.0, 1.5 * tau, 301)
    dh = -10.0
    res = simulate_aquitard_1d(
        params=p, times_sec=times, h_top_m=np.full_like(times, dh), h_bot_m=np.full_like(times, dh),
        h_init_m=0.0, h_pre_init_m=-50.0, nz=61, include_overburden_coupling=False,
    )
    u_inf = -p.S_ske_m_inv * p.thickness_m * (-dh)
    max_err = max(abs(res.u_z_total_m[i] / u_inf - terzaghi_analytical_degree(times[i] / tau)) for i in (20, 60, 120, 200, 300))
    if max_err > 0.01 or res.max_plastic_rebound_violation > 0.0:
        print(f"PHYSICS_FAIL: terzaghi_err={max_err:.5f}, plastic_viol={res.max_plastic_rebound_violation}")
        return 1
    print(f"PHYSICS_OK: terzaghi_max_err={max_err:.5f}, plastic_violation=0.0")
    return 0


def _configured_basin_ids() -> list[str]:
    cfg_dir = REPO_ROOT / "configs/basins"
    return sorted(p.stem for p in cfg_dir.glob("*.json")) if cfg_dir.exists() else []


def cmd_build_curated() -> int:
    curated = []
    for bid in _configured_basin_ids():
        if (REPO_ROOT / "data/raw" / bid).exists():
            curated.append(build_curated_parquet_for_basin(REPO_ROOT, bid))
    fixtures = build_offline_fixtures(REPO_ROOT)
    print(json.dumps({"curated": curated, "fixtures": fixtures}, indent=2))
    return 0


def cmd_audit_provenance() -> int:
    curated_dir = REPO_ROOT / "data/curated"
    fix_dir = REPO_ROOT / "data/fixtures"
    total_rows = 0
    for bid in _configured_basin_ids():
        p = curated_dir / f"{bid}_observations.parquet"
        if not p.exists():
            p = fix_dir / f"{bid}_fixture.parquet"
        if not p.exists():
            print(f"PROVENANCE_VIOLATION: Missing parquet for {bid}")
            return 1
        rep = audit_curated_parquet(p)
        if rep["violations"]:
            print(f"PROVENANCE_VIOLATION ({bid}): {rep['violations']}")
            return 1
        total_rows += rep["n_rows"]
    fm = json.loads((fix_dir / "fixtures_manifest.json").read_text(encoding="utf-8"))
    if fm["total_bytes"] >= 5 * 1024 * 1024:
        print(f"PROVENANCE_VIOLATION: Fixtures exceed 5 MB ({fm['total_bytes']})")
        return 1
    print(f"PROVENANCE_OK ZERO_MIXED_CLASSES total_rows={total_rows} fixture_bytes={fm['total_bytes']}")
    return 0


def cmd_audit_insar() -> int:
    import pandas as pd

    curated_dir = REPO_ROOT / "data/curated"
    fix_dir = REPO_ROOT / "data/fixtures"
    fix_manifest = fix_dir / "fixtures_manifest.json"
    if not fix_manifest.exists():
        print("INSAR_AUDIT_FAIL: Missing data/fixtures/fixtures_manifest.json")
        return 1
    fm = json.loads(fix_manifest.read_text(encoding="utf-8"))
    if fm["total_bytes"] >= 5 * 1024 * 1024:
        print(f"INSAR_AUDIT_FAIL: Fixtures exceed 5 MB ({fm['total_bytes']} bytes)")
        return 1

    token_aliases = {
        "tule_5_022_13": "TULE_INSAR_GNSS_ALIGN_OK",
        "konya_kcb": "KONYA_INSAR_GNSS_ALIGN_OK",
    }
    tokens: list[str] = []
    for bid in _configured_basin_ids():
        tok = token_aliases.get(bid, f"{bid.upper()}_INSAR_GNSS_ALIGN_OK")
        cfg = load_basin_config(REPO_ROOT / "configs/basins" / f"{bid}.json")
        max_rmse = float(cfg.judge_targets.get("insar_vs_cgps_max_rmse_mm_yr", 15.0))
        p = curated_dir / f"{bid}_observations.parquet"
        if not p.exists():
            p = fix_dir / f"{bid}_fixture.parquet"
        if not p.exists():
            print(f"INSAR_AUDIT_FAIL: Missing parquet for {bid}")
            return 1
        df = pd.read_parquet(p)
        if (df["provenance_class"].astype(str) == ProvenanceClass.PHYSICS_SIMULATED.value).any():
            print(f"PROVENANCE_VIOLATION: PHYSICS_SIMULATED in {bid}")
            return 1
        insar_df = df[df["modality"].astype(str).isin([ObservationModality.INSAR_LOS.value, ObservationModality.INSAR_VERTICAL.value])]
        if insar_df.empty:
            print(f"INSAR_AUDIT_FAIL: Zero InSAR rows in {bid}")
            return 1
        bad_prov = insar_df[insar_df["provenance_class"].astype(str) != ProvenanceClass.CALIBRATED_RETRIEVAL.value]
        if not bad_prov.empty:
            print(f"PROVENANCE_VIOLATION: InSAR rows in {bid} must be CALIBRATED_RETRIEVAL")
            return 1
        if (insar_df["raw_source_sha256"].astype(str).str.len() < 16).any():
            print(f"PROVENANCE_VIOLATION: Invalid SHA-256 in {bid} InSAR rows")
            return 1

        los_rows = insar_df[insar_df["modality"].astype(str) == ObservationModality.INSAR_LOS.value]
        step = max(1, len(los_rows) // 50)
        for m_str in los_rows["operator_meta_json"].iloc[::step]:
            meta = json.loads(m_str) if isinstance(m_str, str) else dict(m_str)
            lv = meta.get("look_vec")
            if not isinstance(lv, list) or len(lv) != 3 or abs(float(np.linalg.norm(lv)) - 1.0) >= 1e-4:
                print(f"INSAR_AUDIT_FAIL: Non-unit look_vec in {bid}: {lv}")
                return 1

        vel_rows = insar_df[insar_df["unit"].astype(str) == "mm_per_yr"]
        frame_ids = sorted(
            {
                str((json.loads(m) if isinstance(m, str) else m).get("frame_id", "unknown"))
                for m in vel_rows["operator_meta_json"]
            }
        )
        best_rep = None
        for fid in frame_ids:
            try:
                rep = evaluate_insar_vs_gnss(df, basin_id=bid, frame_id=fid)
            except ValueError:
                continue
            if best_rep is None or (rep.n_stations > best_rep.n_stations) or (
                rep.n_stations == best_rep.n_stations and rep.rmse_mm_yr < best_rep.rmse_mm_yr
            ):
                best_rep = rep

        if best_rep is None:
            print(f"INSAR_AUDIT_FAIL: Could not evaluate InSAR-vs-GNSS alignment for {bid}")
            return 1
        if best_rep.rmse_mm_yr > max_rmse:
            print(f"INSAR_AUDIT_FAIL: {bid} RMSE {best_rep.rmse_mm_yr:.2f} > {max_rmse:.1f}")
            return 1
        tokens.append(tok)
    print(f"INSAR_PROVENANCE_OK {' '.join(tokens)} fixture_bytes={fm['total_bytes']} INSAR_AUDIT_PASS")
    return 0


def cmd_coupled2d_sanity() -> int:
    from natural_model.coupled2d import (
        Aquifer2DGrid,
        CoupledBasin2DSolver,
        hantush_jacob_analytical_drawdown,
        solve_aquifer_2d,
        theis_analytical_drawdown,
    )

    nx = ny = 51
    dx = 500.0
    T0, S0, Q = 1.0e-2, 1.0e-3, 0.20
    t_end = 10.0 * 86400.0
    times = np.concatenate([[0.0], np.geomspace(0.05 * 86400.0, t_end, 30)])
    grid = Aquifer2DGrid(nx=nx, ny=ny, dx_m=dx, dy_m=dx, transmissivity_m2_per_s=np.full((ny, nx), T0), storativity=np.full((ny, nx), S0), boundary_type="dirichlet")
    src = np.zeros((ny, nx), dtype=np.float64)
    c = nx // 2
    src[c, c] = -Q
    r_th = solve_aquifer_2d(grid, times, source_m3_per_s=src)
    offs = np.arange(3, 13)
    th_err = float(np.linalg.norm(-r_th.head_m[-1, c, c + offs] - theis_analytical_drawdown(offs * dx, t_end, Q, T0, S0)) / np.linalg.norm(theis_analytical_drawdown(offs * dx, t_end, Q, T0, S0)))
    leak = 2.0e-9
    r_hj = solve_aquifer_2d(grid, times, source_m3_per_s=src, leakance_per_s=leak)
    s_hj_ana = hantush_jacob_analytical_drawdown(offs * dx, t_end, Q, T0, S0, float(np.sqrt(T0 / leak)))
    hj_err = float(np.linalg.norm(-r_hj.head_m[-1, c, c + offs] - s_hj_ana) / np.linalg.norm(s_hj_ana))
    cfg = load_basin_config(REPO_ROOT / "configs/basins/tule_5_022_13.json")
    solver = CoupledBasin2DSolver.from_basin_config(cfg, nx=15, ny=15, domain_km=16.0)
    qc = np.zeros((15, 15), dtype=np.float64)
    qc[7, 7] = -0.30
    cr = solver.run_coupled(np.linspace(0.0, 2.0 * 365.25 * 86400.0, 13), q_lower_m3_per_s=qc, n_picard=10)
    if (
        th_err >= 0.035
        or hj_err >= 0.040
        or cr.max_relative_mass_residual >= 1e-10
        or cr.picard_coupling_residual >= 1e-8
        or cr.max_plastic_rebound_violation > 0.0
        or float(np.max(cr.h_upper_m)) > 1e-12
        or float(np.max(cr.h_lower_m)) > 1e-12
    ):
        print(f"COUPLED2D_FAIL: theis={th_err:.4f}, hantush={hj_err:.4f}, mass={cr.max_relative_mass_residual:.2e}, fp={cr.picard_coupling_residual:.2e}")
        return 1
    print(f"COUPLED2D_OK: theis_err={th_err:.4f}, hantush_err={hj_err:.4f}, mass_res={cr.max_relative_mass_residual:.2e}, plastic_violation=0.0")
    return 0


def cmd_refresh_basin(args: argparse.Namespace) -> int:
    from natural_model.ops import parse_as_of_utc, refresh_all_basins, refresh_basin

    as_of_utc = parse_as_of_utc(args.as_of)
    mode = "live" if args.live else "offline_replay"
    state_dir = Path(args.state_dir)
    try:
        if args.basin == "all":
            reports = refresh_all_basins(REPO_ROOT, state_dir=state_dir, mode=mode, as_of_utc=as_of_utc)
        else:
            reports = [refresh_basin(REPO_ROOT, args.basin, state_dir=state_dir, mode=mode, as_of_utc=as_of_utc)]
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"REFRESH_FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"REFRESH_OK basins={len(reports)} mode={mode}")
    return 0


def cmd_onboard_basin(args: argparse.Namespace) -> int:
    from natural_model.ingest.onboarding import (
        fetch_basin_raw_archive,
        load_onboarding_spec,
        verify_onboarded_basin,
    )

    spec_path = Path(args.config)
    if not spec_path.is_file():
        print(f"ONBOARD_FAIL: Config spec not found: {spec_path}", file=sys.stderr)
        return 1
    try:
        cfg = load_onboarding_spec(spec_path)
    except Exception as exc:
        print(f"ONBOARD_FAIL: Invalid onboarding spec: {exc}", file=sys.stderr)
        return 1

    raw_dir = Path(args.raw_dir) if args.raw_dir else (REPO_ROOT / "data/raw" / cfg.basin_id)
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "staging/onboarding" / cfg.basin_id)
    if args.phase in ("fetch", "all"):
        insar_override = [{"frame_id": fid.strip()} for fid in (args.insar_frame or []) if fid.strip()] or None
        try:
            fetch_basin_raw_archive(
                cfg,
                raw_dir=raw_dir,
                max_gnss_stations=int(args.max_gnss),
                insar_stride=int(args.insar_stride),
                max_insar_pairs=int(args.max_insar_pairs),
                skip_insar=bool(args.skip_insar),
                insar_frames_override=insar_override,
            )
        except Exception as exc:
            print(f"ONBOARD_FETCH_FAIL ({cfg.basin_id}): {exc}", file=sys.stderr)
            return 1
        print(f"ONBOARD_FETCH_OK basin={cfg.basin_id} raw_dir={raw_dir}")
        if args.phase == "fetch":
            return 0

    parquet_path = Path(args.parquet) if args.parquet else None
    use_raw_dir: Path | None = raw_dir if parquet_path is None else None
    if parquet_path is None and args.raw_dir is None and not raw_dir.is_dir():
        for cand in (
            REPO_ROOT / "data/fixtures/staged" / f"{cfg.basin_id}_fixture.parquet",
            REPO_ROOT / "data/fixtures" / f"{cfg.basin_id}_fixture.parquet",
        ):
            if cand.is_file():
                parquet_path = cand
                use_raw_dir = None
                break
    try:
        report = verify_onboarded_basin(
            cfg,
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            raw_dir=use_raw_dir,
            parquet_path=parquet_path,
            max_fixture_bytes=int(args.max_fixture_bytes),
        )
    except Exception as exc:
        print(f"ONBOARD_VERIFY_FAIL ({cfg.basin_id}): {exc}", file=sys.stderr)
        return 1
    if report["overall_pass"]:
        print(f"ONBOARD_VERIFY_PASS basin={cfg.basin_id} report={out_dir / 'onboarding_report.json'}")
        return 0
    failed = [k for k, v in report["gates"].items() if not v]
    print(f"ONBOARD_VERIFY_FAIL basin={cfg.basin_id} failed_gates={failed}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nm", description="Natural Model Open-Core CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate-configs")
    sub.add_parser("physics-sanity")
    sub.add_parser("coupled2d-sanity")
    sub.add_parser("build-curated")
    sub.add_parser("audit-provenance")
    sub.add_parser("audit-insar")
    p_ref = sub.add_parser("refresh-basin")
    p_ref.add_argument("--basin", default="all")
    p_ref.add_argument("--as-of", default=None)
    p_ref.add_argument("--state-dir", default="/tmp/nm_oc_refresh_state")
    p_ref.add_argument("--live", action="store_true")
    p_onb = sub.add_parser("onboard-basin")
    p_onb.add_argument("--config", required=True)
    p_onb.add_argument("--phase", choices=("verify", "fetch", "all"), default="verify")
    p_onb.add_argument("--raw-dir", default=None)
    p_onb.add_argument("--parquet", default=None)
    p_onb.add_argument("--out-dir", default=None)
    p_onb.add_argument("--max-gnss", type=int, default=25)
    p_onb.add_argument("--insar-stride", type=int, default=2)
    p_onb.add_argument("--max-insar-pairs", type=int, default=70)
    p_onb.add_argument("--max-fixture-bytes", type=int, default=950_000)
    p_onb.add_argument("--insar-frame", action="append", default=None)
    p_onb.add_argument("--skip-insar", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "refresh-basin":
        return cmd_refresh_basin(args)
    if args.cmd == "onboard-basin":
        return cmd_onboard_basin(args)
    return {
        "validate-configs": cmd_validate_configs,
        "physics-sanity": cmd_physics_sanity,
        "coupled2d-sanity": cmd_coupled2d_sanity,
        "build-curated": cmd_build_curated,
        "audit-provenance": cmd_audit_provenance,
        "audit-insar": cmd_audit_insar,
    }[args.cmd]()


if __name__ == "__main__":
    sys.exit(main())
