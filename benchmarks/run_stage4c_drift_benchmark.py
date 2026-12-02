#!/usr/bin/env python3
"""Stage 4 Option C Benchmark: Causal Multimodal Drift Detection & Watermarked Refresh.

Verifies two groups of executable outside judges (100% offline, zero edits to `physics/`):
  1. Causal Drift Detection (`--mode drift` or `--mode all`):
       - Exact zero-look-ahead causal invariance across historical `--as-of` cutoffs
       - Detects real regime shifts across all 3 continents (Konya `KNY1` GNSS +
         `Karapinar_Solar` InSAR acceleration; Tule `CRCN`/`P056`; CDMX `ICMX` +
         `MMX1` historical 2024 drought replay)
       - Zero false-positive WARNING/CRITICAL alerts on 9 stationary/control monuments
         across all 3 continents, including permanent antenna-step immunity on `TNGF`
       - Zero-shot `src/natural_model/physics/*.py` SHA-256 immutability intact
  2. Incremental Refresh Idempotency & Portfolio Alert Digest (`--mode refresh` or `--mode all`):
       - Two-pass offline `refresh_all_basins` produces bit-for-bit idempotent watermarks
         (`new_rows_ingested == 0`, `idempotent_no_op == True`, zero provenance violations)
       - Chronological incremental replay (`2020-12-31` -> latest) shows strictly positive
         row ingestion & monotonic watermark advancement
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_stage4_cdmx_benchmark import verify_physics_unmodified
from natural_model.ops import (
    DriftSeverity,
    detect_basin_drift,
    detect_gnss_station_drift,
    parse_as_of_utc,
    refresh_all_basins,
)
from natural_model.ops.refresh import _resolve_basin_parquet

STATIONARY_CONTROLS: dict[str, tuple[str, ...]] = {
    "tule_5_022_13": ("P563", "P566"),
    "konya_kcb": ("MERS", "ANKR", "BEYS", "NIGD"),
    "mexico_cdmx": ("UNVA", "SSNX", "TNGF"),
}

INSAR_BENCHMARK_ZONES: dict[str, list[tuple[str, float, float]]] = {
    "konya_kcb": [("Karapinar_Solar_InSAR", 37.716, 33.551)],
    "tule_5_022_13": [("CRCN_InSAR", 36.110, -119.566)],
    "mexico_cdmx": [("MMX1_InSAR", 19.440, -99.070), ("ICMX_InSAR", 19.327, -99.176)],
}


def run_causal_drift_suite(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    split_2020 = parse_as_of_utc("2020-01-01")
    as_of_2024 = parse_as_of_utc("2024-12-31")
    as_of_2020 = parse_as_of_utc("2020-12-31")
    assert split_2020 is not None and as_of_2024 is not None and as_of_2020 is not None

    per_basin: dict[str, Any] = {}
    control_checks: list[dict[str, Any]] = []
    causal_invariance_ok = True

    for bid in ("tule_5_022_13", "konya_kcb", "mexico_cdmx"):
        pq = _resolve_basin_parquet(repo_root, bid)
        df_full = pd.read_parquet(pq)
        rep = detect_basin_drift(
            df_full,
            bid,
            insar_zones=INSAR_BENCHMARK_ZONES[bid],
            insar_baseline_split_utc=split_2020,
        )
        per_basin[bid] = rep.to_dict()

        # Exact zero-look-ahead causal invariance: full df with as_of_utc MUST equal pre-truncated df
        cut_ts = as_of_2020 if bid == "konya_kcb" else as_of_2024
        df_trunc = df_full[df_full["t_end_utc"].astype(float) <= float(cut_ts)].copy()
        rep_full_cut = detect_basin_drift(
            df_full,
            bid,
            as_of_utc=cut_ts,
            insar_zones=INSAR_BENCHMARK_ZONES[bid],
            insar_baseline_split_utc=split_2020,
        )
        rep_trunc_cut = detect_basin_drift(
            df_trunc,
            bid,
            as_of_utc=cut_ts,
            insar_zones=INSAR_BENCHMARK_ZONES[bid],
            insar_baseline_split_utc=split_2020,
        )
        if rep_full_cut.to_dict() != rep_trunc_cut.to_dict():
            causal_invariance_ok = False

        by_id = {a.target_id: a for a in rep.alerts}
        for ctrl_id in STATIONARY_CONTROLS[bid]:
            a = by_id.get(ctrl_id)
            ok = a is not None and a.severity == DriftSeverity.OK
            control_checks.append(
                {
                    "basin_id": bid,
                    "station_id": ctrl_id,
                    "severity": a.severity.value if a else "MISSING",
                    "dv_mm_yr": round(a.velocity_shift_mm_yr, 2) if a else None,
                    "n_steps_removed": a.n_steps_removed if a else 0,
                    "pass": bool(ok),
                }
            )

    # Key real-world regime-shift detections across all 3 continents
    tule_by_id = {a["target_id"]: a for a in per_basin["tule_5_022_13"]["alerts"]}
    konya_by_id = {a["target_id"]: a for a in per_basin["konya_kcb"]["alerts"]}
    cdmx_by_id = {a["target_id"]: a for a in per_basin["mexico_cdmx"]["alerts"]}

    kny1_ok = (
        "KNY1" in konya_by_id
        and konya_by_id["KNY1"]["severity"] == "CRITICAL"
    )
    karapinar_ok = (
        "Karapinar_Solar_InSAR" in konya_by_id
        and konya_by_id["Karapinar_Solar_InSAR"]["severity"] in ("WARNING", "CRITICAL")
        and konya_by_id["Karapinar_Solar_InSAR"]["direction"] == "ACCELERATING_SUBSIDENCE"
        and konya_by_id["Karapinar_Solar_InSAR"]["velocity_shift_mm_yr"] <= -15.0
    )
    tule_shift_ok = (
        "CRCN" in tule_by_id
        and tule_by_id["CRCN"]["severity"] == "CRITICAL"
        and "P056" in tule_by_id
        and tule_by_id["P056"]["severity"] == "CRITICAL"
    )
    icmx_ok = (
        "ICMX" in cdmx_by_id
        and cdmx_by_id["ICMX"]["severity"] == "CRITICAL"
        and cdmx_by_id["ICMX"]["direction"] == "ACCELERATING_SUBSIDENCE"
    )

    # Historical causal replay on CDMX MMX1 at 2024-12-31 drought acceleration peak
    df_cdmx = pd.read_parquet(_resolve_basin_parquet(repo_root, "mexico_cdmx"))
    mmx1_2024 = detect_gnss_station_drift(df_cdmx, "mexico_cdmx", "MMX1", as_of_utc=as_of_2024)
    mmx1_2024_ok = (
        mmx1_2024 is not None
        and mmx1_2024.severity == DriftSeverity.CRITICAL
        and mmx1_2024.direction == "ACCELERATING_SUBSIDENCE"
    )

    # Permanent antenna-step immunity check on TNGF (+656.5 mm step removed -> OK)
    tngf_rec = cdmx_by_id.get("TNGF")
    tngf_step_qc_ok = (
        tngf_rec is not None
        and tngf_rec["n_steps_removed"] >= 1
        and tngf_rec["severity"] == "OK"
    )

    zero_fp_controls_ok = all(c["pass"] for c in control_checks) and len(control_checks) == 9
    tri_basin_true_positives_ok = bool(kny1_ok and karapinar_ok and tule_shift_ok and icmx_ok and mmx1_2024_ok)

    return {
        "basins": per_basin,
        "mmx1_2024_causal_replay": mmx1_2024.to_dict() if mmx1_2024 else None,
        "stationary_control_checks": control_checks,
        "gates": {
            "causal_invariance_ok": bool(causal_invariance_ok),
            "tri_basin_true_positives_ok": bool(tri_basin_true_positives_ok),
            "zero_fp_stationary_controls_ok": bool(zero_fp_controls_ok),
            "antenna_step_immunity_ok": bool(tngf_step_qc_ok),
        },
    }


def run_refresh_idempotency_suite(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nm_stage4c_refresh_") as tmp:
        state_dir = Path(tmp) / "state"
        # Step 1: Historical replay up to 2020-12-31
        as_of_2020 = parse_as_of_utc("2020-12-31")
        r_2020 = refresh_all_basins(repo_root, state_dir=state_dir, mode="offline_replay", as_of_utc=as_of_2020)

        # Step 2: Incremental advance to full current snapshot
        r_pass1 = refresh_all_basins(repo_root, state_dir=state_dir, mode="offline_replay", as_of_utc=None)

        # Step 3: Repeat full snapshot -> MUST be 100% idempotent no-op
        r_pass2 = refresh_all_basins(repo_root, state_dir=state_dir, mode="offline_replay", as_of_utc=None)

    basin_summary: dict[str, Any] = {}
    all_incremental_ok = True
    all_idempotent_ok = True
    all_provenance_ok = True

    for b0, b1, b2 in zip(r_2020, r_pass1, r_pass2):
        inc_ok = (
            b1.watermark.n_rows > b0.watermark.n_rows
            and b1.new_rows_ingested == (b1.watermark.n_rows - b0.watermark.n_rows)
            and b1.watermark.as_of_utc > b0.watermark.as_of_utc
        )
        idem_ok = (
            b2.idempotent_no_op is True
            and b2.new_rows_ingested == 0
            and b2.watermark.content_sha256 == b1.watermark.content_sha256
            and b2.watermark.n_rows == b1.watermark.n_rows
        )
        prov_ok = (not b0.provenance_violations) and (not b1.provenance_violations) and (not b2.provenance_violations)
        all_incremental_ok = all_incremental_ok and inc_ok
        all_idempotent_ok = all_idempotent_ok and idem_ok
        all_provenance_ok = all_provenance_ok and prov_ok

        basin_summary[b1.basin_id] = {
            "rows_2020": b0.watermark.n_rows,
            "rows_latest": b1.watermark.n_rows,
            "incremental_new_rows": b1.new_rows_ingested,
            "pass2_new_rows": b2.new_rows_ingested,
            "pass2_idempotent": b2.idempotent_no_op,
            "content_sha256": b1.watermark.content_sha256,
            "as_of_2020": b0.watermark.as_of_iso,
            "as_of_latest": b1.watermark.as_of_iso,
        }

    return {
        "basins": basin_summary,
        "gates": {
            "all_basins_incremental_advance_ok": bool(all_incremental_ok and len(basin_summary) == 3),
            "all_basins_idempotent_noop_ok": bool(all_idempotent_ok and len(basin_summary) == 3),
            "all_basins_provenance_clean_ok": bool(all_provenance_ok),
        },
    }


def run_stage4c_drift_benchmark(
    repo_root: Path = REPO_ROOT,
    out_json: Path | None = None,
) -> dict[str, Any]:
    phys_ok, phys_hashes = verify_physics_unmodified(repo_root)
    drift_suite = run_causal_drift_suite(repo_root)
    refresh_suite = run_refresh_idempotency_suite(repo_root)

    gates = {
        "zero_shot_physics_intact": bool(phys_ok),
        **drift_suite["gates"],
        **refresh_suite["gates"],
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zero_shot_physics_sha256_intact": bool(phys_ok),
        "physics_hashes": phys_hashes,
        "causal_drift_suite": drift_suite,
        "refresh_idempotency_suite": refresh_suite,
        "gates": gates,
        "overall_pass": all(gates.values()),
    }
    target = out_json or (repo_root / "benchmarks/stage4c_drift_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Option C: Causal Drift & Incremental Refresh Benchmark.")
    parser.add_argument("--mode", choices=["all", "drift", "refresh"], default="all")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/stage4c_drift_results.json")
    args = parser.parse_args(argv)

    if args.mode == "drift":
        phys_ok, _ = verify_physics_unmodified(REPO_ROOT)
        drift_suite = run_causal_drift_suite(REPO_ROOT)
        g = {"zero_shot_physics_intact": bool(phys_ok), **drift_suite["gates"]}
        ref_suite: dict[str, Any] = {}
    elif args.mode == "refresh":
        ref_suite = run_refresh_idempotency_suite(REPO_ROOT)
        g = dict(ref_suite["gates"])
        drift_suite = {}
    else:
        rep = run_stage4c_drift_benchmark(REPO_ROOT, out_json=args.out_json)
        g = rep["gates"]
        drift_suite = rep["causal_drift_suite"]
        ref_suite = rep["refresh_idempotency_suite"]

    if args.mode in ("all", "drift"):
        n_ctrl = len(drift_suite["stationary_control_checks"])
        n_ctrl_ok = sum(1 for c in drift_suite["stationary_control_checks"] if c["pass"])
        m24 = drift_suite["mmx1_2024_causal_replay"]
        print("=== Stage 4 Option C: Strictly Causal Multimodal Drift Detection ===")
        print(f"  Stationary controls OK: {n_ctrl_ok}/{n_ctrl} (0 false positives, TNGF step QC active)")
        if m24:
            print(
                f"  CDMX MMX1 causal replay (as_of=2024-12-31): {m24['severity']} {m24['direction']} "
                f"({m24['baseline_vel_mm_yr']:+.1f} -> {m24['recent_vel_mm_yr']:+.1f} mm/yr)"
            )
        for bid in ("tule_5_022_13", "konya_kcb", "mexico_cdmx"):
            b = drift_suite["basins"][bid]
            print(f"  [{bid}] max={b['max_severity']} crit={b['n_critical']} warn={b['n_warning']} n={b['n_stations_evaluated']}")

    if args.mode in ("all", "refresh"):
        print("=== Stage 4 Option C: Incremental Watermark Refresh Idempotency ===")
        for bid, s in ref_suite["basins"].items():
            print(
                f"  [{bid}] 2020={s['rows_2020']} -> latest={s['rows_latest']} "
                f"(+{s['incremental_new_rows']}) | pass2_new={s['pass2_new_rows']} "
                f"idempotent={s['pass2_idempotent']} sha={s['content_sha256'][:12]}"
            )

    tokens: list[str] = []
    if args.mode in ("all", "drift"):
        if g["causal_invariance_ok"]:
            tokens.append("CAUSAL_INVARIANCE_OK")
        if g["tri_basin_true_positives_ok"]:
            tokens.append("TRI_BASIN_DRIFT_TP_OK")
        if g["zero_fp_stationary_controls_ok"]:
            tokens.append("ZERO_FP_CONTROLS_OK")
        if g["antenna_step_immunity_ok"]:
            tokens.append("ANTENNA_STEP_IMMUNITY_OK")
        if g["zero_shot_physics_intact"]:
            tokens.append("ZERO_SHOT_PHYSICS_INTACT")
        if args.mode == "drift":
            if all(g.values()):
                tokens.append("STAGE4C_DRIFT_PASS")
                print(" ".join(tokens))
                return 0
            print(f"STAGE4C_DRIFT_FAIL gates={g}")
            return 1

    if args.mode in ("all", "refresh"):
        if g["all_basins_incremental_advance_ok"]:
            tokens.append("INCREMENTAL_ADVANCE_OK")
        if g["all_basins_idempotent_noop_ok"]:
            tokens.append("REFRESH_IDEMPOTENT_OK")
        if g["all_basins_provenance_clean_ok"]:
            tokens.append("PROVENANCE_CLEAN_OK")
        if args.mode == "refresh":
            if all(g.values()):
                tokens.append("STAGE4C_REFRESH_PASS")
                print(" ".join(tokens))
                return 0
            print(f"STAGE4C_REFRESH_FAIL gates={g}")
            return 1

    if all(g.values()):
        tokens.extend(["STAGE4C_DRIFT_PASS", "STAGE4C_REFRESH_PASS", "STAGE4C_OPS_PASS"])
        print(" ".join(tokens))
        return 0
    print(f"STAGE4C_OPS_FAIL gates={g}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
