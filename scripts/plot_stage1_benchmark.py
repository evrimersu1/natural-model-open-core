#!/usr/bin/env python3
"""Generate Stage 1 blind drought & wet-rebound 2-panel diagnostic figure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.run_stage1_benchmark import run_benchmark  # noqa: E402


def main() -> int:
    out_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else REPO_ROOT / "benchmarks/stage1_benchmark.png"
    )

    report, preds, aligned, eval_mask, splits = run_benchmark(basin_id="tule_5_022_13")

    t_sec = aligned.times_sec[eval_mask]
    dt = pd.to_datetime(t_sec, unit="s", utc=True)
    obs_mm = aligned.u_z_obs_m[eval_mask] * 1000.0

    poro = preds["PoroelasticModel"]
    b0 = preds["B0LinearTrend"]
    b1 = preds["B1UnconstrainedML"]
    b1b = preds["B1bMLWithTimeAndCumHead"]
    b2 = preds["B2StaticLinearSlope"]
    cf = report["counterfactual_recharge_diagnostic"]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(12.4, 9.2),
        gridspec_kw={"height_ratios": [1.45, 1.0]},
        dpi=160,
    )
    fig.suptitle(
        "Stage 1 Blind Drought & Wet-Rebound Benchmark — Tule Subbasin (P056 GNSS vs. USGS 355933119062001)",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    pde_attr = (
        "Pure 1D Biot-Terzaghi PDE (No External Creep)"
        if cf["pure_pde_no_external_creep"]
        else "1D Biot-Terzaghi PDE + Residual Clay Drainage"
    )
    fig.text(
        0.5,
        0.955,
        f"Physics Attribution: {pde_attr}  |  Counterfactual +50 m Recharge ({cf['start_date_utc']}): "
        f"{cf['plastic_arrest_reduction_pct']:.1f}% Plastic Arrest "
        f"({cf['baseline_holdout_plastic_mm']:.1f} mm -> {cf['plus50m_holdout_plastic_mm']:.1f} mm)",
        ha="center",
        va="top",
        fontsize=9.6,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1", "lw": 0.9},
    )

    # Panel 1: Observed GNSS vs PoroelasticModel (total/elastic/plastic) vs B0, B1, B1b, B2
    t_train_start = pd.Timestamp(t_sec[0], unit="s", tz="UTC")
    t_train_end = pd.Timestamp(splits.train_end_utc, unit="s", tz="UTC")
    t_drought_start = pd.Timestamp(splits.drought_start_utc, unit="s", tz="UTC")
    t_drought_end = pd.Timestamp(splits.drought_end_utc, unit="s", tz="UTC")
    t_rebound_start = pd.Timestamp(splits.rebound_start_utc, unit="s", tz="UTC")
    t_rebound_end = pd.Timestamp(splits.rebound_end_utc, unit="s", tz="UTC")

    ax1.axvspan(t_train_start, t_train_end, color="#64748b", alpha=0.08)
    ax1.axvspan(t_drought_start, t_drought_end, color="#ef4444", alpha=0.09)
    ax1.axvspan(t_rebound_start, t_rebound_end, color="#22c55e", alpha=0.09)
    ax1.axvline(t_drought_start, color="#991b1b", ls="--", lw=0.9, alpha=0.65)
    ax1.axvline(t_rebound_start, color="#166534", ls="--", lw=0.9, alpha=0.65)

    ax1.plot(
        dt,
        obs_mm,
        color="#111827",
        lw=1.8,
        alpha=0.88,
        label="Observed GNSS P056 (RAW_OBSERVED)",
        zorder=5,
    )
    ax1.plot(
        dt,
        poro.u_z_total_m * 1000.0,
        color="#1d4ed8",
        lw=2.2,
        label="PoroelasticModel — Total u_z",
        zorder=6,
    )
    ax1.plot(
        dt,
        poro.u_z_elastic_m * 1000.0,
        color="#0891b2",
        lw=1.4,
        ls="--",
        label="PoroelasticModel — Recoverable Elastic",
        zorder=4,
    )
    ax1.plot(
        dt,
        poro.u_z_plastic_m * 1000.0,
        color="#dc2626",
        lw=1.6,
        ls="-.",
        label="PoroelasticModel — Irreversible Plastic",
        zorder=4,
    )
    ax1.fill_between(
        dt,
        0.0,
        poro.u_z_plastic_m * 1000.0,
        color="#dc2626",
        alpha=0.07,
        zorder=1,
    )
    ax1.plot(
        dt,
        b0.u_z_total_m * 1000.0,
        color="#64748b",
        lw=1.35,
        ls=(0, (2, 2)),
        alpha=0.85,
        label="B0 Linear Trend (OLS Time)",
        zorder=3,
    )
    ax1.plot(
        dt,
        b1.u_z_total_m * 1000.0,
        color="#d97706",
        lw=1.5,
        ls=(0, (4, 2)),
        alpha=0.9,
        label="B1 Unconstrained ML (Nonlinear Ridge)",
        zorder=3,
    )
    ax1.plot(
        dt,
        b1b.u_z_total_m * 1000.0,
        color="#db2777",
        lw=1.6,
        ls=(0, (6, 2, 1.5, 2)),
        alpha=0.92,
        label="B1b ML+Time (Ridge + CumDrawdown)",
        zorder=4,
    )
    ax1.plot(
        dt,
        b2.u_z_total_m * 1000.0,
        color="#7c3aed",
        lw=1.5,
        ls=":",
        alpha=0.95,
        label="B2 Static Linear Slope (Static GSP)",
        zorder=3,
    )

    ymin, ymax = ax1.get_ylim()
    span = ymax - ymin
    ax1.set_ylim(ymin, ymax + 0.085 * span)
    y_label = ymax + 0.065 * span
    ax1.text(
        t_train_start + (t_train_end - t_train_start) / 2,
        y_label,
        "2018–2020 Train",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#334155",
    )
    ax1.text(
        t_drought_start + (t_drought_end - t_drought_start) / 2,
        y_label,
        "2021–2022 Drought (Blind)",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
    )
    ax1.text(
        t_rebound_start + (t_rebound_end - t_rebound_start) / 2,
        y_label,
        "2023–2024 Wet Rebound (Blind)",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#166534",
    )

    ax1.set_ylabel("Vertical Displacement u_z (mm)", fontsize=10.5)
    ax1.set_title(
        "Real P056 Vertical Subsidence: Elastoplastic Hysteresis Decomposition vs. Unconstrained Baselines",
        fontsize=10.5,
    )
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel 2: Blind 2021-2024 RMSE Comparison Bar Chart
    model_order = [
        ("B0LinearTrend", "B0\nLinear Trend"),
        ("B1UnconstrainedML", "B1\nUnconstrained ML"),
        ("B1bMLWithTimeAndCumHead", "B1b\nML+Time"),
        ("B2StaticLinearSlope", "B2\nStatic Linear Slope"),
        ("PoroelasticModel", "PoroelasticModel\n(Hysteretic Physics)"),
    ]
    pm = report["primary_metrics"]
    overall_vals = [pm[k]["holdout_2021_2024_rmse_mm"] for k, _ in model_order]
    drought_vals = [pm[k]["drought_2021_2022_rmse_mm"] for k, _ in model_order]
    rebound_vals = [pm[k]["rebound_2023_2024_rmse_mm"] for k, _ in model_order]

    x = np.arange(len(model_order), dtype=np.float64)
    width = 0.25
    bars_all = ax2.bar(
        x - width,
        overall_vals,
        width=width,
        color="#1e40af",
        label="Blind 2021–2024 Overall RMSE",
    )
    bars_dr = ax2.bar(
        x,
        drought_vals,
        width=width,
        color="#dc2626",
        alpha=0.82,
        label="2021–2022 Drought RMSE",
    )
    bars_rb = ax2.bar(
        x + width,
        rebound_vals,
        width=width,
        color="#16a34a",
        alpha=0.82,
        label="2023–2024 Wet Rebound RMSE",
    )

    for bars in (bars_all, bars_dr, bars_rb):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(overall_vals + rebound_vals) * 0.015,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1f2937",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([label for _, label in model_order], fontsize=9.2)
    ax2.set_ylabel("Blind Holdout RMSE (mm)", fontsize=10.5)
    ax2.set_ylim(0.0, max(overall_vals + drought_vals + rebound_vals) * 1.18)
    cmp_p = report["comparisons_primary"]
    ax2.set_title(
        f"Blind 2021–2024 Error Comparison (P056) | "
        f"Poroelastic vs. B1: -{cmp_p['poroelastic_vs_b1_holdout_reduction_pct']:.1f}% | "
        f"vs. B1b: -{cmp_p['poroelastic_vs_b1b_holdout_reduction_pct']:.1f}% | "
        f"vs. B2: -{cmp_p['poroelastic_vs_b2_holdout_reduction_pct']:.1f}% | "
        f"Rebound vs. B2: -{cmp_p['poroelastic_vs_b2_rebound_reduction_pct']:.1f}%",
        fontsize=9.6,
    )
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"STAGE1_PLOT_SAVED: {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
