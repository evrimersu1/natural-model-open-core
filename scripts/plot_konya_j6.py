#!/usr/bin/env python3
"""Generate publication-grade 3-panel Konya Closed Basin (J6) diagnostic figure.

Panels:
  - Panel 1 (Top-Left): Geographic map (lon vs lat) of all 16 real Konya Closed
    Basin GNSS monuments colored by observed vertical velocity (mm/yr),
    annotating KAP1, KNY1 vs KONY, KAMN, AKSR, CIHA, and stable rim anchors.
  - Panel 2 (Top-Right): Continuous daily-grid PDE multi-year blind forecast
    across the 2021-2022 data gap on KNY1 (Konya Plain) and KAMN (Karaman)
    using unmodified pure-PDE PoroelasticModel (zero public well logs!) vs
    B1UnconstrainedML and B2StaticLinearSlope, plus daily-resolved KNY1
    counterfactual +50 m recharge arrest starting strictly on 2022-01-01.
  - Panel 3 (Bottom): Horizontal bar chart of strictly non-circular Zero-GNSS
    KarstHazardModel hazard index across all 16 real Konya Closed Basin
    monuments colored by Active Subsidence/Karst Basin vs Stable Rim Bedrock,
    annotated with exact Zero-GNSS and Strict-LOO ROC-AUC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.run_konya_j6_benchmark import run_konya_j6_benchmark  # noqa: E402


def _plot_geographic_panel(ax: plt.Axes, report: dict) -> None:
    """Panel 1: Geographic velocity map of all 16 real Konya GNSS monuments."""
    monuments = report["j6b_karst_obruk_spatial_hazard"]["monuments"]
    districts = report["mass_balance"]["districts"]

    lons = np.array([m["lon"] for m in monuments], dtype=np.float64)
    lats = np.array([m["lat"] for m in monuments], dtype=np.float64)
    vels = np.array([m["observed_velocity_mm_yr"] for m in monuments], dtype=np.float64)

    # Basin core bounding box from configs/basins/konya_kcb.json
    bbox_rect = mpatches.Rectangle(
        (32.10, 37.10),
        34.40 - 32.10,
        38.60 - 37.10,
        fill=True,
        facecolor="#fef3c7",
        alpha=0.22,
        edgecolor="#b45309",
        linestyle="--",
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(bbox_rect)

    # Plot Open-Meteo district anchor diamonds
    d_lons = [d["lon"] for d in districts.values()]
    d_lats = [d["lat"] for d in districts.values()]
    ax.scatter(
        d_lons,
        d_lats,
        marker="D",
        s=34,
        facecolor="none",
        edgecolor="#475569",
        linewidth=1.1,
        zorder=3,
        label="Open-Meteo ERA5 District Anchor",
    )

    norm = TwoSlopeNorm(vmin=-60.0, vcenter=0.0, vmax=6.0)
    cmap = plt.get_cmap("RdYlBu")

    for grp, marker, size, edge in (
        ("ACTIVE_KARST_CORRIDOR", "o", 125, "#7f1d1d"),
        ("STABLE_RIM_BEDROCK", "^", 105, "#1e3a8a"),
        ("HISTORICAL_OR_TRANSITION", "s", 68, "#475569"),
    ):
        idx = [i for i, m in enumerate(monuments) if m["group"] == grp]
        if not idx:
            continue
        sc = ax.scatter(
            lons[idx],
            lats[idx],
            c=vels[idx],
            cmap=cmap,
            norm=norm,
            marker=marker,
            s=size,
            edgecolors=edge,
            linewidths=1.25,
            zorder=5 if grp != "HISTORICAL_OR_TRANSITION" else 4,
        )

    cbar = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Observed Vertical Velocity (mm/yr)", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.2)

    label_offsets: dict[str, tuple[str, tuple[int, int], str]] = {
        "KAP1": ("Karapinar Obruk", (10, -24), "#991b1b"),
        "KNY1": ("Konya Plain", (-4, -34), "#991b1b"),
        "KONY": ("Bedrock Rim", (-14, 12), "#1e3a8a"),
        "KAMN": ("Karaman", (10, -10), "#991b1b"),
        "AKSR": ("Aksaray", (-62, -20), "#991b1b"),
        "CIHA": ("", (8, 5), "#991b1b"),
        "YUN1": ("", (8, -6), "#991b1b"),
        "BEYS": ("Rim", (-4, 16), "#1e3a8a"),
        "HALP": ("Rim", (8, 7), "#1e3a8a"),
        "NIGD": ("Rim", (-58, 7), "#1e3a8a"),
        "POZA": ("Rim", (-60, -14), "#1e3a8a"),
        "NEV2": ("Rim", (-60, 7), "#1e3a8a"),
    }

    for m in monuments:
        sta = m["station_id"]
        if sta not in label_offsets:
            continue
        subtitle, offset, color = label_offsets[sta]
        vel = m["observed_velocity_mm_yr"]
        is_key = sta in {"KAP1", "KNY1", "KONY", "KAMN", "AKSR"}
        if is_key:
            text = f"{sta} ({vel:+.1f} mm/yr\n{subtitle})"
        elif subtitle:
            text = f"{sta} ({vel:+.1f} {subtitle})"
        else:
            text = f"{sta} ({vel:+.1f} mm/yr)"
        ax.annotate(
            text,
            xy=(m["lon"], m["lat"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8 if is_key else 7.2,
            fontweight="bold" if is_key else "normal",
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7, "alpha": 0.65},
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.86,
                "lw": 0.6,
            },
            zorder=7,
        )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markeredgecolor="#7f1d1d", markersize=7.5, label="Active Subsidence / Karst (6)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#3b82f6", markeredgecolor="#1e3a8a", markersize=7.5, label="Stable Rim Bedrock (6)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#94a3b8", markeredgecolor="#475569", markersize=6.5, label="Historical / Transition (4)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#475569", markersize=6.0, label="Open-Meteo ERA5 Anchor (6)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    ax.set_xlim(31.45, 35.15)
    ax.set_ylim(36.85, 39.02)
    ax.set_xlabel("Longitude (°E, WGS84)", fontsize=9.5)
    ax.set_ylabel("Latitude (°N, WGS84)", fontsize=9.5)
    ax.set_title(
        "Panel 1: Konya Closed Basin — 16 Real UNR/TUSAGA-Aktif GNSS Monuments",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25)


def _plot_station_forecast(
    ax: plt.Axes,
    traj,
    station_report: dict,
    splits,
    title_label: str,
    show_legend: bool,
    cf_diag: dict | None = None,
) -> None:
    dt_obs = pd.to_datetime(traj.times_sec, unit="s", utc=True)
    dt_daily = pd.to_datetime(traj.times_daily_sec, unit="s", utc=True)
    obs_mm = traj.u_z_obs_m * 1000.0
    poro_daily = traj.poro_daily_pred
    b1 = traj.predictions["B1UnconstrainedML"]
    b2 = traj.predictions["B2StaticLinearSlope"]

    t_train_start = pd.Timestamp(traj.times_sec[0], unit="s", tz="UTC")
    t_train_end = pd.Timestamp(splits.train_end_utc, unit="s", tz="UTC")
    t_test_start = pd.Timestamp(splits.test_start_utc, unit="s", tz="UTC")
    t_test_end = pd.Timestamp(traj.times_sec[-1], unit="s", tz="UTC") + pd.Timedelta(days=60)

    t_last_train_obs = pd.Timestamp(traj.times_sec[traj.train_mask][-1], unit="s", tz="UTC")
    t_first_test_obs = pd.Timestamp(traj.times_sec[traj.test_mask][0], unit="s", tz="UTC")

    ax.axvspan(t_train_start, t_train_end, color="#64748b", alpha=0.07)
    ax.axvspan(t_last_train_obs, t_first_test_obs, color="#f59e0b", alpha=0.11)
    ax.axvspan(t_test_start, t_test_end, color="#ef4444", alpha=0.07)
    ax.axvline(t_test_start, color="#991b1b", ls="--", lw=0.95, alpha=0.75)

    ax.scatter(
        dt_obs[traj.train_mask],
        obs_mm[traj.train_mask],
        s=9,
        color="#111827",
        alpha=0.72,
        zorder=5,
        label="Observed GNSS (Train <= 2021)" if show_legend else None,
    )
    ax.scatter(
        dt_obs[traj.test_mask],
        obs_mm[traj.test_mask],
        s=12,
        color="#0f172a",
        edgecolors="#facc15",
        linewidths=0.45,
        zorder=6,
        label="Observed GNSS (Blind 2022–2024)" if show_legend else None,
    )

    # Daily-resolved pure-PDE trajectory continuously across the 2021-2022 gap
    ax.plot(
        dt_daily,
        poro_daily.u_z_total_m * 1000.0,
        color="#1d4ed8",
        lw=2.1,
        zorder=5,
        label="PoroelasticModel (Daily-Grid Pure PDE)" if show_legend else None,
    )
    ax.plot(
        dt_daily,
        poro_daily.u_z_plastic_m * 1000.0,
        color="#dc2626",
        lw=1.35,
        ls="-.",
        alpha=0.85,
        zorder=4,
        label="PoroelasticModel — Daily Plastic Compaction" if show_legend else None,
    )
    ax.plot(
        dt_obs,
        b1.u_z_total_m * 1000.0,
        color="#d97706",
        lw=1.35,
        ls=(0, (4, 2)),
        alpha=0.9,
        zorder=4,
        label="B1 Unconstrained ML" if show_legend else None,
    )
    ax.plot(
        dt_obs,
        b2.u_z_total_m * 1000.0,
        color="#7c3aed",
        lw=1.35,
        ls=":",
        alpha=0.95,
        zorder=4,
        label="B2 Static Linear Slope" if show_legend else None,
    )

    # Daily-resolved +50 m counterfactual recharge starting strictly on 2022-01-01
    if traj.counterfactual_daily_pred is not None and cf_diag is not None:
        post_idx = np.flatnonzero(traj.times_daily_sec >= splits.test_start_utc)
        i_start = max(0, int(post_idx[0]) - 1) if post_idx.size > 0 else 0
        ax.plot(
            dt_daily[i_start:],
            traj.counterfactual_daily_pred.u_z_total_m[i_start:] * 1000.0,
            color="#15803d",
            lw=2.2,
            ls="--",
            zorder=6,
            label=f"Daily +50 m Recharge (2022-01-01, {cf_diag['post_recharge_arrest_pct']:.1f}% Arrest)"
            if show_legend
            else None,
        )

    pm = station_report["models"]["PoroelasticModel"]
    obs_sec = station_report["observed_strictly_blind_secant_velocity_mm_yr"]
    pred_sec = pm["predicted_strictly_blind_secant_velocity_mm_yr"]
    disp_rmse = pm["blind_holdout_displacement_rmse_mm"]
    ax.set_title(
        f"{title_label} | Blind Sec: {obs_sec:+.1f} vs PDE {pred_sec:+.1f} mm/yr (Disp {disp_rmse:.1f} mm)",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_ylabel("u_z (mm)", fontsize=9.0)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)

    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    if show_legend:
        ax.set_ylim(ymin - 0.18 * span, ymax + 0.05 * span)
        ymin, ymax = ax.get_ylim()
    ax.text(
        t_last_train_obs + (t_first_test_obs - t_last_train_obs) / 2,
        ymax - 0.07 * (ymax - ymin),
        "2021–22 Gap\n(Daily PDE)",
        ha="center",
        va="top",
        fontsize=7.1,
        color="#92400e",
        fontweight="bold",
    )
    if show_legend:
        ax.legend(loc="lower left", fontsize=6.7, ncol=2, frameon=True, facecolor="white", framealpha=0.94)


def _plot_karst_bar_panel(ax: plt.Axes, report: dict) -> None:
    """Panel 3: Horizontal bar chart of strictly non-circular Zero-GNSS KarstHazardModel index."""
    j6b = report["j6b_karst_obruk_spatial_hazard"]
    monuments = list(reversed(j6b["monuments"]))  # highest hazard at top

    names = [m["station_id"] for m in monuments]
    logits = np.array([m["zero_gnss_karst_hazard_logit"] for m in monuments], dtype=np.float64)
    suscs = np.array([m["zero_gnss_karst_susceptibility"] for m in monuments], dtype=np.float64)
    dds = [m["district_meteo_drawdown_m_yr"] for m in monuments]
    dists = [m["nearest_meteo_district"] for m in monuments]
    groups = [m["group"] for m in monuments]

    color_map = {
        "ACTIVE_KARST_CORRIDOR": "#dc2626",
        "STABLE_RIM_BEDROCK": "#2563eb",
        "HISTORICAL_OR_TRANSITION": "#94a3b8",
    }
    colors = [color_map[g] for g in groups]

    y = np.arange(len(names), dtype=np.float64)
    x_min = max(0.0, float(np.min(logits)) - 0.45)
    x_max = float(np.max(logits)) + 1.15
    bars = ax.barh(
        y,
        logits - x_min,
        left=x_min,
        height=0.72,
        color=colors,
        edgecolor="#1e293b",
        linewidth=0.6,
        alpha=0.9,
    )

    for bar, z, p, dd, dist in zip(bars, logits, suscs, dds, dists):
        ax.text(
            z + 0.04,
            bar.get_y() + bar.get_height() / 2.0,
            f"logit={z:.2f}  (p={p:.5f} | {dist} P−ET0: {dd:.2f} m/yr)",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#1e293b",
            fontweight="bold" if z >= 9.0 else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.6, fontweight="bold")
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel(
        "Strictly Non-Circular Zero-GNSS KarstHazardModel Hazard Logit  [Monotonic with Susceptibility; Zero Target GNSS Input]",
        fontsize=9.2,
    )
    ax.set_title(
        f"Panel 3: Non-Circular Zero-GNSS Karst Obruk Hazard Across All {j6b['n_monuments_total']} Real Konya Monuments  |  "
        f"Zero-GNSS ROC-AUC = {j6b['non_circular_zero_gnss_roc_auc']:.4f} "
        f"(Strict-LOO ROC-AUC = {j6b['non_circular_loo_roc_auc']:.4f}; Target >= {report['thresholds']['j6_obruk_noncircular_zero_gnss_auc_min']:.2f})",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.25)

    handles = [
        mpatches.Patch(facecolor="#dc2626", edgecolor="#1e293b", label="Active Subsidence / Karst-Obruk Corridor (6)"),
        mpatches.Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Stable Basin-Rim Bedrock Control (6)"),
        mpatches.Patch(facecolor="#94a3b8", edgecolor="#1e293b", label="Historical Predecessor / Transition (4)"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94)


def generate_konya_j6_plot(out_path: Path, parquet_override: Path | None = None) -> Path:
    report, trajectories, splits = run_konya_j6_benchmark(
        basin_id="konya_kcb",
        parquet_override=parquet_override,
    )

    fig = plt.figure(figsize=(15.0, 11.0), dpi=165)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.18, 1.05], hspace=0.30, wspace=0.28)

    # Panel 1: Geographic map (Top-Left)
    ax_map = fig.add_subplot(gs[0, 0])
    _plot_geographic_panel(ax_map, report)

    # Panel 2: Daily-grid blind multi-year forecast on KNY1 & KAMN (Top-Right, stacked 2x1)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.36)
    ax_kny1 = fig.add_subplot(gs_right[0, 0])
    ax_kamn = fig.add_subplot(gs_right[1, 0])

    j6a = report["j6a_sparse_well_transfer"]
    _plot_station_forecast(
        ax=ax_kny1,
        traj=trajectories["KNY1"],
        station_report=j6a["stations"]["KNY1"],
        splits=splits,
        title_label="Panel 2a: KNY1 (Konya)",
        show_legend=True,
        cf_diag=j6a["kny1_counterfactual_recharge"],
    )
    _plot_station_forecast(
        ax=ax_kamn,
        traj=trajectories["KAMN"],
        station_report=j6a["stations"]["KAMN"],
        splits=splits,
        title_label="Panel 2b: KAMN (Karaman)",
        show_legend=False,
    )
    ax_kamn.set_xlabel("Date (UTC)", fontsize=9.2)

    # Panel 3: Non-Circular Zero-GNSS Karst susceptibility/logit bar chart (Bottom, full width)
    ax_bar = fig.add_subplot(gs[1, :])
    _plot_karst_bar_panel(ax_bar, report)

    cf = j6a["kny1_counterfactual_recharge"]
    j6b = report["j6b_karst_obruk_spatial_hazard"]
    mb = report["mass_balance"]
    fig.suptitle(
        "Stage 1.6 Konya Closed Basin (J6) Sparse-Well Transfer & Non-Circular Karst Obruk Benchmark",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.954,
        f"Closed-Basin Mass Residual: {mb['max_mass_closure_residual']:.2e}  |  "
        f"Median Blind Secant Err: {j6a['poroelastic_strictly_blind_secant_median_abs_err_mm_yr']:.2f} mm/yr "
        f"(4-Sta RMSE {j6a['poroelastic_strictly_blind_secant_velocity_rmse_mm_yr']:.1f} incl. KNY1 Decel.)  |  "
        f"KNY1 Daily +50 m Arrest: {cf['post_recharge_arrest_pct']:.1f}%  |  "
        f"Zero-GNSS Karst ROC-AUC: {j6b['non_circular_zero_gnss_roc_auc']:.4f}",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1", "lw": 0.9},
    )

    fig.subplots_adjust(top=0.905, bottom=0.06, left=0.065, right=0.975)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    out_path = Path(args[0]) if len(args) >= 1 else REPO_ROOT / "benchmarks/konya_j6_benchmark.png"
    parquet_override = Path(args[1]) if len(args) >= 2 else None
    saved = generate_konya_j6_plot(out_path=out_path, parquet_override=parquet_override)
    print(f"KONYA_J6_PLOT_SAVED: {saved} ({saved.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
