#!/usr/bin/env python3
"""Generate Stage 0.5 mechanical-engineering physical diagnostic plot from real curated Parquet."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data/curated/tule_stage0_diagnostics.png"
    df = pd.read_parquet(REPO_ROOT / "data/curated/tule_5_022_13_observations.parquet")
    df["dt"] = pd.to_datetime(df["t_start_utc"], unit="s", utc=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, dpi=150)
    fig.suptitle(
        "Stage 0.5 Real Observations — Tule Subbasin (DWR 5-022.13) | Train vs. Blind Holdout Regimes",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Real Continuous 3D GNSS Vertical Subsidence (mm)
    ax = axes[0]
    gnss = df[(df["modality"] == "GNSS_3D") & (df["dt"] >= "2015-01-01")]
    for sta, color in [("CRCN", "#b91c1c"), ("P056", "#d97706"), ("P564", "#7c3aed"), ("P565", "#2563eb"), ("P566", "#0d9488")]:
        sub = gnss[gnss["station_id"] == sta].sort_values("dt")
        if sub.empty:
            continue
        u_mm = (sub["value"].to_numpy() - sub["value"].iloc[0]) * 1000.0
        ax.plot(sub["dt"], u_mm, lw=1.3, label=f"{sta} ({u_mm[-1]:+.0f} mm)", color=color)
    ax.set_ylabel("Vertical u_z (mm)")
    ax.set_title("UNR IGS20/NA Continuous GNSS Vertical Displacement (RAW_OBSERVED)", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", ncol=3, fontsize=8.5, frameon=True)

    # Panel 2: Real USGS Continuous Groundwater Well (Pixley/Porterville 355933119062001)
    ax = axes[1]
    well = df[(df["modality"] == "WELL_HEAD") & (df["station_id"] == "355933119062001") & (df["dt"] >= "2015-01-01")].sort_values("dt")
    if not well.empty:
        ax.plot(well["dt"], well["value"], lw=1.2, color="#1d4ed8", label="USGS 355933119062001 (5.5 km from P056)")
    ax.set_ylabel("Head rel. LSD (m)")
    ax.set_title("USGS Daily Groundwater Depth-to-Water (negative = deeper below land surface)", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel 3: Real USGS SF Tule River Discharge (m^3/s)
    ax = axes[2]
    q = df[(df["modality"] == "STREAMGAGE_Q") & (df["station_id"] == "11204100") & (df["dt"] >= "2015-01-01")].sort_values("dt")
    if not q.empty:
        ax.fill_between(q["dt"], 0.0, q["value"], color="#0284c7", alpha=0.45, label="USGS 11204100 SF Tule River Q")
        ax.plot(q["dt"], q["value"], lw=0.8, color="#0369a1")
    ax.set_ylabel("Discharge (m³/s)")
    ax.set_title("Tule River Surface Inflow (Note 2021-2022 Drought vs. 2023 Atmospheric River Surge)", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Shade frozen temporal holdout windows across all 3 panels
    for a in axes:
        a.axvspan(pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2022-12-31", tz="UTC"), color="#ef4444", alpha=0.09, label="_drought")
        a.axvspan(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC"), color="#22c55e", alpha=0.09, label="_rebound")
    axes[0].text(pd.Timestamp("2021-07-01", tz="UTC"), -150, "Holdout 1:\n2021-22 Drought", fontsize=8, color="#991b1b", ha="center")
    axes[0].text(pd.Timestamp("2023-10-01", tz="UTC"), -150, "Holdout 2:\n2023-24 Wet Rebound", fontsize=8, color="#166534", ha="center")

    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"PLOT_SAVED: {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
