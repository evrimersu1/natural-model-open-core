"""Watermark-Tracked Incremental Basin Refresh & Offline Snapshot Replay (Stage 4 Option C).

Provides deterministic, idempotent basin refresh state management:
  - `mode="offline_replay"` (default): 100% offline inside the sandbox, replays
    curated/fixture Parquet snapshots up to `--as-of YYYY-MM-DD`, verifies strict
    provenance (`audit_curated_parquet` + zero `PHYSICS_SIMULATED`), updates the
    per-basin watermark JSON, and evaluates causal GNSS + InSAR drift alerts.
  - `mode="live"` (opt-in): invokes the basin's incremental raw fetcher script,
    rebuilds curated Parquet with `.sha256` verification, and runs the identical
    watermark & drift evaluation pipeline.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from natural_model.ingest.store import audit_curated_parquet, build_curated_parquet_for_basin
from natural_model.ops.drift import BasinDriftReport, detect_basin_drift
from natural_model.schema import load_basin_config


@dataclass(frozen=True)
class BasinWatermark:
    """Persistent deterministic watermark for one basin's observation store."""

    basin_id: str
    source_parquet: str
    as_of_utc: int
    as_of_iso: str
    n_rows: int
    n_stations: int
    max_t_end_utc_by_modality: dict[str, int]
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "source_parquet": self.source_parquet,
            "as_of_utc": self.as_of_utc,
            "as_of_iso": self.as_of_iso,
            "n_rows": self.n_rows,
            "n_stations": self.n_stations,
            "max_t_end_utc_by_modality": dict(sorted(self.max_t_end_utc_by_modality.items())),
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class RefreshReport:
    """Outcome of one incremental basin refresh + causal drift audit."""

    basin_id: str
    mode: str
    watermark: BasinWatermark
    previous_n_rows: int
    new_rows_ingested: int
    idempotent_no_op: bool
    provenance_violations: tuple[str, ...]
    drift_report: BasinDriftReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "mode": self.mode,
            "watermark": self.watermark.to_dict(),
            "previous_n_rows": self.previous_n_rows,
            "new_rows_ingested": self.new_rows_ingested,
            "idempotent_no_op": self.idempotent_no_op,
            "provenance_violations": list(self.provenance_violations),
            "drift_report": self.drift_report.to_dict(),
        }


def parse_as_of_utc(as_of: str | int | None) -> int | None:
    """Parse an ISO date (`YYYY-MM-DD` or ISO-8601) or epoch seconds into UTC end-of-day epoch."""
    if as_of is None:
        return None
    if isinstance(as_of, int):
        return as_of
    s = str(as_of).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.fromisoformat(s).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        return int(dt.timestamp())
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _resolve_basin_parquet(repo_root: Path, basin_id: str) -> Path:
    curated = repo_root / "data/curated" / f"{basin_id}_observations.parquet"
    if curated.exists():
        return curated
    fixture = repo_root / "data/fixtures" / f"{basin_id}_fixture.parquet"
    if fixture.exists():
        return fixture
    raise FileNotFoundError(f"No curated or fixture Parquet found for basin {basin_id!r}.")


def _fingerprint_dataframe(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 over sorted `(obs_id, modality, t_start_utc, t_end_utc, value, raw_source_sha256)`."""
    h = hashlib.sha256()
    if df.empty:
        h.update(b"EMPTY")
        return h.hexdigest()
    cols = [
        c
        for c in ("obs_id", "modality", "t_start_utc", "t_end_utc", "value", "raw_source_sha256")
        if c in df.columns
    ]
    ordered = df[cols].sort_values(cols, kind="mergesort")
    val_idx = cols.index("value") if "value" in cols else -1
    for row in ordered.itertuples(index=False, name=None):
        if val_idx >= 0:
            parts = [f"{x:.9g}" if idx == val_idx else str(x) for idx, x in enumerate(row)]
        else:
            parts = [str(x) for x in row]
        h.update("|".join(parts).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _live_fetch_basin(repo_root: Path, basin_id: str) -> None:
    """Invoke the basin's idempotent raw fetcher script (opt-in `--live` mode only)."""
    fetch_scripts = {
        "tule_5_022_13": repo_root / "scripts/fetch_tule_raw.py",
        "konya_kcb": repo_root / "scripts/fetch_konya_raw.py",
        "mexico_cdmx": repo_root / "scripts/fetch_cdmx_raw.py",
    }
    script = fetch_scripts.get(basin_id)
    if script is not None and script.exists():
        subprocess.run([sys.executable, str(script)], cwd=str(repo_root), check=True)
    build_curated_parquet_for_basin(repo_root, basin_id)


def refresh_basin(
    repo_root: Path,
    basin_id: str,
    *,
    state_dir: Path,
    mode: str = "offline_replay",
    as_of_utc: int | None = None,
    allow_rewind: bool = False,
) -> RefreshReport:
    """Refresh one basin watermark, verify provenance, and run causal drift monitoring."""
    if mode not in ("offline_replay", "live"):
        raise ValueError(f"Unsupported refresh mode {mode!r}; expected 'offline_replay' or 'live'.")

    cfg_path = repo_root / "configs/basins" / f"{basin_id}.json"
    cfg = load_basin_config(cfg_path)

    if mode == "live":
        _live_fetch_basin(repo_root, cfg.basin_id)

    parquet_path = _resolve_basin_parquet(repo_root, cfg.basin_id)
    prov_rep = audit_curated_parquet(parquet_path)
    violations = tuple(prov_rep["violations"])
    if violations:
        raise ValueError(f"Provenance audit failed for {cfg.basin_id}: {violations}")

    df = pd.read_parquet(parquet_path)
    if as_of_utc is not None:
        df = df[df["t_end_utc"].astype(float) <= float(as_of_utc)].copy()
        eff_as_of = int(as_of_utc)
    else:
        eff_as_of = int(df["t_end_utc"].max()) if not df.empty else 0

    max_by_mod: dict[str, int] = {}
    if not df.empty:
        for mod, g in df.groupby(df["modality"].astype(str)):
            max_by_mod[str(mod)] = int(g["t_end_utc"].max())

    content_hash = _fingerprint_dataframe(df)
    wm = BasinWatermark(
        basin_id=cfg.basin_id,
        source_parquet=str(parquet_path.relative_to(repo_root)),
        as_of_utc=eff_as_of,
        as_of_iso=datetime.fromtimestamp(eff_as_of, tz=timezone.utc).strftime("%Y-%m-%d")
        if eff_as_of > 0
        else "1970-01-01",
        n_rows=int(len(df)),
        n_stations=int(df["station_id"].nunique()) if not df.empty else 0,
        max_t_end_utc_by_modality=max_by_mod,
        content_sha256=content_hash,
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    wm_path = state_dir / f"{cfg.basin_id}_watermark.json"
    prev_n_rows = 0
    prev_hash: str | None = None
    prev_as_of: int | None = None
    if wm_path.exists():
        prev_data = json.loads(wm_path.read_text(encoding="utf-8"))
        prev_n_rows = int(prev_data.get("n_rows", 0))
        prev_hash = str(prev_data.get("content_sha256", ""))
        if "as_of_utc" in prev_data:
            prev_as_of = int(prev_data["as_of_utc"])
        if prev_as_of is not None and wm.as_of_utc < prev_as_of and not allow_rewind:
            raise ValueError(
                f"Watermark regression blocked for {cfg.basin_id}: requested as_of={wm.as_of_iso} "
                f"({wm.as_of_utc}) precedes persisted watermark {prev_data.get('as_of_iso')} ({prev_as_of}). "
                "Pass allow_rewind=True to intentionally replay an earlier snapshot."
            )

    idempotent_no_op = prev_hash == wm.content_sha256 and prev_n_rows == wm.n_rows
    new_rows = 0 if idempotent_no_op else max(0, wm.n_rows - prev_n_rows)

    # Atomic-style deterministic JSON persistence
    wm_path.write_text(json.dumps(wm.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Derive basin centroid as an automatic geography-agnostic InSAR monitoring zone
    b = cfg.bbox_wgs84
    centroid_lat = 0.5 * (float(b.min_lat) + float(b.max_lat))
    centroid_lon = 0.5 * (float(b.min_lon) + float(b.max_lon))
    drift_rep = detect_basin_drift(
        df,
        cfg.basin_id,
        as_of_utc=eff_as_of,
        insar_zones=[(f"{cfg.basin_id}_basin_core", centroid_lat, centroid_lon)],
    )

    return RefreshReport(
        basin_id=cfg.basin_id,
        mode=mode,
        watermark=wm,
        previous_n_rows=prev_n_rows,
        new_rows_ingested=new_rows,
        idempotent_no_op=idempotent_no_op,
        provenance_violations=violations,
        drift_report=drift_rep,
    )


def refresh_all_basins(
    repo_root: Path,
    *,
    state_dir: Path,
    mode: str = "offline_replay",
    as_of_utc: int | None = None,
    allow_rewind: bool = False,
) -> list[RefreshReport]:
    """Refresh every declaratively configured basin in `configs/basins/*.json`."""
    cfg_dir = repo_root / "configs/basins"
    basin_ids = sorted(p.stem for p in cfg_dir.glob("*.json"))
    return [
        refresh_basin(
            repo_root,
            bid,
            state_dir=state_dir,
            mode=mode,
            as_of_utc=as_of_utc,
            allow_rewind=allow_rewind,
        )
        for bid in basin_ids
    ]
