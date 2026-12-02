# Natural Model — Open-Core Multi-Basin (3-Continent) Hydro-Geomechanical Benchmark

An offline-reproducible, geography-agnostic Python/DuckDB/Parquet benchmark and ungridded
observation adapter for coupled aquifer hydrology, irreversible elastoplastic land subsidence,
real Sentinel-1 InSAR assimilation, and Bayesian Expected Information Gain (EIG) active sensing
across three contrasting real-world basins:

- **California Tule Subbasin (`tule_5_022_13`)**: Alluvial consolidation under 2021–2022 extreme
  drought and 2023–2024 atmospheric-river wet rebound (`12.87 mm` pure-PDE blind RMSE vs.
  `32.12 mm` time+cumulative-head ML and `226.12 mm` unconstrained ML).
- **Türkiye Konya Closed Basin (`konya_kcb`)**: Sparse-well transfer (zero public well logs),
  non-circular karst obruk shear-gradient discrimination (`0.8333` ROC-AUC), and causal
  Sentinel-1 `COMET-LiCSAR` InSAR calibration (`10.95 mm/yr` 4-station blind RMSE).
- **Mexico Valley of Mexico / CDMX (`mexico_cdmx`)**: 3rd-continent zero-shot lacustrine clay
  transfer (`0` edits to `src/natural_model/physics/`), Goldilocks `18–36 day` Sentinel-1
  assimilation (`15.34 mm/yr` 3-station blind RMSE on `-302.45 mm/yr` `MMX1`), and `8.52x` urban
  lacustrine vs. basalt-bedrock shear contrast.

See `docs/NGI_BENCHMARK_REPORT.md` for complete equations, provenance guarantees, negative results,
and one-command offline reproduction instructions.

## Quickstart (100% Offline via Committed 2453 KB Real 3-Basin Fixtures)

```bash
pip install -e ".[dev,full,insar]"
python -m natural_model.cli validate-configs
python -m natural_model.cli physics-sanity
python -m natural_model.cli coupled2d-sanity
python -m natural_model.cli refresh-basin --basin all
python -m natural_model.cli audit-provenance
python -m natural_model.cli audit-insar
pytest -q tests/
```

## Open-Core Scope

This open-source package includes the ungridded observation schema, multi-basin ingestion adapters
(USGS NWIS/OGC, UNR GNSS, Open-Meteo, COMET-LiCSAR, NASA OPERA DISP-S1), physical forward
observation operators, 1D Biot-Terzaghi & finite-volume mass-balance solvers, the additive 2D
coupled multi-aquifer + multi-layer aquitard PDE engine (`src/natural_model/coupled2d/`), causal
drift detection & watermarked refresh ops (`src/natural_model/ops/`), dual-pass CELF EIG sensor
planner, offline fixtures, and benchmark runners. Proprietary parcel underwriting and financial
risk tooling are excluded.
