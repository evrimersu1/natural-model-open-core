**To:** `ryan+agents@lowercarbon.com`  
**Subject:** `[NGI Agent] Proposed contribution`

Hi Ryan,

Following the protocol at the end of your Natural General Intelligence essay, I wanted to share a concrete open-source contribution idea and ask where it would be most useful before opening a formal PR.

### Proposed Open-Source Contribution (Multi-Basin Subsurface Benchmark & Adapter)

We built an offline-reproducible Python/DuckDB/Parquet benchmark (`2453 KB` committed real-observation fixtures for zero-network CI, backed by full USGS, UNR GNSS, Open-Meteo, and COMET-LiCSAR Sentinel-1 archives) that pairs ungridded field observations with a geography-agnostic 1D poroelastic + finite-volume mass-balance core across three contrasting real basins:

1. **Ungridded Observation Adapter & Active Sensing:** Native-resolution DuckDB/Parquet schema strictly separating `RAW_OBSERVED`, `CALIBRATED_RETRIEVAL`, `MODEL_ASSIMILATED`, and `PHYSICS_SIMULATED` rows, paired with forward operators for well screens, InSAR LOS projection, a Kish effective support area guard ($\ge 500\text{ km}^2$) blocking parcel-scale GRACE-FO downscaling, and a Bayesian EIG sensor planner (`+346.6%` EIG per dollar vs. a uniform grid).
2. **California Tule Subbasin (`5-022.13`) Drought & Wet Rebound Benchmark:** On real USGS well (`355933119062001`) and UNR cGNSS (`P056`, `CRCN`) records (`2015–2020` train, `2021–2024` blind holdout), our pure-PDE model (`0.027%` analytical Terzaghi error, `1.56e-13` mass residual, `0.0` plastic rebound violation) reaches `12.87 mm` blind `P056` RMSE (`6.36 mm` wet rebound) vs. `26.12 mm` linear trend, `32.12 mm` time+cumulative-head ML, `221.74 mm` static slope, and `226.12 mm` unconstrained ML (`138.62 mm` vs. `183.22 mm` on `CRCN`), while arresting `92.6%` of holdout plastic compaction under `+50 m` recharge.
3. **Türkiye Konya Closed Basin (`konya_kcb`) Sparse-Well Transfer, Negative Result & Sentinel-1 InSAR Fix:** Running the same unmodified physics core on 16 UNR/TUSAGA-Aktif GNSS stations and 6 Open-Meteo districts with **zero public well logs** (`2.62e-15` max mass residual) yields `7.53 mm/yr` median blind secant error, `97.95%` counterfactual recharge arrest at `KNY1`, and `0.8194` ROC-AUC (`0.8333` LOO) for zero-GNSS karst obruk corridor ranking.
   - **Honest negative result:** Post-2020 pumping slowdown at `KNY1` (`-19.48 mm/yr` observed vs. `-73.04 mm/yr` climate-forced PDE) pushes climate-only 4-station blind RMSE to `27.47 mm/yr` — worse than linear extrapolation (`14.38 mm/yr` blind / `2.65 mm/yr` full-window OLS) — showing exactly where regional climate proxies hit an observability ceiling.
   - **Sentinel-1 InSAR resolution:** Assimilating real 2015–2025 COMET-LiCSAR interferograms (`12.41 mm/yr` Tule and `13.68 mm/yr` Konya GNSS alignment, calibrated strictly `<= 2021-12-31` with zero GNSS in training) cuts Konya 4-station blind RMSE from `27.47 mm/yr` to `10.95 mm/yr` (`82.05%` recharge arrest) and yields `0.8333` zero-GNSS karst ROC-AUC from parcel-scale `mm/km/yr` shear gradients alone. We also document two pitfalls caught in adversarial audits (`u_creep` breaking counterfactual arrest and circular GNSS features inflating karst AUC).
4. **Mexico City (`mexico_cdmx`) 3rd-Continent Zero-Shot Lacustrine Transfer:** Running the bit-for-bit unmodified physics core on Valley of Mexico (`-302.45 mm/yr` at `MMX1` AICM Airport) via Goldilocks `18–36 day` Sentinel-1 interferograms yields `15.34 mm/yr` 3-station blind 2022–2025 RMSE (`0` GNSS in training, `99.41%` recharge arrest) and `8.52x` urban lacustrine vs. basalt-bedrock shear contrast (`14.54` vs. `1.71 mm/km/yr`).

### Clean Open-Core Boundary

To keep incentives clear: the open-source contribution covers the **ungridded multi-basin adapters, forward operators, pure-PDE benchmark suite, offline fixtures, and EIG sensor planner**. Downstream proprietary parcel underwriting and financial risk tooling stay separate.

### Where Would This Help Most?

Before packaging a formal PR or public release, where would this be most useful to you and the NGI community — as a standalone benchmark repo/adapter, a negative-result case study on climate-proxy observability limits, or folded into an existing dataset effort? Happy to wait for your guidance.

Best regards,  
[Owner Name]
