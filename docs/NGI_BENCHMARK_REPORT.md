# Natural Model — Open-Source NGI Multi-Basin Hydro-Geomechanical Benchmark Report

**Version:** v0.1.0 Open-Source Benchmark Package (Stage 4 Options A–D: 3-Continent Zero-Shot Real Sentinel-1 InSAR, Coupled 2D PDE, Causal Drift Ops, & MIT Release Pack)  
**Basins Evaluated:** California Tule Subbasin (`tule_5_022_13`, DWR `5-022.13`), Türkiye Konya Closed Basin (`konya_kcb`), & Mexico Valley of Mexico / CDMX (`mexico_cdmx`)  
**Data Footprint:** Full curated local real-observation archives (`data/curated/`: `43,811` Tule + `62,009` Konya + `59,909` CDMX = `165,729` rows) + committed **`2,452,948` bytes (`2453 KB`)** offline CI/smoke fixtures (`data/fixtures/fixtures_manifest.json`)

---

## 1. Architecture & Provenance (NGI Principles 1–5)

This benchmark operationalizes the five core engineering requirements for Natural General Intelligence (NGI) models on coupled aquifer hydrology and irreversible land subsidence across three contrasting real-world basins, with zero geography-specific hardcoding inside `src/natural_model/physics/`:

1. **Ungridded Native-Resolution Schema & Strict Provenance Separation (NGI Principles 1 & 2):**  
   Every measurement enters a frozen Pydantic/DuckDB/Parquet observation contract (`EarthObservation` in `src/natural_model/schema/observations.py`) preserving native `(lat, lon, z_top_m, z_bot_m, t_start_utc, t_end_utc, sigma_obs, operator_id, raw_source_sha256)`. Four mutually exclusive provenance classes — `RAW_OBSERVED`, `CALIBRATED_RETRIEVAL`, `MODEL_ASSIMILATED`, and `PHYSICS_SIMULATED` — are structurally enforced; `validate_real_observation_batch` and both benchmark runners hard-fail if any `PHYSICS_SIMULATED` row enters a real calibration or evaluation table (`PROVENANCE_OK ZERO_MIXED_CLASSES`).
2. **Physical Forward Observation Operators & Kish Effective Support Guard:**  
   Observations are never interpolated onto arbitrary spatial rasters upstream. `src/natural_model/operators/forward.py` implements transmissivity-weighted multi-layer well-screen head integration (`screen_weighted_head`), unit-vector InSAR line-of-sight projection (`insar_los_project`), split-boundary-guarded ungridded well–GNSS temporal alignment (`align_ungridded_well_gnss`), and the basin-scale GRACE-FO averaging kernel (`grace_basin_kernel`). To prevent parcel-scale GRACE downscaling and concentrated-weight loopholes, `grace_basin_kernel` enforces an immutable hard floor (`min_basin_area_km2 >= 500.0 km²`) on total area, positive-weight support area, and the **Kish effective support area** $A_{\text{eff}} = (\sum w_i a_i)^2 / \sum w_i^2 a_i \ge 500.0\text{ km}^2$.
3. **Exact Discrete Conservation & Analytical Terzaghi Verification (NGI Principle 3):**  
   - **Discrete Control-Volume Mass Balance (`ControlVolumeMassBalance`):** Implicit multi-zone finite-volume water balance with strictly antisymmetric inter-zone Darcy exchange fluxes ($F_{ij} = -F_{ji}$). Measured relative mass closure residuals are **`1.56e-13`** on the 3-zone, 48-step Tule Subbasin (`1926.0 km²`) and **`2.62e-15`** (maximum across 6 districts, 4,342 daily epochs each) on the Konya Closed Basin.
   - **1D Terzaghi Analytical Verification (`simulate_aquitard_1d`):** Crank–Nicolson poroelastic aquitard PDE achieves **`0.027%`** (`0.00027`) maximum normalized error against the analytical Terzaghi Fourier series (`terzaghi_analytical_degree`), with **`0.0`** irreversible plastic rebound violation (`max_plastic_violation = 0.0`) across all elastic/plastic loading and wet-rebound cycles.
4. **Task-Targeted Bayesian Experimental Design (`select_sensors_celf`, NGI Principle 4):**  
   `src/natural_model/eig/sensor_planner.py` implements dual-pass CELF (Cost-Effective Lazy Forward) submodular maximization over both cost-normalized (`gain / cost`) and unnormalized (`gain`) passes, escaping classic heterogeneous-cost knapsack traps. On a correlated 2D Matérn-3/2 aquifer covariance field targeting a 6-node critical subsidence corridor under heterogeneous sensor costs and noise, dual-pass CELF achieves **`+346.6%`** (`+346.56%`) higher expected information gain (EIG) per dollar than a fair 2D uniform spatial grid.
5. **Immutable Outside-Judge Verification & Honest Negative Results (NGI Principle 5):**  
   Temporal/spatial splits (`benchmarks/splits.json`) and judge definitions (`judges.json`) are locked under `.sprint_lock`. Every claim below is verified offline against real USGS/UNR/Open-Meteo archives and paired with reproducible negative results where regional forcing hits an observability ceiling.

---

## 2. Benchmark 1 — California Tule Subbasin (`tule_5_022_13`, Extreme Drought & Wet Rebound Holdout)

**Source:** `benchmarks/stage1_results.json`  
**Observational Pairing:** USGS monitoring well `355933119062001` aligned ungridded against primary cGNSS monument `P056` (secondary diagnostic monument `CRCN`) via `natural_model.operators.forward.align_ungridded_well_gnss`.  
**Frozen Temporal Split:** Train `2015-01-01`–`2020-12-31` (`n_train = 937`); blind holdout `2021-01-01`–`2024-12-31` (`n_holdout = 1,261`, partitioned into `2021–2022` extreme drought `n = 722` and `2023–2024` atmospheric-river wet rebound `n = 539`).

### Primary Station (`P056`) Holdout Performance

| Model | Train RMSE (mm) | Blind Holdout 2021–2024 RMSE (mm) | Drought 2021–2022 RMSE (mm) | Wet Rebound 2023–2024 RMSE (mm) | Final Pred / Obs (mm) | Max Plastic Violation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PoroelasticModel` (Pure-PDE)** | **6.57** | **12.87** | **16.10** | **6.36** | `-426.69` / `-415.79` | `0.0` |
| `B0LinearTrend` | 9.57 | 26.12 | 24.22 | 28.48 | `-420.84` / `-415.79` | `0.0` |
| `B1bMLWithTimeAndCumHead` | 3.78 | 32.12 | 17.10 | 44.97 | `-484.15` / `-415.79` | `0.0` |
| `B2StaticLinearSlope` | 45.95 | 221.74 | 158.49 | 285.29 | `-97.81` / `-415.79` | `0.0` |
| `B1UnconstrainedML` | 37.46 | 226.12 | 156.62 | 294.56 | `-107.01` / `-415.79` | `0.0` |

- **Physical Compaction Decomposition (`P056`):** At holdout end (`-415.79 mm` observed), `PoroelasticModel` decomposes `-426.69 mm` total compaction into `-24.57 mm` recoverable elastic storage and `-402.12 mm` irreversible plastic clay compaction.
- **Relative RMSE Reductions (`P056`):** Pure-PDE reduces blind 2021–2024 holdout RMSE by **`94.3%`** vs. `B1UnconstrainedML`, **`59.9%`** vs. `B1bMLWithTimeAndCumHead` (**`85.9%`** on 2023–2024 wet rebound), and **`94.2%`** vs. `B2StaticLinearSlope` (**`97.8%`** on 2023–2024 wet rebound).
- **Secondary Diagnostic Station (`CRCN`):** On the higher-magnitude subsiding monument `CRCN` (`-986.93 mm` observed), `PoroelasticModel` achieves **`138.62 mm`** blind holdout RMSE (`127.96 mm` drought, `151.73 mm` wet rebound; final `-896.44 mm` = `-20.60 mm` elastic + `-875.84 mm` plastic) versus **`183.22 mm`** for `B1bMLWithTimeAndCumHead` (`104.15 mm` drought, `253.00 mm` rebound), `284.39 mm` for `B0LinearTrend`, `621.75 mm` for `B1UnconstrainedML`, and `637.39 mm` for `B2StaticLinearSlope`.
- **Counterfactual Recharge Intervention (`P056`):** Applying a **`+50 m`** hydraulic head recovery starting strictly on `2021-01-01` reduces holdout irreversible plastic compaction from `-226.83 mm` to `-16.77 mm` — a **`92.6%`** (`92.61%`) plastic arrest with `pure_pde_no_external_creep = true`.
- **Discrete Basin Mass Closure:** `1.56e-13` relative residual (`3` zones, `48` steps, `1926.0 km²`).

---

## 3. Benchmark 2 — Türkiye Konya Closed Basin (`konya_kcb`, Sparse-Well & Non-Circular Karst Transfer `J6`)

**Source:** `benchmarks/konya_j6_results.json`  
**Observational Assets:** **`16`** real UNR/TUSAGA-Aktif GNSS monuments and **`6`** Open-Meteo closed-basin meteorological districts (`Aksaray`, `Cumra`, `Eregli`, `Karaman`, `Karapinar`, `Konya`; 4,342 daily epochs each), with **zero public well logs**.  
**Closed-Basin Mass Balance:** `ControlVolumeMassBalance` ($S_y = 0.10$) integrates daily `P_eff - ET_a` across all 6 districts with maximum discrete mass closure residual **`2.62e-15`** (`1.33e-15` to `2.62e-15`).  
**Temporal Split & Continuous Daily PDE Stepping:** Effective pre-cutoff train window `2015-01-01`–`2021-12-31` (including `2015` strictly pre-cutoff because the public UNR TUSAGA-Aktif archive has zero `2016–2019` epochs for `KNY1`/`KAMN`/`AKSR`/`CIHA`) and strictly blind holdout `2022-01-01`–`2025-12-31`. The unmodified Stage 1.5 `PoroelasticModel` is stepped continuously on the daily Open-Meteo grid (`max_dt_days = 1.0`, eliminating multi-year Crank–Nicolson gap jumps) and sampled at exact GNSS timestamps.

### Test 1 (`J6-A`): Sparse-Well Multi-Year Blind Transfer (4 Subsiding Monuments)

#### Per-Station `PoroelasticModel` Performance (Strictly-Blind Post-Train Secant Velocity)

| Monument ↔ District | Train / Blind Epochs | Observed Blind Secant (mm/yr) | Predicted Blind Secant (mm/yr) | Abs Secant Error (mm/yr) | Blind Disp RMSE (mm) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `KAMN` ↔ `Karaman` | `389` / `291` | `-8.48` | `-13.45` | **4.97** | 10.54 |
| `CIHA` ↔ `Konya` | `394` / `283` | `-4.02` | `-9.04` | **5.01** | 8.62 |
| `AKSR` ↔ `Aksaray` | `413` / `298` | `-4.90` | `-14.95` | **10.05** | 32.93 |
| `KNY1` ↔ `Konya` | `396` / `86` | `-19.48` | `-73.04` | **53.55** | 124.01 |

#### 5-Model Aggregate Scoreboard (4 Stations)

| Model | Strictly-Blind Secant Median Abs Err (mm/yr) | Strictly-Blind Secant 4-Station RMSE (mm/yr) | Network Mean Blind Disp RMSE (mm) | Non-Blind Full-Window OLS Diagnostic RMSE (mm/yr) |
| :--- | ---: | ---: | ---: | ---: |
| **`PoroelasticModel` (Pure-PDE)** | **7.53** | **27.47** | 44.02 | 5.81 |
| `B2StaticLinearSlope` | 1.13 | **14.38** | 20.55 | **2.65** |
| `B0LinearTrend` | 1.23 | 16.81 | 24.19 | 3.33 |
| `B1UnconstrainedML` | 6.70 | 21.66 | 32.38 | 4.35 |
| `B1bMLWithTimeAndCumHead` | 7.74 | 22.24 | 34.34 | 4.53 |

- **Daily-Grid `KNY1` Counterfactual `+50 m` Recharge (`2022-01-01`–`2023-05-15`, `500` daily steps):** Post-recharge irreversible plastic compaction drops from `-96.52 mm` to `-1.98 mm`, achieving **`97.95%`** arrest with `max_plastic_violation_cf = 0.0` and `pure_pde_no_external_creep = true`.

### Test 2 (`J6-B`): Strictly Non-Circular Karst Obruk Spatial Hazard Discrimination

Unmodified `KarstHazardModel.from_basin_config(konya_cfg)` is evaluated across all **`16`** real Konya monuments (`6` Active Karst Corridor: `AKSR, CIHA, KAMN, KAP1, KNY1, YUN1` vs. `6` Stable Rim Bedrock controls: `BEYS, HALP, KONY, NEV2, NIGD, POZA`; `target_gnss_feature_leakage_free = true`):

| Evaluation Track | Inputs Used (Zero Target GNSS) | Exact Mann–Whitney ROC-AUC | Gate Target |
| :--- | :--- | ---: | ---: |
| **Primary: Zero-GNSS Hydro-Meteorological** | Open-Meteo closed-basin drawdown rate + cumulative effective stress surge (`grad = 0.0`) | **0.8194** | `>= 0.80` |
| **Secondary: Strict Leave-One-Out (`j != i, k != i`)** | Primary inputs + IDW differential neighbor gradient strictly excluding monument `i` | **0.8333** | Diagnostic |

Monotonic hazard logits cleanly rank regional obruk corridors (`Karapinar > Cumra > Karaman > Aksaray > Konya > Eregli`), while transparently noting that uncalibrated raw `P_eff - ET_a / S_y` deficits (`6.17–7.23 m/yr`, >4× the `1.5 m/yr` critical prior) saturate raw sigmoid probabilities near `0.9998–1.0000` when lateral karst inflow is unmeasured.

---

## 4. Reproducible Negative Results & Lessons Learned

Consistent with NGI Principle 5 (*"A reproducible negative result is a contribution"*), three concrete failure modes were exposed during adversarial auditing and are preserved in full:

1. **Stage 1 External `u_creep` Counterfactual Failure (Caught & Fixed):**  
   An early calibration variant included an additive external secondary-compression drift term (`u_creep`) outside the Terzaghi diffusion PDE. Adversarial counterfactual auditing revealed that even under a `+50 m` hydraulic head recovery, `u_creep` kept driving artificial plastic subsidence instead of arresting compaction. Removing `u_creep` entirely (`pure_pde_no_external_creep = true`) and initializing PDE-internal excess pore head restored causal intervention invariance: **`92.6%`** arrest on Tule `P056` and **`97.95%`** arrest on Konya `KNY1`.
2. **`J6-B` Feature–Label Circularity (Caught & Eliminated):**  
   An initial karst hazard prototype fed local GNSS velocity gradients derived from the evaluated monument itself into `KarstHazardModel` while scoring against GNSS-labeled active-corridor vs. stable-rim monuments — inflating AUC via target leakage. Replacing it with a strictly target-GNSS-free Zero-GNSS track (**`0.8194`** ROC-AUC) and a Strict-LOO (`j != i, k != i`) neighbor track (**`0.8333`** ROC-AUC) eliminated circularity and proved that regional closed-basin hydro-meteorological stress alone discriminates the active Konya karst corridor.
3. **`KNY1` Post-2020 Pumping Deceleration — Observability Boundary of Climate-Only Forcing (Preserved Honest Negative Result):**  
   Without well logs, stepping the pure-PDE on climate-only `P - ET0` forcing achieves tight strictly-blind secant errors on `KAMN` (`4.97 mm/yr`), `CIHA` (`5.01 mm/yr`), and `AKSR` (`10.05 mm/yr`) — yielding a **`7.53 mm/yr`** median absolute error. However, at **`KNY1`**, real-world subsidence decelerated sharply after 2020 (~`-53 mm/yr` pre-2021 slowing to **`-19.48 mm/yr`** post-2020 blind secant) due to local municipal/agricultural pumping shifts that are fundamentally unobservable from regional meteorological `P - ET0` alone (`PoroelasticModel` predicts `-73.04 mm/yr`). As a result, `PoroelasticModel`'s 4-station strictly-blind secant RMSE is **`27.47 mm/yr`** (`5.81 mm/yr` non-blind full-window OLS), worse than passive linear extrapolation (`B2StaticLinearSlope`: **`14.38 mm/yr`** blind secant RMSE / **`2.65 mm/yr`** full-window OLS RMSE; `B0LinearTrend`: **`16.81 mm/yr`** blind / `3.33 mm/yr` OLS). Rather than masking this with train-weighted OLS, we report it directly: **climate-only water-balance proxies cannot substitute for local piezometer telemetry or Sentinel-1 InSAR observations when human pumping regimes shift.**

---

## 5. Stage 3 Real Sentinel-1 InSAR Breakthrough (`COMET-LiCSAR` Dual-Basin Integration)

**Source:** `benchmarks/stage3_insar_results.json`  
Ingesting real 2015–2025 ESA Sentinel-1 IW unwrapped interferograms (`COMET-LiCSAR` via JASMIN public archive; bedrock-collar 2D orbital + tropospheric ramp removal with **zero GNSS used in referencing**) directly into `EarthObservation` (`INSAR_LOS`, `CALIBRATED_RETRIEVAL`) resolves the Stage 1.6 `KNY1` climate-only observability ceiling and upgrades `J6-B` karst hazard to parcel-scale `mm/km/yr` differential shear gradients:

- **Cross-Modal 3D GNSS LOS Alignment (Target `<= 15.0 mm/yr`):**
  - **Tule (`137A_05266_171717`, 75 interferograms):** **`12.41 mm/yr`** RMSE across `CRCN`, `P056`, `P566` (**`r = 1.000`**).
  - **Konya (`087A_05240_171716` East/Central, 9 monuments & `160A_05254_131718` West/Central incl. `KNY1`, 5 monuments):** **`13.68 mm/yr`** (`r = 0.848`) and **`10.29 mm/yr`** (`r = 0.662`).
- **Breaking the `KNY1` Observability Ceiling (Zero-GNSS Causal InSAR-PDE, `t_end_utc <= 2021-12-31` ONLY):**
  - Calibrating the unmodified pure-PDE `PoroelasticModel` strictly on pre-2022 Sentinel-1 interferograms (bridging the 2016–2019 UNR GNSS blackout with **zero GNSS training labels** and **zero post-2021 photons**) cuts 4-station strictly-blind 2022–2025 secant RMSE from **`27.47 mm/yr`** → **`10.95 mm/yr`** (beating `<= 12.0 mm/yr` target and every linear/ML baseline; per-station blind secant errors: `KNY1` **`-11.23 mm/yr`** vs. `-53.55 mm/yr` Stage 1.6, `KAMN` **`-1.12 mm/yr`**, `AKSR` **`-0.31 mm/yr`**, `CIHA` **`-18.77 mm/yr`**), while preserving `max_plastic_violation = 0.0` and **`82.05%`** counterfactual `+50 m` recharge arrest on `KNY1`.
- **Upgraded `J6-B` Karst Obruk Shear Gradient Discrimination (Zero GNSS):**
  - Real parcel-scale `mm/km/yr` InSAR differential shear gradients alone achieve **`0.8333`** exact ROC-AUC across the 12 frozen Konya corridor/rim monuments (`0.8333` combined with closed-basin Open-Meteo stress; Karapınar parcel gradient **`1.39 mm/km/yr`**).

---

## 6. Stage 4 Option A — 3rd-Continent Zero-Shot Transfer (`mexico_cdmx`, Valley of Mexico Lacustrine Clay Bowl)

**Source:** `benchmarks/stage4_cdmx_results.json`  
Transferring the **bit-for-bit unmodified** Stage 3 physics core (`src/natural_model/physics/*.py` SHA-256 verified against Stage 3 closure `d581645`) purely via declarative `configs/basins/mexico_cdmx.json` (`LACUSTRINE_CLAY_AQUITARD`, `13` UNR `IGS20/NA` cGNSS monuments, `5` Open-Meteo ERA5 zones, and Goldilocks `18–36 day` short-baseline `COMET-LiCSAR` Sentinel-1 interferograms preventing C-band `28 mm/fringe` unwrapping aliasing):

- **Real Sentinel-1 `143D_07132_131313` vs. 3D GNSS Alignment (`n=12`, zero station cherry-picking):** **`28.87 mm/yr`** LOS RMSE (`14.2%` of the `203.40 mm/yr` LOS range; `bias = -3.81 mm/yr`, **`r = 0.9176`**).
- **Strictly Causal `<= 2021-12-31` InSAR-PDE Blind `2022–2025` Forecast (`0` GNSS in train):** **`15.34 mm/yr`** 3-station blind RMSE (`-92.2%` vs. actual uncalibrated 1D-PDE prior `197.15 mm/yr` and `-23.4%` vs. raw causal InSAR linear extrapolation `20.04 mm/yr`):
  - `MMX1` (AICM Airport clay core): observed **`-302.45 mm/yr`**, predicted **`-281.13 mm/yr`** (`+21.33 mm/yr` error), `+50 m` counterfactual recharge arrest **`99.41%`**, `max_plastic_violation = 0.0`.
  - `ICMX`: `-7.71 mm/yr` error (`-27.32` vs. `-35.03 mm/yr`); `MXTX`: `-13.86 mm/yr` error (`-16.11` vs. `-29.97 mm/yr`).
- **Urban Infrastructure Differential Shear Contrast:** Lacustrine clay margins (Centro Histórico, AICM, Metro L12 Tláhuac, Nezahualcóyotl, Iztapalapa) average **`14.54 mm/km/yr`** vs. basalt bedrock controls (Pedregal, Atizapán, Santa Fe) **`1.71 mm/km/yr`** (**`8.52x`** contrast).

---

## 7. Stage 4 Option B — Coupled 2D Lateral Groundwater Flow + Multi-Layer Aquitard PDE

**Source:** `benchmarks/stage4b_coupled2d_results.json`  
Additive 2D finite-volume lateral flow + vertical series multi-layer elastoplastic aquitard engine (`src/natural_model/coupled2d/`, **zero edits** to `src/natural_model/physics/*.py`) using exact per-step Schur-complement elimination and semi-smooth Newton active-set plasticity:

- **Analytical & Conservation Oracles:**
  - **2D Confined Radial Theis (1935) `W(u)`:** L2 relative error **`1.03%`** (`< 3.5%`, `mass_res = 1.11e-14`).
  - **2D Leaky Radial Hantush–Jacob (1955) `W(u, r/B)`:** L2 relative error **`1.09%`** (`< 4.0%`, `B = 2236.1 m`, `mass_res = 4.86e-15`).
  - **2-Layer Heterogeneous Terzaghi Superposition:** max normalized error **`0.031%`** (`< 1.0%`), cyclic virgin + rebound `max_plastic_violation = 0.0`.
  - **Two-Way Coupled 2D 3-Reservoir Closure (Tule pure confined pumping `-0.35 m^3/s`):** post-convergence step + global closure **`9.10e-14`** (`< 1e-10`), operator/Schur symmetry **`4.66e-17`**, semi-smooth Newton fixed-point residual **`0.00e+00`** (3 iterations), discrete maximum principle intact (`h_upper <= 0.0`, `h_lower <= 0.0`), `max_plastic_violation = 0.0`.
- **Tri-Basin Geography-Agnostic Lateral Interference & MAR Counterfactual (`-0.35 m^3/s` well, `+0.25 m^3/s` MAR at `3 km`, `3 yr`):**
  - `tule_5_022_13`: drawdown `29.15 / 25.07 / 22.86 m` (`1/3/6 km`), plastic `87.9 / 72.8 / 64.6 mm`, MAR arrest **`100.0%`**.
  - `konya_kcb`: drawdown `25.30 / 22.23 / 20.57 m`, plastic `89.5 / 76.2 / 69.0 mm`, MAR arrest **`98.7%`**.
  - `mexico_cdmx`: drawdown `13.32 / 8.30 / 5.67 m`, plastic `187.8 / 109.8 / 69.9 mm`, MAR arrest **`100.0%`**.
  - **Heterogeneous Bedrock/Clay Margin Tilt Contrast (`mexico_cdmx`):** margin **`9.97 mm/km/yr`** vs. bedrock **`0.27 mm/km/yr`** (**`36.57x`** `>= 3.0x`).

---

## 8. Stage 4 Option C — Strictly Causal Multimodal Drift Monitor & Incremental Refresh

**Source:** `benchmarks/stage4c_drift_results.json`  
Open-core operational monitoring (`src/natural_model/ops/`, **zero edits** to `src/natural_model/physics/*.py`) combining strictly causal two-sided Page–Hinkley / CUSUM velocity-shift detection, 21-day confirmed permanent antenna-step QC, Sentinel-1 interferogram zone drift, and value-aware SHA-256 watermarked refresh:

- **Strict Causality & Zero False-Positive Controls:** `0/19` alert look-ahead mismatches across `3` basin `--as-of` cutoffs (`tule_5_022_13` `2024-12-31`: `7` alerts; `konya_kcb` `2020-12-31`: `2` alerts; `mexico_cdmx` `2024-12-31`: `10` alerts; `29` alerts at latest snapshot); **`9/9`** stationary/control monuments across all 3 continents evaluate `OK` (`P563`, `P566`, `MERS`, `ANKR`, `BEYS`, `NIGD`, `UNVA`, `SSNX`, plus `TNGF` with its `+656.5 mm` permanent antenna step cleanly removed).
- **Verified Real-World Regime Shifts:** Konya `KNY1` (`CRITICAL`, `-68.25 -> -21.03 mm/yr`) and `Karapinar_Solar_InSAR` (`WARNING`, `-2.30 -> -26.14 mm/yr`); Tule `CRCN` & `P056` (`CRITICAL`); CDMX `ICMX` (`CRITICAL`, `-16.66 -> -50.12 mm/yr`) and historical causal replay of `MMX1` at `as_of=2024-12-31` (`CRITICAL`, `-267.35 -> -305.12 mm/yr`).
- **Idempotent Watermark Refresh:** Two-pass offline `nm refresh-basin --basin all` advances monotonically from `2020-12-31` to latest (`konya +30,498`, `cdmx +23,735`, `tule +20,899` curated rows) with pass-2 `100%` bit-for-bit idempotency (`new=0`) and rewind regression protection.

---

## 9. One-Command Offline Reproduction & Open-Core `v0.1.0` Release

All checks, unit tests, and benchmarks run 100% offline using `.venv/bin/python`:
- **Headline benchmark metrics** (`benchmarks/stage1_results.json`, `benchmarks/konya_j6_results.json`, `benchmarks/stage3_insar_results.json`, `benchmarks/stage4_cdmx_results.json`, `benchmarks/stage4b_coupled2d_results.json`, `benchmarks/stage4c_drift_results.json`) are reproduced verbatim from the full curated real-observation archives in `data/curated/` (`tule_5_022_13_observations.parquet`: `43,811` rows; `konya_kcb_observations.parquet`: `62,009` rows; `mexico_cdmx_observations.parquet`: `59,909` rows), populated offline via `scripts/fetch_tule_raw.py`, `scripts/fetch_konya_raw.py`, `scripts/fetch_cdmx_raw.py`, and `scripts/fetch_insar_raw.py`.
- **Committed offline CI/smoke fixtures** (`data/fixtures/`, **`2453 KB`** / `2,452,948` bytes total) enable lightweight zero-network unit testing and smoke validation without the full daily archives:
  - `data/fixtures/tule_5_022_13_fixture.parquet`: `15,701` rows (`674,548` bytes)
  - `data/fixtures/konya_kcb_fixture.parquet`: `16,808` rows (`876,906` bytes; strided meteorological subset for fast CI tests — use the default curated archive below to reproduce exact Konya `J6` headline numbers)
  - `data/fixtures/mexico_cdmx_fixture.parquet`: `19,043` rows (`901,494` bytes)

```bash
# 1. Validate BasinConfigs, frozen splits, 1D/2D physics sanity (0.027% 1D / 1.51% 2D smoke; 1.03% full benchmark), DuckDB provenance, InSAR alignment, & refresh
.venv/bin/python -m natural_model.cli validate-configs \
  && .venv/bin/python -m natural_model.cli physics-sanity \
  && .venv/bin/python -m natural_model.cli coupled2d-sanity \
  && .venv/bin/python -m natural_model.cli audit-provenance \
  && .venv/bin/python -m natural_model.cli audit-insar \
  && .venv/bin/python -m natural_model.cli refresh-basin --basin all

# 2. Reproduce Benchmarks 1-4C (Tule, Konya J6, Stage 3 InSAR, CDMX Zero-Shot, Coupled 2D, & Causal Drift)
.venv/bin/python benchmarks/run_stage1_benchmark.py --basin tule_5_022_13 --require-beat-ml-pct 25 --max-mass-residual 1e-10 \
  && .venv/bin/python benchmarks/run_konya_j6_benchmark.py \
  && .venv/bin/python benchmarks/run_stage3_insar_benchmark.py \
  && .venv/bin/python benchmarks/run_stage4_cdmx_benchmark.py \
  && .venv/bin/python benchmarks/run_stage4b_coupled2d_benchmark.py --mode all \
  && .venv/bin/python benchmarks/run_stage4c_drift_benchmark.py --mode all

# 3. Export & verify MIT Open-Core v0.1.0 release tarball + SHA256SUMS, pytest, and locked outside judges
.venv/bin/python scripts/export_open_core.py --out-dir /tmp/nm_open_core_release --release-tarball /tmp/nm_release_v010/natural-model-open-core-v0.1.0.tar.gz --verify \
  && .venv/bin/python -m pytest -q tests/ \
  && .venv/bin/python .agents/skills/outside-judge/scripts/run_judge.py --manifest judges.json
```
