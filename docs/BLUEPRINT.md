# HIMFIRE Technical Research Blueprint

**HIMFIRE: A Spatiotemporal Machine Learning Framework for Forest Fire Prediction and Early Warning in the Indian Himalayan Region**

Status: v0.1 (design frozen for Phase 1). No experiment in this document has been run. Every number marked *estimate* is a planning figure, not a result. Every result in the paper and the app must come from a logged pipeline run (see §12).

Companion documents: [`PRD.md`](PRD.md) (what gets built, milestones, acceptance criteria, app screens) and [`../CLAUDE.md`](../CLAUDE.md) (rules for coding agents working in this repo).

---

## 1. Research framing

### 1.1 Core research question

Can multi-source satellite, meteorological, topographic and vegetation data be integrated into ML and DL models to predict **satellite-observed** forest fire occurrence at 1 km resolution, with 24/48/72 h lead time, in Uttarakhand, and how well do those models transfer between its two divisions, Garhwal (west) and Kumaon (east)?

### 1.2 Headline contribution

*Cross-regional generalisation of multi-source spatiotemporal models for forest fire prediction in the Indian Himalayan Region.* The paper is publishable whichever way the results fall: if deep spatiotemporal models do not beat a well-validated gradient-boosting model, that is a finding.

### 1.3 Hypotheses and how each is tested

Decision rules are fixed **before** any test-set evaluation. "Better" always means a paired block-bootstrap 95% CI of the metric difference that excludes zero (§9.5).

| ID | Hypothesis | Experiment | Primary metric | Decision rule |
|----|-----------|------------|----------------|---------------|
| H1 | Weather + vegetation + terrain beats weather-only | A, ablation A-abl | PR-AUC (temporal test) | CI of PR-AUC(all) − PR-AUC(weather-only) > 0 for the best tabular model |
| H2 | Spatiotemporal DL beats conventional ML | B vs A | PR-AUC (temporal and spatiotemporal test) | CI of PR-AUC(best DL) − PR-AUC(best GBM) > 0 at ≥2 of 3 horizons |
| H3 | Models transfer across regions (Garhwal ↔ Kumaon), with degradation | C | PR-AUC, Brier, ECE | Report transfer gap = in-region − cross-region. H3a "transfers": cross-region PR-AUC CI lower bound > climatology baseline. H3b "degrades": gap CI > 0 |
| H4 | XAI identifies the drivers most associated with fire | SHAP track | Grouped mean \|SHAP\| | Descriptive. Stability required: driver ranking Kendall τ ≥ 0.7 across 5 seeds/folds before any claim |
| H5 | Vegetation dryness history and drought indicators improve early warning | A-abl, B | PR-AUC, recall at fixed alarm budget | CI of (all) − (all minus dryness-history group) > 0 |

### 1.4 What the model predicts (scientific honesty statement)

The target is **satellite-observed active fire detection** (a thermal anomaly seen by VIIRS/MODIS), not ignition. Detection timing is bounded by overpass times (VIIRS ≈ 01:30 and 13:30 local solar time), cloud and canopy obscuration, and minimum detectable fire size. All historical experiments are **hindcasts**: they use observed (reanalysis) weather up to the issue time. An operational forecast would also need NWP weather forecasts; that is out of scope for v1 except for the optional oracle-weather bound (§8.4). The app is a research prototype, not a certified warning system.

---

## 2. Frozen scope

| Parameter | Frozen choice | Notes |
|-----------|---------------|-------|
| Study area | Uttarakhand (UK) only: 13 districts in two divisions, Garhwal and Kumaon | Narrowed from UK + HP on 2026-12-05 to keep data to ~10 GB (`docs/DECISIONS.md`). HP, J&K, Sikkim are extensions (§14) |
| Period | 2012-01-20 → 2025-12-31 | VIIRS S-NPP record starts 2012-01-20. Confirm SP availability for 2025 at download time |
| Modelling season | 1 Feb → 30 Jun each year | Must be confirmed in Phase 1 EDA: report the share of forest-domain detections inside the window. If < 85%, revisit before modelling. All-year run is a sensitivity analysis |
| Spatial resolution | 1 km equal-area grid (§3) | VIIRS 375 m kept for a sensitivity analysis |
| Temporal resolution | Daily, IST calendar day | 00:00–24:00 IST = 18:30 UTC (d−1) → 18:30 UTC (d) |
| Horizons | 24, 48, 72 h | Label definitions in §6 |
| Primary models | XGBoost, LightGBM, CNN-LSTM, ConvLSTM | Plus baselines and LR, RF, MLP, CNN |
| Explainability | SHAP (TreeSHAP for GBMs) | Integrated Gradients for DL as secondary |
| Primary evaluation | Temporal and spatial holdouts | Plus spatiotemporal, cross-regional, seasonal |
| Application | Interactive GIS research dashboard | See PRD §6 |
| Research output | Comparative experimental paper | Plus open repository |

Changes to this table require a dated entry in `docs/DECISIONS.md` (created at first change) with the reason.

---

## 3. Geography and grid

### 3.1 Boundaries

- **Preferred source:** official state boundaries from Survey of India / ISRO Bhuvan, if obtainable in a usable vector format and licence.
- **Fallback:** geoBoundaries (ADM1) or GADM 4.1 ADM1 for Uttarakhand, and ADM2 (districts) for division assignment and app filtering.
- International and disputed boundaries are depicted differently across sources. Uttarakhand borders Nepal and China. The app and paper figures must carry a boundary disclaimer and state the source used. Do not mix sources within one figure.
- Stored as `data/external/boundaries/states.gpkg` and `districts.gpkg` with a `source` and `version` column.

### 3.2 Bounding box

Uttarakhand extent (WGS84): about lon 77.5–81.1 E, lat 28.7–31.5 N. Download bbox with a ~0.2° buffer: **`77.3, 28.5, 81.3, 31.7`** (W, S, E, N). The buffer feeds neighbourhood features and CNN context at the edges.

### 3.3 Grid definition

- **CRS:** custom Albers Equal-Area Conic, called `HIMFIRE-AEA`:
  `+proj=aea +lat_1=29.5 +lat_2=32.5 +lat_0=31 +lon_0=78.3 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs`
  Equal area so that every cell is exactly 1 km², which keeps fire counts and rates comparable across latitude. (UTM would split the area across zones 43N/44N.)
- **Cell size:** 1000 m. Origin snapped to whole kilometres.
- **Grid extent:** one *master* grid covers the original UK + HP bbox (559 × 588 cells, upper-left corner −294,000 m, 281,000 m), so that HP can be added later without changing any cell id. The active region is a window of it. For Uttarakhand (bbox `77.3, 28.5, 81.3, 31.7`), `himfire grid-info` gives 360 rows × 392 columns (141,120 cells) at master offset (row 199, col 196). *Estimate:* ~53,500 cells fall inside the state (area ≈ 53,500 km²); the exact count comes from the boundary file.
- **Cell id:** master id `cell_id = master_row * 588 + master_col` (int32), plus `division` (Garhwal/Kumaon/outside) and `district` attributes.
- Implemented in `src/himfire/grid.py`. Every raster product is resampled onto this grid; nothing is modelled on native grids.

### 3.4 Masks

| Mask | Definition | Use |
|------|-----------|-----|
| `in_state` | Cell centroid inside the Uttarakhand polygon | Evaluation population |
| `division` | Garhwal = Uttarkashi, Chamoli, Rudraprayag, Tehri Garhwal, Dehradun, Pauri Garhwal, Haridwar. Kumaon = Pithoragarh, Bageshwar, Almora, Champawat, Nainital, Udham Singh Nagar | Experiment C regions, stratification |
| `forest_domain` | Tree-cover fraction ≥ 0.30 **and** cropland fraction < 0.20 (ESA WorldCover 2021), elevation < 4500 m | Primary modelling and evaluation domain. Thresholds are config values with a sensitivity analysis (0.1/0.3/0.5) |
| `static_hotspot` | Cells with FIRMS `type ≠ 0` or persistent detections in > 30% of days of any non-season month | Excluded (industrial and other static heat sources) |
| `valid_day` | Day with VIIRS data available (from FIRMS data-availability endpoint) | Days with sensor outages are dropped, not labelled 0 |

The cropland rule matters: the plains districts (for example Udham Singh Nagar and Haridwar) see crop-residue burning in April–May, which would otherwise dominate the positive class with non-forest fires.

---

## 4. Data sources and acquisition plan

All downloaders live in `src/himfire/download/`, read credentials from environment variables (`.env`, never committed), write to `data/raw/<source>/`, are idempotent (skip files that exist with matching size/checksum), and write a manifest (`manifest.json`: request, timestamp, file checksum, software version).

### 4.1 Fire labels: NASA FIRMS

| Item | Choice |
|------|--------|
| Primary label sensor | VIIRS S-NPP 375 m, **standard processing** (`VIIRS_SNPP_SP`), 2012-01-20 → latest SP; NRT (`VIIRS_SNPP_NRT`) only for the most recent months not yet in SP, flagged |
| Secondary / sensitivity | MODIS C6.1 SP (`MODIS_SP`, Terra+Aqua, 1 km); VIIRS NOAA-20 SP (`VIIRS_NOAA20_SP`, from 2018) for a multi-sensor label sensitivity |
| Access | FIRMS Area API: `https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/{SOURCE}/{W,S,E,N}/{DAY_RANGE}/{YYYY-MM-DD}`. `DAY_RANGE` is 1–10, so the 2012–2025 period is ~520 requests per source. Throttle and respect the MAP_KEY transaction quota (check `/mapserver/mapkey_status/`). Check `/api/data_availability/` first. Bulk alternative: FIRMS archive download (email request) for country = India, then clip |
| Credential | `FIRMS_MAP_KEY` |
| Fields kept | latitude, longitude, acq_date, acq_time (UTC HHMM), satellite, instrument, confidence, frp, bright_ti4/ti5 (VIIRS) or brightness/bright_t31 (MODIS), daynight, type (SP only), version |
| Filtering | `type == 0` (presumed vegetation fire); VIIRS confidence ∈ {nominal, high} (low kept for sensitivity); MODIS confidence ≥ 30 (sensitivity: ≥ 50, ≥ 80) |
| Time | Convert acq_date + acq_time (UTC) → IST timestamp → IST calendar day |
| Gridding | Point → cell by projecting to `HIMFIRE-AEA`. Per cell-day: `n_det`, `max_frp`, `any_fire` |

### 4.2 Meteorology: ERA5-Land and ERA5 (Copernicus CDS)

| Item | Choice |
|------|--------|
| Primary | **ERA5-Land hourly** (0.1°, ~9 km), better than ERA5 (0.25°) in steep terrain |
| Supplementary | ERA5 single levels hourly (0.25°) for any variable missing from ERA5-Land; ERA5-Land orography (geopotential) for lapse-rate correction |
| Fire-danger baseline | Copernicus EMS historical fire danger indices (Canadian FWI system: FWI, FFMC, DMC, DC, ISI, BUI), dataset `cems-fire-historical-v1`, system version 4_1, 0.25° grid (~31 km native). Hosted on the **Early Warning Data Store** (`https://ewds.climate.copernicus.eu/api`), not the CDS: same ECMWF login, separate licence acceptance. Licence CC-BY |
| Variables (ERA5-Land) | `2m_temperature`, `2m_dewpoint_temperature`, `total_precipitation`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `volumetric_soil_water_layer_1`, `surface_solar_radiation_downwards`, `skin_temperature`, `surface_pressure` |
| Access | `cdsapi >= 0.7.7`, `~/.cdsapirc` with `url: https://cds.climate.copernicus.eu/api` and `key: <personal access token>`. Accept each dataset's licence on its CDS page once before the first request |
| Request chunking | One request per variable-group × month over the bbox `area = [33.5, 75.3, 28.5, 81.3]` (N, W, S, E), NetCDF output. ~170 months × 2–3 groups |
| Daily aggregation (IST day) | Tmax, Tmean, Tmin; RH min/mean (from T and Td); VPD max; precip sum; wind speed mean and max; wind direction (vector mean); soil moisture mean; SSRD sum. Hourly accumulations (tp, ssrd) in ERA5-Land are accumulated since 00 UTC and must be de-accumulated before summing |
| Downscaling to 1 km | Bilinear interpolation onto the grid; temperature corrected with a fixed lapse rate (−6.5 K/km × (z_cell − z_ERA5)); dewpoint corrected by keeping specific humidity constant, then RH and VPD recomputed. Lapse-rate correction is an ablation (on/off) |
| Credential | `~/.cdsapirc` (or `CDSAPI_URL`, `CDSAPI_KEY`) |

### 4.3 Vegetation and dryness: MODIS (primary) and Sentinel-2 (sub-period)

Sentinel-2 does not cover 2012–2016 (S2A launched mid-2015; surface reflectance over India is reliable from about 2017–2018), so **MODIS is the primary vegetation source** for the full period. Sentinel-2 is used for a 2019–2025 sensitivity study at higher resolution.

| Product (Earth Engine id) | Res. | Use | Leakage rule |
|---------------------------|------|-----|--------------|
| `MODIS/061/MOD09GA`, `MODIS/061/MYD09GA` (daily SR) | 500 m | NDVI, EVI, NDMI (NIR b2 / SWIR b6), NBR (b2/b7); QA-masked (cloud, shadow, snow), backward-looking 8-day best-pixel composite ending on day t | Composite window must end ≤ t |
| `MODIS/061/MOD13A2` (16-day NDVI/EVI) | 1 km | Robust greenness, anomaly vs training-year climatology | Use only the latest composite whose 16-day window ends ≤ t − 1 |
| `MODIS/061/MOD11A1` (daily LST) | 1 km | Day/night LST, LST anomaly (optional feature group) | Day t only if acquisition ≤ issue time |
| `COPERNICUS/S2_SR_HARMONIZED` | 10–20 m | NDVI/NDMI at 20 m aggregated to 1 km (mean, p10), 2019–2025 only, Cloud Score+ masking | Same as MOD09GA |

**Do not use `MCD43A4` (NBAR) without a lag:** its daily value is retrieved from a 16-day window centred on the day, so it contains up to 8 days of future observations. If used, lag by ≥ 9 days.

Access: `earthengine-api` with a registered Cloud project (`EE_PROJECT`). Export per-year multi-band GeoTIFFs already reprojected to `HIMFIRE-AEA` at 1000 m via `Export.image.toDrive`/`toCloudStorage`, with `crs` and `crsTransform` set from the grid definition so the pixels align exactly. Reduce 500 m → 1 km with mean (indices) and fraction-valid (QA) bands.

Terra and Aqua are past their design life and orbits have drifted in recent years. Check data continuity for 2023–2025 in Phase 1. VIIRS vegetation products (`NASA/VIIRS/002/VNP09GA`, `VNP13A1`) are the fallback.

### 4.4 Terrain: Copernicus DEM GLO-30

- Earth Engine `COPERNICUS/DEM/GLO30` (30 m). SRTM (`USGS/SRTMGL1_003`) as fallback and cross-check.
- Compute at 30 m, then aggregate to 1 km: elevation mean/std/min/max; slope mean and p90; aspect as circular mean expressed as northness = cos(aspect), eastness = sin(aspect); terrain ruggedness index (TRI); topographic position index (TPI, 1 km and 5 km windows); heat-load index (from slope, aspect and latitude).

### 4.5 Land cover and fuel

| Layer | Source | Use |
|-------|--------|-----|
| Per-class fractions (tree, shrub, grass, crop, built, bare, snow/ice, water) | ESA WorldCover 10 m, 2020 (`ESA/WorldCover/v100`) and 2021 (`ESA/WorldCover/v200`) | Static fuel features, forest-domain mask |
| Annual land cover | MODIS `MODIS/061/MCD12Q1` (500 m, IGBP) | Time-varying; use year y−1 for season y |
| Tree cover / loss | Hansen Global Forest Change (`UMD/hansen/global_forest_change_2024_v1_12`, verify latest version) | Tree cover 2000, loss year (masking burned/cleared cells, fuel-change covariate) |
| Forest type (pine vs oak vs others) | Candidates: Forest Survey of India forest-type maps; Roy et al. vegetation type map of India (ORNL DAAC). **Availability and licence unverified.** If no reliable open layer exists, forest type is dropped and stated as a limitation | Chir-pine fraction is expected to be a key driver in UK; it is a known gap |
| Canopy height | Global canopy height (e.g. ETH 2020 10 m or Meta 1 m) | Optional fuel-structure proxy |

### 4.6 Human access

| Layer | Source | Feature |
|-------|--------|---------|
| Roads | OpenStreetMap (Geofabrik India extract, single dated snapshot) | Distance to nearest road (any / major) |
| Settlements / built-up | GHSL GHS-BUILT-S and GHS-SMOD (epoch nearest 2015 and 2020) | Distance to settlement, built-up fraction |
| Population | WorldPop 1 km (year matched where available) | Log population density |

The OSM snapshot is from the download date, not historical; this is a stated limitation (roads built after 2012 are treated as always present).

### 4.7 Data volume and storage rules (*estimates*, Uttarakhand only)

| Item | Estimate |
|------|----------|
| FIRMS detections (all sensors) | < 0.1 GB |
| ERA5-Land hourly, Dec–Jun, 2011–2025, bbox | ~2 GB |
| CEMS fire danger (0.25°) | < 0.1 GB |
| Earth Engine exports (MODIS indices daily, season only; terrain, land cover static) | ~3 GB |
| Datacube (in-state + 10 km buffer cells, season days, float16, static layers stored once, Zarr-compressed) | ~3–5 GB |
| **Total** | **~10 GB** |

Rules in `configs/base.yaml → storage`: float16 dynamic channels; only season days in the cube (history months stay in raw files); static layers stored once, not per day; cells beyond the 10 km context buffer dropped; raw files can be deleted after interim files are verified. Tabular training sets are sampled (§7.3) and fit in RAM.

---

## 5. Processing pipeline

```
download/*  →  data/raw/
process/*   →  data/interim/   (each source on the HIMFIRE-AEA 1 km grid, daily, IST)
datacube.py →  data/processed/cube.zarr    dims (time, y, x), one variable per feature
labels.py   →  data/processed/labels.zarr  y_any_h{24,48,72}, y_new_h{24,48,72}
features/build_tabular.py → data/processed/tabular/{split}/*.parquet (sampled cell-days)
```

Rules:

1. **One grid.** Everything is reprojected to the grid in §3.3 with explicit resampling methods: bilinear for continuous weather, mean for reflectance indices and fractions, mode for categorical land cover, sum for counts.
2. **One clock.** All timestamps converted to IST calendar days before aggregation. The issue time for a sample at day t is **23:59 IST on day t**.
3. **Missing data** stays NaN in the cube. Each feature group gets a validity mask channel. Imputation happens inside the model pipeline with statistics fitted on training data only.
4. **Provenance.** Each interim file records source files, code commit and config hash.

---

## 6. Label definition

Let `F[i, d] = 1` if cell *i* has ≥ 1 filtered VIIRS SP detection during IST day *d* (§4.1), else 0. Days that are not `valid_day` are NaN.

**Primary target (any fire), horizon h ∈ {24, 48, 72} h:**

```
Y_any[i, t, h] = max(F[i, t+1], …, F[i, t+k]),   k = h / 24
```

So the 48 h label is "≥ 1 detection in cell i on day t+1 or t+2", which matches the proposal's `t+1 : t+2` definition. A sample is dropped if any day in `t+1 … t+k` is invalid.

**Secondary target (new fire, ignition proxy):**

```
Y_new[i, t, h] = Y_any[i, t, h] · 1[ no detection in the 3×3 neighbourhood of i during t−2 … t ]
```

Why this matters: fires persist for days, so a model can score well on `Y_any` mostly by predicting that burning cells keep burning. `Y_new` measures whether the model anticipates fires that are not already visible. Both are reported; `Y_any` is the headline target per the frozen scope.

**Sensitivity labels:** MODIS-only, VIIRS-including-low-confidence, VIIRS S-NPP + NOAA-20 union (2018+), and 375 m native-resolution labels on a 375 m sub-grid for a small subset.

Expected class balance: strongly imbalanced (positives well under 1% of forest-domain cell-days). The exact rate is reported from Phase 1 EDA, not assumed.

---

## 7. Feature engineering specification

All features for sample (i, t) use only information available by the issue time (23:59 IST, day t). The full list with formulas lives in `configs/features.yaml`, which is the single source of truth; this table is the summary.

### 7.1 Feature groups

| Group | Features | Window |
|-------|----------|--------|
| **W: weather (day t)** | Tmax, Tmean, Tmin, RHmin, RHmean, VPDmax, precip, wind mean/max, wind u/v, SSRD, soil moisture L1 | t |
| **WH: weather history** | precip sum 3/7/14/30 d; consecutive dry days (precip < 1 mm/d); rainfall deficit 14/30 d vs training-year day-of-year climatology; Tmax mean 3/7 d; VPD mean 3/7 d; wind mean 7 d; soil moisture anomaly; days since last ≥ 10 mm rain | t−29 … t |
| **FD: fire danger** | FWI, FFMC, DMC, DC, ISI, BUI (CEMS) | t |
| **V: vegetation state** | NDVI, EVI, NDMI, NBR (latest 8-day composite); MOD13 NDVI | ≤ t |
| **VH: vegetation dryness history** | NDMI change over 16/32 d; NDMI anomaly vs training-year climatology; NDVI anomaly; days since NDMI minimum | ≤ t |
| **T: terrain** | elevation mean/std, slope mean/p90, northness, eastness, TRI, TPI 1/5 km, heat-load index | static |
| **L: land cover / fuel** | WorldCover fractions, MCD12Q1 class (y−1), tree cover 2000, recent forest loss flag, canopy height | static or y−1 |
| **H: human access** | distance to road, distance to settlement, built-up fraction, log population | static |
| **FH: fire history** | detections in cell over last 1/3/7/30 d; detections in 3×3 and 7×7 neighbourhood last 1/3/7 d; days since last detection in cell; same-cell fire frequency in training years (climatology); FRP max last 7 d | ≤ t |
| **C: calendar / location** | day-of-season (sin/cos of DOY), division indicator | — |

`division` is included in within-region experiments and **excluded** in cross-regional Experiment C. Raw lat/lon and `cell_id` are never features (they allow memorisation and break spatial validation).

### 7.2 Derived-variable formulas

- Saturation vapour pressure (kPa): `es(T) = 0.6108 · exp(17.27·T / (T + 237.3))`, T in °C.
- Relative humidity: `RH = 100 · es(Td) / es(T)`.
- VPD (kPa): `VPD = es(T) − es(Td)`.
- Wind speed: `sqrt(u² + v²)`; direction: `atan2(−u, −v)` (meteorological, from-direction).
- NDVI = (NIR − Red)/(NIR + Red); NDMI = (NIR − SWIR1)/(NIR + SWIR1); NBR = (NIR − SWIR2)/(NIR + SWIR2); EVI = 2.5·(NIR − Red)/(NIR + 6·Red − 7.5·Blue + 1).
- Climatologies and anomalies are computed **from training years only** for each split and stored per split.

### 7.3 Sampling for tabular models

The full population (forest-domain cells × season days) is ~10⁸ cell-days. For training tabular models:

- Keep **all positives**.
- Sample negatives at a fixed ratio (default 1:20, config), stratified by division × month × elevation band, with sample weight = 1/sampling rate so weighted statistics stay unbiased.
- Probabilities from models trained on subsampled data are corrected back to the population base rate before calibration: `p = p_s / (p_s + (1 − p_s) / w)`, with w the negative weight.
- **Validation and test sets are never subsampled**: metrics are computed on the full forest-domain population of the held-out space-time.
- No SMOTE or other synthetic oversampling.

### 7.4 Tensors for deep learning

- Input `X ∈ R^{T × C × H × W}`: T ∈ {7, 14, 30} daily steps ending at day t, C = dynamic channels (W, FD, V, FH groups) plus static channels (T, L, H) repeated per step, plus validity masks.
- Patches 64 × 64 cells (64 km), stride 32 for training, sampled with oversampling of patches containing positives (logged, with loss reweighting).
- Output: dense probability maps `[3, H, W]` for 24/48/72 h (multi-head), loss masked to forest-domain, valid cells.
- Normalisation: per-channel mean/std from training years and training area only.
- Inference: sliding window with 50% overlap and centre-weighted blending over the full grid.

---

## 8. Models

### 8.1 Baselines (mandatory, reported in every table)

| ID | Baseline | Definition |
|----|----------|------------|
| B0 | Climatology | Per-cell fire frequency for the label's day-of-season window, from training years, smoothed with a 5 km Gaussian |
| B1 | Persistence | Score = detections in 3×3 neighbourhood over last 3 days (ties broken by B0) |
| B2 | Fire danger | FWI alone; and logistic regression on the six FWI components |
| B3 | Logistic regression | All features, standardised, L2, class-weighted |

A model that does not beat B0 and B1 has no claim to skill.

### 8.2 Tabular models (Experiment A)

| Model | Library | Search space (Optuna, 50 trials, on validation only) |
|-------|---------|------------------------------------------------------|
| Random Forest | scikit-learn | n_estimators 300–1000, max_depth 8–None, min_samples_leaf 1–50, max_features √p–0.5p, class_weight balanced_subsample |
| XGBoost | xgboost (hist) | max_depth 3–10, learning_rate 0.01–0.2, subsample 0.5–1, colsample_bytree 0.5–1, min_child_weight 1–50, reg_lambda 0–10, scale_pos_weight ≈ neg/pos; early stopping on validation PR-AUC |
| LightGBM | lightgbm | num_leaves 15–255, learning_rate 0.01–0.2, feature_fraction 0.5–1, bagging_fraction 0.5–1, min_data_in_leaf 20–500, lambda_l2 0–10 |
| MLP | PyTorch | 3–4 layers, 128–512 units, dropout 0.1–0.4, focal loss |

One model per horizon for tabular models.

### 8.3 Spatiotemporal deep models (Experiment B)

All in PyTorch, sharing the dataset class and training loop (`src/himfire/models/dl/`).

**CNN (spatial only).** Input: last-day stack `C × 64 × 64` plus WH and VH history summary channels. Small U-Net: encoder 32-64-128 channels (3×3 conv, BN, ReLU, max-pool), symmetric decoder with skips, 1×1 head → 3 horizons.

**CNN-LSTM.** Shared 2D CNN encoder applied to every time step (32-64-128, downsampling ×4 to 16 × 16), then an LSTM (hidden 128, 1–2 layers) run independently per spatial location of the 16 × 16 feature map over T steps, then a decoder that upsamples ×4 with skip connections from the last step's encoder features, and a 3-horizon head. This separates "spatial then temporal".

**ConvLSTM.** Encoder (2 conv layers to 64 channels at H/2), 2-layer ConvLSTM (hidden 64, 64, kernel 3×3) over T steps, decoder upsampling to H, 3-horizon head. Spatial and temporal mixing happen jointly inside the recurrent gates.

Training (all DL): AdamW (lr 1e-3, wd 1e-4), cosine schedule with warm-up, batch 16, mixed precision, up to 60 epochs, early stopping on validation PR-AUC (patience 8). Loss: focal loss (α tuned in {0.25, 0.5, 0.75}, γ = 2) vs weighted BCE as a tuned choice. **5 seeds** per configuration; report mean ± sd and use the seed-ensemble for comparison.

Ablations within B: history window T ∈ {7, 14, 30}; with vs without FH channels; with vs without VH channels.

### 8.4 Optional: oracle-weather upper bound

Replace day-t weather with ERA5 weather for days t+1…t+k (perfect forecast). This is deliberately leaky and labelled `oracle` everywhere. Its gap to the hindcast model estimates how much an operational NWP feed could add. It is never mixed into headline tables.

### 8.5 Calibration

Fit isotonic regression (and Platt as comparison) on the **validation** set predictions; apply to test. Report reliability diagrams, Brier score, and expected calibration error (ECE, 15 equal-mass bins).

---

## 9. Leakage-safe validation protocol

### 9.1 Leakage sources and how each is closed

| Leakage source | Mitigation |
|----------------|-----------|
| Temporal autocorrelation (random cell-day split) | **Never** random-split cell-days. All splits are by year and/or spatial block |
| Spatial autocorrelation | Spatial blocks with buffers (§9.3) |
| Future observations in features | Issue-time rule (§5.2): each feature records its availability time; a unit test asserts `availability_time ≤ issue_time` for every feature definition. MCD43A4 banned without lag |
| Label overlap across the split boundary | Drop the last k = 3 days before a temporal boundary from training (embargo) so no training label window overlaps the next split |
| Statistics from test data | Normalisation, imputation values, climatologies, anomaly baselines, sampling rates and calibrators are all fitted on training (or validation, for calibrators) data of the current split only |
| Hyperparameter / threshold selection on test | Test set is evaluated **once** per frozen configuration. Thresholds chosen on validation |
| Receptive-field leakage in DL spatial holdout | Training patches must lie entirely inside training blocks (outside buffers). Buffer ≥ the largest spatial context of any model (CNN receptive field or 7×7 FH neighbourhood) |
| Identifier memorisation | No lat/lon, cell_id or block id as features |

### 9.2 Temporal split (primary)

| Split | Years | Use |
|-------|-------|-----|
| Train | 2012–2020 | Fit |
| Validation | 2021–2022 | Tuning, early stopping, calibration, threshold |
| Test | 2023–2025 | Final, touched once |

After final evaluation, refit on 2012–2022 with frozen hyperparameters for the app's production model (reported separately and never re-scored on 2023–2025 as if independent).

### 9.3 Spatial block cross-validation

- Blocks: 25 × 25 km squares on the grid, clipped to the study area.
- Block size check: in Phase 3, fit an empirical variogram of key features and of the B0 residuals; if the autocorrelation range exceeds 25 km, increase block size to the range. Record the result.
- 5 folds, blocks assigned to balance positive counts and division shares (greedy assignment, fixed seed).
- Buffer: cells within 10 km of a test block are excluded from training in that fold.
- Spatial CV uses training+validation years (2012–2022) for development; reported numbers come from the spatiotemporal combination below.

### 9.4 Other holdouts

- **Spatiotemporal (strictest):** train on train-years × train-blocks, test on test-years × test-blocks.
- **Cross-regional (Experiment C):** train on one division's train years (Garhwal or Kumaon), test on the other division's test years; the in-region test on the same test years gives the transfer gap. Both directions. A "pooled" model trained on all of Uttarakhand is the reference. A 10 km buffer along the division boundary is excluded from training. The two divisions share a climate regime, so this is a weaker test of generalisation than the original cross-state design; the paper must say so.
- **Seasonal / leave-one-season-out:** within 2012–2022, hold out one fire season at a time to measure year-to-year variance (robustness, not a headline metric).

### 9.5 Metrics and statistics

Computed on the full held-out population (forest-domain, valid days, season window):

- Threshold-free: **PR-AUC (headline)**, ROC-AUC, Brier score, ECE.
- At a threshold chosen on validation (maximum F2, since recall matters more for warnings) and at fixed alarm budgets (top 1%, 5%, 10% of cell-days): precision, recall, F1, F2, **false alarms per 1,000 cell-days**, and fire capture rate (share of positives inside the top-k% risk cells).
- Report everything per horizon, per division, and per month.
- Uncertainty: **block bootstrap** (resample 25 km spatial blocks × 7-day time blocks, 1,000 replicates) for 95% CIs; paired bootstrap of metric differences for model comparisons. No DeLong test (assumes independence).
- Multiple comparisons: hypotheses H1, H2, H3b, H5 are the confirmatory tests; everything else is exploratory and labelled so.

---

## 10. Experiments

| Exp | Question | Models | Splits | Horizons | Outputs |
|-----|----------|--------|--------|----------|---------|
| **A** | How well can conventional ML predict future fire occurrence from environmental conditions? | B0–B3, LR, RF, XGBoost, LightGBM, MLP | Temporal; spatiotemporal | 24/48/72 | Table A1 (all metrics), PR curves, reliability diagrams |
| **A-abl** | Value of each data source (H1, H5) | Best GBM | Temporal | 48 (all for final) | Feature-group ablation table: W; W+WH; W+WH+V; W+WH+V+VH; +T; +L; +H; +FH; all; all − each group |
| **B** | Do spatiotemporal DL models beat tabular ML? (H2) | CNN, CNN-LSTM, ConvLSTM | Temporal; spatiotemporal | 24/48/72 | Table B1 vs best A model, window ablation (7/14/30), FH/VH ablation |
| **C** | Do models transfer between Garhwal and Kumaon? (H3) | Best GBM, best DL, B0, B2 | Garhwal→Kumaon, Kumaon→Garhwal, pooled | 48 (primary), 24/72 | Transfer-gap table, per-division calibration, feature-distribution shift (PSI per feature) |
| **X** | Which drivers matter, where and when? (H4) | Best GBM (TreeSHAP); best DL (IG) | Temporal test | 48 | §11 outputs |

Each experiment is a config in `configs/experiments/` and runs with `himfire run-experiment <config>`; outputs are written to `results/<exp>/<run_id>/` with the config, git commit, data manifest hash, metrics JSON and predictions.

---

## 11. Explainability (SHAP) plan

- **Method:** TreeSHAP (interventional, background = 1,000 stratified training samples) on the best XGBoost/LightGBM per horizon. For DL, Integrated Gradients per channel aggregated over space and time, plus channel-permutation importance on the test set.
- **Grouping:** correlated features make single-feature attributions unstable, so the primary reporting unit is the **feature group** (§7.1) and physically meaningful bundles (e.g. "dryness" = VPD + RH + dry-days + NDMI anomaly).
- **Analyses:**
  1. Global importance (mean |SHAP| per feature and per group).
  2. Local explanations for the top-100 highest-risk test cell-days and for false negatives.
  3. Seasonal importance (by month).
  4. Division-wise importance (Garhwal vs Kumaon), linked to Experiment C.
  5. Interactions: SHAP interaction values for humidity × wind × NDMI; wind effect stratified by elevation band; slope dependence plots.
- **Stability gate:** recompute on 5 bootstrap resamples and across spatial folds; only report rankings with Kendall τ ≥ 0.7.
- **Wording rule:** SHAP describes the model's associations, not causes. Paper text must say "associated with higher predicted risk", never "causes".

---

## 12. Reproducibility and integrity rules

1. **No fabricated numbers.** Every metric in the paper, README or app comes from `results/**/metrics.json` written by the pipeline. The app's model-comparison screen reads those files (or the database loaded from them); it has no hard-coded values.
2. Each run records: config, config hash, git commit, data manifest hash, random seeds, package versions (`pip freeze`), hardware.
3. Test-set evaluations are logged in `results/TEST_LOG.md` (append-only: date, config, run id). Re-running a test evaluation after changing a model needs a new log entry and is disclosed in the paper.
4. Seeds fixed for numpy, torch, Python `random`, and the sampler.
5. Raw data is not committed; download scripts and manifests are, so the dataset can be rebuilt.

---

## 13. Limitations to state explicitly

1. Satellite detection bias: small, short or canopy-covered fires and fires under cloud or smoke are missed; omission varies with terrain and season.
2. Detection is not ignition: detection day can lag ignition; overpass timing caps temporal precision.
3. Human ignition dominates in the region; available human-access proxies are coarse and mostly static.
4. Class imbalance and rare-event evaluation instability in small regions or months.
5. Spatial autocorrelation: handled by blocking but not eliminated.
6. Resolution mismatch: ERA5-Land (~9 km) downscaled to 1 km cannot resolve valley-scale weather; the 1 km grid suggests more precision than weather inputs carry.
7. Hindcast vs forecast: observed weather, not forecasts.
8. Static layers (roads, land cover epochs) applied across years.
9. Forest-type data may be unavailable, leaving pine/oak composition unmodelled.
10. MODIS sensor ageing and orbit drift late in the record.
11. Boundary depiction varies by source.

---

## 14. Extensions (out of frozen scope)

- **Himachal Pradesh as a cross-state test region** (bbox preset `hp` already in `configs/base.yaml`; about 12 GB more). This restores the original cross-state version of H3.
- External generalisation test on Jammu & Kashmir or Sikkim (same pipeline, new bbox, test-only).
- Fire spread model for already-detected fires (separate study; do not conflate with occurrence).
- Operational mode with NWP forecasts (e.g. ECMWF open data or GFS) and NRT FIRMS.
- Uncertainty-aware forecasting (deep ensembles, conformal prediction for alarm sets).
- Multi-sensor label fusion including Indian sources (e.g. FSI fire alerts) where accessible.

---

## 15. References to verify and cite

Data: NASA FIRMS (VIIRS 375 m VNP14IMGML, MODIS MCD14ML C6.1); ERA5-Land (Muñoz-Sabater et al., 2021); CEMS fire danger historical; MODIS C6.1 products; Sentinel-2; Copernicus DEM GLO-30; ESA WorldCover; Hansen GFC; GHSL; WorldPop; OpenStreetMap.
Method: Lundberg & Lee (SHAP); Shi et al. 2015 (ConvLSTM); Roberts et al. 2017 (cross-validation for structured data); Lin et al. 2017 (focal loss).
Region: prior forest fire susceptibility and risk studies for Uttarakhand and the wider Indian Himalaya (literature review in Phase 1; record each in `docs/literature.md` with what it did, data, validation, and metric).
