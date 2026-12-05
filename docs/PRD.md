# HIMFIRE Product Requirements Document

**Product:** HIMFIRE, Himalayan Fire Intelligence and Risk Evaluation
**Version:** v0.1 (planning). Nothing here has been built or measured yet.
**Science spec:** [`BLUEPRINT.md`](BLUEPRINT.md). Where the two disagree, BLUEPRINT wins on science and this document wins on product scope.

---

## 1. Goals

1. A reproducible research pipeline that rebuilds the HIMFIRE dataset from public sources and runs Experiments A, B, C and the SHAP track end to end from configs.
2. A comparative experimental paper whose every number comes from a logged run.
3. A research dashboard that shows predictions, environmental context, model comparison and explanations, all read from pipeline outputs.
4. An open repository a reviewer can clone, download data into with their own credentials, and reproduce.

### Non-goals (v1)

- Operational or emergency fire warnings, alerts, SMS or notifications.
- Fire-spread simulation.
- Regions beyond Uttarakhand and Himachal Pradesh.
- Real-time ingestion of NRT data and NWP forecasts (designed for, not built).
- User accounts or multi-tenant features.

## 2. Users

| User | Need |
|------|------|
| Researcher (Sam, primary) | Run experiments, inspect results, generate paper figures |
| Paper reviewer | Verify reproducibility and that numbers trace back to runs |
| Forest / disaster-management reader | Browse historical risk maps and drivers; understand limitations |
| Student or collaborator | Extend to new regions or models from configs |

## 3. Functional requirements: pipeline

| ID | Requirement | Acceptance criterion |
|----|-------------|----------------------|
| P1 | Grid builder creates the 1 km HIMFIRE-AEA grid and masks | `himfire grid build` writes `grid.nc` with `cell_id`, `state`, `forest_domain`; unit tests pass for cell area = 1 km² and id round-trip |
| P2 | FIRMS downloader for VIIRS_SNPP_SP, MODIS_SP, VIIRS_NOAA20_SP over bbox and period | Idempotent; re-running downloads nothing new; manifest written; respects DAY_RANGE ≤ 10 and quota |
| P3 | ERA5-Land / ERA5 / CEMS-FWI downloader via `cdsapi` | Monthly requests; resumable; manifest written |
| P4 | Earth Engine exporters for MODIS, S2, DEM, WorldCover, MCD12Q1, Hansen | Exports aligned to grid `crsTransform`; checked by a pixel-alignment test against `grid.nc` |
| P5 | Static layer builder (OSM roads, GHSL, WorldPop) | Distance rasters on grid |
| P6 | Daily processors to IST day on grid | Unit tests for UTC→IST day boundaries and ERA5 de-accumulation |
| P7 | Datacube assembler | `cube.zarr` with dims (time, y, x); every variable has `units`, `source`, `availability_lag_days` attrs |
| P8 | Label builder (`y_any`, `y_new`, 24/48/72 h) | Unit tests on synthetic fire grids (BLUEPRINT §6) |
| P9 | Feature builder (tabular + DL tensors) | Leakage test: every feature's window ends ≤ issue day |
| P10 | Split builder (temporal, spatial blocks + buffer, spatiotemporal, cross-regional, LOSO) | Tests: no train/test cell overlap, buffer respected, embargo applied |
| P11 | Trainers for baselines, tabular, DL models | One CLI; config-driven; seeds fixed |
| P12 | Evaluator: metrics, block bootstrap CIs, calibration | Metric functions tested against scikit-learn on toy data |
| P13 | SHAP / IG analysis | Figures and `shap_summary.parquet` per run |
| P14 | Results registry | `results/<exp>/<run_id>/{config.yaml, metrics.json, predictions.parquet, env.txt}`; `results/index.parquet` lists runs |
| P15 | Export for the app | `himfire export-app` writes COG risk rasters/tiles + PostGIS load files from chosen runs |

## 4. Non-functional requirements

- Python 3.11+, packaged as `himfire` (`pyproject.toml`), CLI with Typer.
- Configs in YAML, validated with pydantic.
- Runs on one workstation with a single GPU (≥ 12 GB) and ~250 GB disk; tabular experiments run on CPU.
- `pytest` suite runs in < 2 minutes without network or data.
- Credentials only through environment variables or tool config files outside the repo.
- Code style: ruff + black; type hints on public functions.

## 5. System architecture

```
 Public data (FIRMS, CDS, Earth Engine, OSM, GHSL, WorldPop)
        │  himfire download …
        ▼
 data/raw ──► himfire process … ──► data/interim (1 km, daily, IST)
        ──► himfire cube build ──► data/processed/cube.zarr + labels.zarr
        ──► himfire run-experiment configs/experiments/*.yaml
        ──► results/<exp>/<run_id>/  (metrics, predictions, SHAP)
        ──► himfire export-app ──► PostGIS + COG tiles
                                     │
                         FastAPI (app/api) ──► Next.js + MapLibre (app/web)
```

### Tech stack

| Component | Technology |
|-----------|-----------|
| Data acquisition | Python, `requests` (FIRMS), `cdsapi` ≥ 0.7.7, `earthengine-api` |
| Geospatial processing | GeoPandas, Rasterio, Xarray, rioxarray, Zarr, Dask, GDAL, pyproj |
| ML | scikit-learn, XGBoost, LightGBM, Optuna |
| DL | PyTorch (+ Lightning optional) |
| Explainability | SHAP, Captum (IG) |
| Tracking | Plain files in `results/` (+ MLflow optional) |
| Database | PostgreSQL + PostGIS |
| Backend | FastAPI |
| Frontend | Next.js (React, TypeScript), MapLibre GL, Plotly |
| Tiles | Cloud-Optimized GeoTIFF served via TiTiler, or pre-rendered PNG tiles |
| Deployment | Docker Compose (db, api, tiler, web) |

## 6. Web application screens

The app is a **research dashboard**. Every screen shows a persistent footer: "Research prototype. Predicts satellite-observed fire detections in historical hindcasts. Not an operational warning system." plus the boundary-source disclaimer.

### Global layout

- Top bar: HIMFIRE logo, date picker (season days 2012–2025 with available predictions), horizon toggle (24/48/72 h), model selector (only models with exported runs), split badge (e.g. "Temporal test 2023–2025" or "In-sample training years" in amber).
- Left nav: Risk Map · Forecast · Environment · Model Lab · Explain · About & Data.

### Screen 1: Regional risk map (`/map`)

- Full-height MapLibre map, basemap with terrain hillshade.
- Layers (toggle + opacity): predicted probability (1 km raster, sequential colour ramp, legend with calibrated probability), risk category (Low / Moderate / High / Very high, thresholds from validation set, listed in legend), observed FIRMS detections for the label window (points), historical detection density, vegetation (NDMI), terrain (elevation, slope), forest-domain mask.
- Filters: state, district; search box for district names.
- Click a cell: side panel with cell id, district, elevation, land cover, predicted probability per horizon, observed outcome (if in the past), top-5 SHAP drivers, link to Forecast and Explain for that cell.
- High-risk clusters: toggle that outlines connected regions above the "Very high" threshold, with area and count.
- Empty state: if no run has been exported, show "No predictions exported yet. Run `himfire export-app`." Never show placeholder rasters.

### Screen 2: Forecasting engine (`/forecast`)

- Inputs: region (state/district/drawn polygon), horizon, model, date.
- Outputs: mean and max predicted probability over the region, share of cells in each risk category, observed detections in the window, comparison against the same date's climatology baseline (B0) and the region's historical distribution for that day of season (box plot).
- Confidence: calibration curve for the selected model/horizon (from validation), and the model's test-set PR-AUC with CI, linked to Model Lab.
- **Scenario mode (exploratory):** sliders to perturb weather inputs for the region (e.g. +2 °C Tmax, −10% RH, +5 km/h wind, 0 mm rain for 7 days) and recompute with tabular models. Clearly labelled "what-if on the model, not a forecast".

### Screen 3: Environmental intelligence (`/environment`)

- Choose a cell (map click) or region.
- Stacked time-series (Plotly, shared x-axis, season or custom range): Tmax/Tmean, RH, wind, daily and 7-day rainfall, VPD, NDVI and NDMI, soil moisture, FWI, daily fire detections (bars), predicted probability (line).
- Climatology bands (training years, p10–p90) for each variable.
- Download CSV of the shown series.

### Screen 4: Model comparison laboratory (`/models`)

- Table of runs from `results/index.parquet`: model, experiment, split, horizon, PR-AUC [95% CI], ROC-AUC, recall and precision at the validation threshold, false alarms per 1,000 cell-days, Brier, ECE, run id, git commit. Values come only from `metrics.json`. If a cell has no run, it shows "not run".
- Filters: experiment (A/B/C), split, horizon, state.
- Charts: PR curves overlay, reliability diagrams, metric vs horizon, per-month PR-AUC.
- Cross-region view (Experiment C): matrix of train-state × test-state with transfer gap.
- Ablation view: bar chart of PR-AUC by feature-group set.
- Each row links to its run page: config, environment, data manifest hash, test-log entry.

### Screen 5: Explainability (`/explain`)

- Global: grouped mean |SHAP| bar chart; beeswarm for top 20 features.
- Seasonal and state-wise importance (small multiples by month, UK vs HP).
- Dependence and interaction plots (humidity × wind × NDMI; wind by elevation band; slope).
- Local: for a selected cell-day, waterfall plot of feature contributions.
- Stability badge: shows Kendall τ across resamples; rankings with τ < 0.7 are greyed with a "not stable" note.
- Wording: "associated with higher predicted risk".

### Screen 6: About & data (`/about`)

- Method summary, hypotheses, data sources with versions and licences, boundary disclaimer, limitations list (BLUEPRINT §13), how to cite, link to repository.

### API (FastAPI) endpoints

| Method | Path | Returns |
|--------|------|---------|
| GET | `/runs` | Run registry with metrics |
| GET | `/runs/{run_id}` | Config, metrics, curves |
| GET | `/predictions/{run_id}/{date}/{horizon}` | COG URL / tile template |
| GET | `/cells/{cell_id}` | Static attributes |
| GET | `/cells/{cell_id}/timeseries?start&end` | Environment series + detections + predictions |
| GET | `/regions/{type}/{id}/summary?date&horizon&run_id` | Forecast screen aggregates |
| POST | `/scenario` | What-if prediction for region and perturbations (tabular models only) |
| GET | `/explain/{run_id}/global` · `/explain/{run_id}/local/{cell_id}/{date}` | SHAP summaries |
| GET | `/detections?date_from&date_to&bbox` | FIRMS points (GeoJSON) |

### Database (PostGIS) tables

`cells (cell_id, geom, state, district, forest_domain, static attrs)` · `runs (run_id, experiment, model, split, horizon, config jsonb, metrics jsonb, created_at, git_commit)` · `predictions (run_id, date, horizon, raster_uri)` · `detections (id, geom, ts_utc, day_ist, sensor, confidence, frp)` · `daily_env (cell_id, date, …)` partitioned by year (only for cells queried in the app, or served from Zarr) · `shap_global (run_id, feature, group, mean_abs, month, state)`.

## 7. Milestones (12 weeks)

| Weeks | Milestone | Exit criterion |
|-------|-----------|----------------|
| 1–2 | M1 Data acquisition + literature | Raw FIRMS, ERA5-Land, CEMS-FWI, EE exports downloaded with manifests; EDA notebook: detection counts per year/state/month, share in season window, SP availability, sensor gaps; `docs/literature.md` |
| 3–4 | M2 Geospatial processing | `cube.zarr` + `labels.zarr` built; masks; feature and leakage tests pass; variogram-based block size recorded |
| 5–6 | M3 Baselines + Experiment A | B0–B3, LR, RF, XGB, LGBM runs on temporal and spatiotemporal splits; ablation A-abl |
| 7–8 | M4 Experiment B | CNN, CNN-LSTM, ConvLSTM, 5 seeds, window ablation |
| 9 | M5 Experiment C + SHAP + calibration | Transfer matrix; SHAP with stability gate; reliability diagrams |
| 10–11 | M6 Web app | Six screens on exported runs; Docker Compose up |
| 12 | M7 Paper + release | Draft paper; test log complete; README reproduction guide; tagged release |

## 8. Risks and mitigations

| Risk | Mitigation |
|------|-----------|
| FIRMS quota / SP lag for 2025 | Archive download request; use NRT for the gap and flag it; if 2025 SP missing, test = 2023–2024 and log the change |
| ERA5 download queue times | Submit monthly requests in parallel early (week 1) |
| Earth Engine export limits | Per-year exports; Cloud Storage target |
| Datacube too large | float16, season-only, Zarr compression, chunking (time=30, y=128, x=128) |
| DL underperforms GBM | Valid result; report it (BLUEPRINT §1.2) |
| No open forest-type layer | Drop the feature; state limitation |
| MODIS continuity late in record | VIIRS vegetation fallback |
| Leakage discovered late | Leakage tests in CI from M2; test log discipline |

## 9. Open questions for Sam

1. Repository licence (MIT / Apache-2.0 for code; CC-BY-4.0 for docs?). Data licences follow each source.
2. Compute: is a GPU workstation available, or should DL runs target Colab/Kaggle or a cloud GPU?
3. Boundary source: can you obtain Survey of India / Bhuvan state boundaries, or use geoBoundaries with a disclaimer?
4. Hosting for the dashboard (local only, or a public demo?).
5. Target venue for the paper (journal vs conference) affects page budget and figure plan.
