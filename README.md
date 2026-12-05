# HIMFIRE

**A Spatiotemporal Machine Learning Framework for Forest Fire Prediction and Early Warning in the Indian Himalayan Region**

HIMFIRE predicts the probability of **satellite-observed** forest fire occurrence on a 1 km daily grid over Uttarakhand (2012–2025), at 24, 48 and 72 h horizons, and studies how well models transfer between its Garhwal and Kumaon divisions.

> Status: planning and scaffolding. No data has been downloaded and no model has been trained. There are no results yet.

## Documents

- [`docs/BLUEPRINT.md`](docs/BLUEPRINT.md): technical research blueprint (scope, grid, data, labels, features, models, validation protocol, experiments A–C, SHAP).
- [`docs/PRD.md`](docs/PRD.md): product requirements (pipeline requirements, web app screens, API, milestones).
- [`docs/SETUP.md`](docs/SETUP.md): Windows setup, credentials and Phase 1 download commands.
- [`docs/DECISIONS.md`](docs/DECISIONS.md): scope changes and defaults.
- [`CLAUDE.md`](CLAUDE.md): integrity rules for anyone (human or agent) writing code here.

## Frozen scope

| Parameter | Choice |
|-----------|--------|
| Study area | Uttarakhand (Himachal Pradesh as a later extension) |
| Period | 2012–2025 |
| Resolution | 1 km, daily (IST) |
| Horizons | 24, 48, 72 h |
| Primary models | XGBoost, LightGBM, CNN-LSTM, ConvLSTM (+ baselines) |
| Explainability | SHAP |
| Evaluation | Temporal and spatial holdouts, Garhwal ↔ Kumaon transfer |
| Data footprint | ~10 GB (estimate) |

## Repository layout

```
configs/            YAML configs (study area, data sources, features, splits, models, experiments)
docs/               Blueprint and PRD
src/himfire/
  grid.py           1 km equal-area grid and masks
  labels.py         24/48/72 h fire labels (any-fire and new-fire)
  splits.py         leakage-safe temporal / spatial-block / cross-regional splits
  download/         FIRMS, CDS (ERA5-Land, CEMS-FWI), Earth Engine exporters
  process/          raw → 1 km daily IST grids, datacube assembly
  features/         weather, vegetation, fire-history features; tabular and tensor builders
  models/           baselines, tabular models, DL (CNN, CNN-LSTM, ConvLSTM)
  train/            training entry points
  evaluate/         metrics, block bootstrap, calibration
  explain/          SHAP / IG analysis
  cli.py            `himfire` command
app/api             FastAPI backend (skeleton)
app/web             Next.js dashboard (spec only for now)
tests/              unit tests (no network, no data)
results/            pipeline outputs only (gitignored except README / TEST_LOG)
data/               raw / interim / processed data (gitignored)
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pip install -e ".[geo,ml,dl]"    # full pipeline
pytest -q

cp .env.example .env             # add FIRMS_MAP_KEY, EE_PROJECT
# ~/.cdsapirc:  url: https://cds.climate.copernicus.eu/api
#               key: <your CDS personal access token>
himfire --help
```

## Disclaimer

Research prototype. It models satellite-detected thermal anomalies in historical hindcasts and is not a certified fire-warning or emergency-response system. Administrative boundaries depend on the source used and are shown for orientation only.
