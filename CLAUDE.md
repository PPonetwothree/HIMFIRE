# CLAUDE.md: rules for coding agents in this repository

HIMFIRE is a research codebase. The science spec is `docs/BLUEPRINT.md`; the product spec is `docs/PRD.md`. Read the relevant section before changing code.

## Non-negotiable rules

1. **Never fabricate results.** No metric, figure, table value or example output may be typed in by hand. Numbers come only from `results/**/metrics.json` produced by the pipeline. If something has not been run, write "not run".
2. **Never random-split cell-days.** Use `himfire.splits` (temporal, spatial-block with buffer, spatiotemporal, cross-regional, leave-one-season-out).
3. **Issue-time rule.** A feature for (cell i, day t) may only use data whose availability time is ≤ 23:59 IST on day t. Every new feature in `configs/features.yaml` must declare its window and `availability_lag_days`, and the leakage test must pass.
4. **Fit statistics on training data only** (normalisation, imputation, climatologies, anomalies, sampling weights). Calibrators and thresholds are fitted on validation.
5. **Test sets are touched once.** Any test evaluation appends a line to `results/TEST_LOG.md`.
6. **No SMOTE / synthetic oversampling** on geospatial data.
7. No lat/lon, `cell_id` or block id as model features.
8. Never commit raw data or credentials. Credentials come from env vars (`FIRMS_MAP_KEY`, `EE_PROJECT`) or `~/.cdsapirc`.
9. Frozen-scope changes (BLUEPRINT §2) need a dated entry in `docs/DECISIONS.md`.

## Conventions

- One grid: `himfire.grid.HimfireGrid` (1 km, HIMFIRE-AEA). One clock: IST calendar days.
- Config-driven: experiments are YAML files in `configs/experiments/`.
- Tests: `pytest -q` must pass without network or data.
- Keep functions pure where possible; I/O at the edges (`download/`, `process/`).
