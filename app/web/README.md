# HIMFIRE web dashboard (Next.js + MapLibre)

Not scaffolded yet (milestone M6). Screen specs are in [`docs/PRD.md` §6](../../docs/PRD.md):

1. `/map` Regional risk map
2. `/forecast` Forecasting engine (+ what-if scenario mode)
3. `/environment` Environmental intelligence time series
4. `/models` Model comparison laboratory (reads only from the API's `/runs`)
5. `/explain` SHAP explainability with stability badge
6. `/about` Method, data sources, limitations, disclaimers

Rule: the UI never shows a metric that the API did not return. Empty states say "not run".
