"""SHAP / IG analysis (BLUEPRINT §11). TODO(M5).

- TreeSHAP (interventional, 1,000 stratified background samples) for best GBM per horizon.
- Grouped importance by feature group (configs/features.yaml).
- Stability gate: Kendall tau >= 0.7 across 5 resamples before reporting rankings.
"""
