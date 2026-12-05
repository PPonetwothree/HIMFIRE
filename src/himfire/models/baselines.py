"""Mandatory baselines (BLUEPRINT §8.1)."""

from __future__ import annotations

import numpy as np

from himfire.features.fire_history import detections_in_neighbourhood


def persistence_score(fire: np.ndarray, size: int = 3, window: int = 3) -> np.ndarray:
    """B1: days with detections in the size×size neighbourhood over the last ``window`` days."""
    return detections_in_neighbourhood(fire, size, window)


def climatology_score(label_train: np.ndarray, doy_train: np.ndarray, doy_eval: np.ndarray, half_window: int = 7) -> np.ndarray:
    """B0: per-cell positive rate in training years for days of year within ±half_window.

    label_train: (T_train, R, C) labels from TRAINING years only. Returns (T_eval, R, C).
    TODO(M3): add 5 km Gaussian spatial smoothing.
    """
    out = np.empty((len(doy_eval), *label_train.shape[1:]), dtype=float)
    for i, d in enumerate(doy_eval):
        m = np.abs(doy_train - d) <= half_window
        with np.errstate(invalid="ignore"):
            out[i] = np.nanmean(label_train[m], axis=0) if m.any() else np.nan
    return out
