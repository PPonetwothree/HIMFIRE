"""Fire-history features from the daily detection grid (BLUEPRINT §7.1, group FH).

All windows end at the issue day t (inclusive).
"""

from __future__ import annotations

import numpy as np

from himfire.features.weather import rolling_sum_trailing
from himfire.labels import _neighbourhood_max


def detections_in_cell(fire: np.ndarray, window: int) -> np.ndarray:
    return rolling_sum_trailing(fire, window)


def detections_in_neighbourhood(fire: np.ndarray, size: int, window: int) -> np.ndarray:
    """Days with any detection in the size×size neighbourhood over the trailing window.

    A cell's value is NaN if any cell of its neighbourhood is invalid (outage) on any day of the
    window, so outages are never counted as "no fire"."""
    fire = np.asarray(fire, float)
    nb = _neighbourhood_max(fire, size)
    nb_invalid = _neighbourhood_max(np.isnan(fire).astype(float), size) > 0
    nb[nb_invalid] = np.nan
    return rolling_sum_trailing(nb, window)


def days_since_detection(fire: np.ndarray, cap: int = 365) -> np.ndarray:
    """Days since the last detection in the cell (0 = detection today), capped at ``cap``.

    The record start counts as ``cap`` days. An outage day makes the count unknown (NaN) until
    the next detection resets it."""
    f = np.asarray(fire, float)
    out = np.zeros_like(f)
    run = np.full(f.shape[1:], float(cap))
    for t in range(f.shape[0]):
        run = np.where(np.isnan(f[t]), np.nan, np.where(f[t] > 0, 0.0, np.minimum(run + 1, cap)))
        out[t] = run
    return out
