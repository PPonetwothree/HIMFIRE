"""Fire labels (BLUEPRINT §6).

``fire`` is a daily detection grid F with shape (time, rows, cols): 1 = detection, 0 = none,
NaN = invalid day (sensor outage). Labels are aligned to the issue day t.
"""

from __future__ import annotations

import numpy as np


def _neighbourhood_max(a: np.ndarray, size: int) -> np.ndarray:
    """Max filter over the last two axes with a square window (NaN treated as 0)."""
    if size == 1:
        return np.nan_to_num(a, nan=0.0)
    r = size // 2
    a0 = np.nan_to_num(a, nan=0.0)
    pad = np.pad(a0, [(0, 0)] * (a.ndim - 2) + [(r, r), (r, r)], constant_values=0.0)
    out = np.zeros_like(a0)
    rows, cols = a.shape[-2:]
    for dy in range(size):
        for dx in range(size):
            out = np.maximum(out, pad[..., dy : dy + rows, dx : dx + cols])
    return out


def label_any(fire: np.ndarray, horizon_h: int) -> np.ndarray:
    """Y_any[t] = max(F[t+1], ..., F[t+k]), k = horizon_h / 24.

    Returns float array of the same shape as ``fire``. Entries are NaN where any day in the
    window is invalid or the window runs past the end of the record.
    """
    if horizon_h % 24 != 0 or horizon_h <= 0:
        raise ValueError("horizon_h must be a positive multiple of 24")
    k = horizon_h // 24
    T = fire.shape[0]
    out = np.full(fire.shape, np.nan, dtype=float)
    for t in range(T - k):
        window = fire[t + 1 : t + 1 + k]
        invalid = np.isnan(window).any(axis=0)
        val = np.nanmax(np.where(np.isnan(window), 0.0, window), axis=0)
        out[t] = np.where(invalid, np.nan, val)
    return out


def label_new(fire: np.ndarray, horizon_h: int, neighbourhood: int = 3, lookback_days: int = 3) -> np.ndarray:
    """Y_new[t] = Y_any[t] * 1[no detection in the n×n neighbourhood during t-lookback+1 .. t].

    Ignition proxy: positives only where no fire was visible nearby up to the issue day.
    Days before the start of the record count as invalid (NaN).
    """
    y_any = label_any(fire, horizon_h)
    nb = _neighbourhood_max(fire, neighbourhood)  # (T, R, C), NaN treated as 0 here
    # any invalid (outage) day in the neighbourhood makes "no prior fire" unknowable
    nb_invalid = _neighbourhood_max(np.isnan(fire).astype(float), neighbourhood) > 0
    T = fire.shape[0]
    recent = np.full(fire.shape, np.nan, dtype=float)
    for t in range(lookback_days - 1, T):
        window = slice(t - lookback_days + 1, t + 1)
        r = nb[window].max(axis=0)
        recent[t] = np.where(nb_invalid[window].any(axis=0), np.nan, r)
    out = y_any * (1.0 - recent)
    out[np.isnan(recent)] = np.nan
    return out
