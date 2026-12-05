"""Spectral indices (BLUEPRINT §7.2). Inputs are surface reflectance in [0, 1]."""

from __future__ import annotations

import warnings

import numpy as np


def _nd(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a + b) == 0, np.nan, (a - b) / (a + b))


def ndvi(nir, red):
    return _nd(nir, red)


def ndmi(nir, swir1):
    return _nd(nir, swir1)


def nbr(nir, swir2):
    return _nd(nir, swir2)


def evi(nir, red, blue):
    nir, red, blue = (np.asarray(v, float) for v in (nir, red, blue))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0)


def backward_composite(values: np.ndarray, valid: np.ndarray, window: int, how: str = "median") -> np.ndarray:
    """Backward-looking composite over days t-window+1 .. t (issue-time safe; never centred)."""
    v = np.where(valid, values, np.nan).astype(float)
    out = np.full_like(v, np.nan)
    agg = {"median": np.nanmedian, "max": np.nanmax, "mean": np.nanmean}[how]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows -> NaN
        for t in range(v.shape[0]):
            lo = max(0, t - window + 1)
            out[t] = agg(v[lo : t + 1], axis=0)
    return out
