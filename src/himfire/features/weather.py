"""Weather-derived features (BLUEPRINT §7.2). Pure numpy; axis 0 is time unless stated."""

from __future__ import annotations

import numpy as np


def saturation_vapour_pressure_kpa(t_c):
    """Tetens formula, kPa. ``t_c`` in °C."""
    t_c = np.asarray(t_c, dtype=float)
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def relative_humidity(t_c, td_c):
    """RH (%) from air temperature and dewpoint (°C), clipped to [0, 100]."""
    return np.clip(100.0 * saturation_vapour_pressure_kpa(td_c) / saturation_vapour_pressure_kpa(t_c), 0, 100)


def vapour_pressure_deficit_kpa(t_c, td_c):
    """VPD (kPa) = es(T) - es(Td), floored at 0."""
    return np.maximum(saturation_vapour_pressure_kpa(t_c) - saturation_vapour_pressure_kpa(td_c), 0.0)


def wind_speed(u, v):
    return np.hypot(u, v)


def wind_from_direction_deg(u, v):
    """Meteorological direction the wind blows FROM, degrees in [0, 360)."""
    return (np.degrees(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) + 360.0) % 360.0


def lapse_rate_correct(t_c, z_target_m, z_source_m, lapse_k_per_km: float = -6.5):
    """Adjust temperature from source elevation to target elevation."""
    return np.asarray(t_c, float) + lapse_k_per_km * (np.asarray(z_target_m, float) - np.asarray(z_source_m, float)) / 1000.0


def rolling_sum_trailing(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing sum over ``window`` days ending at t (inclusive). First window-1 steps are NaN.

    Uses only past and present values (issue-time safe)."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    c = np.cumsum(np.nan_to_num(x), axis=0)
    nan_c = np.cumsum(np.isnan(x), axis=0)
    out[window - 1] = c[window - 1]
    out[window:] = c[window:] - c[:-window]
    nan_w = np.zeros_like(nan_c)
    nan_w[window - 1] = nan_c[window - 1]
    nan_w[window:] = nan_c[window:] - nan_c[:-window]
    out[window - 1 :][nan_w[window - 1 :] > 0] = np.nan
    return out


def rolling_mean_trailing(x: np.ndarray, window: int) -> np.ndarray:
    return rolling_sum_trailing(x, window) / window


def consecutive_dry_days(precip_mm: np.ndarray, dry_mm: float = 1.0, cap: int | None = None) -> np.ndarray:
    """Number of consecutive days up to and including t with precip < ``dry_mm``.

    NaN precipitation resets the count to NaN until the next valid day.
    """
    p = np.asarray(precip_mm, dtype=float)
    out = np.zeros_like(p)
    run = np.zeros(p.shape[1:])
    for t in range(p.shape[0]):
        dry = p[t] < dry_mm
        run = np.where(np.isnan(p[t]), np.nan, np.where(dry, np.nan_to_num(run) + 1, 0.0))
        out[t] = run
    if cap is not None:
        out = np.minimum(out, cap)
    return out
