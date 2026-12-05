"""ERA5-Land hourly -> daily IST aggregates -> 1 km grid (BLUEPRINT §4.2).

ERA5-Land conventions handled here:
- Time coordinate is ``valid_time`` in new-CDS NetCDF; renamed to ``time``.
- Accumulated variables (``tp``, ``ssrd``) accumulate from 00 UTC: the value at hour h (01..23)
  is the total since 00 UTC, and the value at 00 UTC is the previous day's 24 h total.
- An hourly accumulation stamped t covers (t-1h, t]; it is assigned to the IST day of t-30min.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from himfire.features.weather import (
    lapse_rate_correct,
    relative_humidity,
    saturation_vapour_pressure_kpa,
    vapour_pressure_deficit_kpa,
)

ACCUMULATED = ("tp", "ssrd")
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)


def standardise(ds: xr.Dataset) -> xr.Dataset:
    """Rename time coord, drop helper coords, sort by time."""
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    ds = ds.drop_vars([v for v in ("number", "expver") if v in ds.coords or v in ds.data_vars], errors="ignore")
    return ds.sortby("time")


def deaccumulate_hourly(acc: xr.DataArray) -> xr.DataArray:
    """ERA5-Land accumulation since 00 UTC -> hourly increments (clipped at 0).

    Requires a contiguous hourly series. The first step has no predecessor: if it is the 01 UTC
    step it is exact, otherwise it is set to NaN.
    """
    hours = acc["time"].dt.hour
    diff = acc - acc.shift(time=1)
    inc = xr.where(hours == 1, acc, diff)
    first_hour = int(hours.isel(time=0))
    if first_hour != 1:
        inc[{"time": 0}] = np.nan
    return inc.clip(min=0.0)


def _ist_day(times: xr.DataArray, accumulated: bool) -> xr.DataArray:
    t = pd.DatetimeIndex(times.values)
    if accumulated:
        t = t - pd.Timedelta(minutes=30)
    return xr.DataArray((t + IST_OFFSET).normalize(), dims="time", coords={"time": times.values})


def daily_ist(ds: xr.Dataset, min_hours: int = 24) -> xr.Dataset:
    """Hourly ERA5-Land (t2m, d2m, tp, u10, v10, swvl1, ssrd in native units) -> daily IST stats.

    Output units: temperatures °C, precip mm/day, wind m/s, ssrd MJ m-2 day-1, RH %, VPD kPa.
    Days with fewer than ``min_hours`` hourly steps are NaN (partial days at the file edges).
    """
    ds = standardise(ds)
    t_c = ds["t2m"] - 273.15
    td_c = ds["d2m"] - 273.15
    wind = np.hypot(ds["u10"], ds["v10"])
    rh = xr.apply_ufunc(relative_humidity, t_c, td_c)
    vpd = xr.apply_ufunc(vapour_pressure_deficit_kpa, t_c, td_c)

    day_i = _ist_day(ds["time"], accumulated=False)
    day_a = _ist_day(ds["time"], accumulated=True)

    inst = xr.Dataset({"t": t_c, "rh": rh, "vpd": vpd, "wind": wind, "u10": ds["u10"], "v10": ds["v10"], "swvl1": ds["swvl1"]})
    inst = inst.assign_coords(day=day_i)
    g = inst.groupby("day")
    out = xr.Dataset({
        "tmax": g.max()["t"], "tmean": g.mean()["t"], "tmin": g.min()["t"],
        "rh_min": g.min()["rh"], "rh_mean": g.mean()["rh"], "vpd_max": g.max()["vpd"],
        "wind_mean": g.mean()["wind"], "wind_max": g.max()["wind"],
        "u10": g.mean()["u10"], "v10": g.mean()["v10"], "swvl1": g.mean()["swvl1"],
    })
    n_inst = inst["t"].isel({d: 0 for d in inst["t"].dims if d != "time"}).groupby("day").count()

    acc = xr.Dataset({
        "precip": deaccumulate_hourly(ds["tp"]) * 1000.0,        # m -> mm
        "ssrd": deaccumulate_hourly(ds["ssrd"]) / 1e6,           # J m-2 -> MJ m-2
    }).assign_coords(day=day_a)
    ga = acc.groupby("day")
    sums = ga.sum(min_count=1)
    n_acc = acc["precip"].isel({d: 0 for d in acc["precip"].dims if d != "time"}).notnull().groupby("day").sum()
    out["precip"] = sums["precip"].where(n_acc.reindex(day=sums.day) >= min_hours)
    out["ssrd"] = sums["ssrd"].where(n_acc.reindex(day=sums.day) >= min_hours)
    complete = n_inst >= min_hours
    for v in [v for v in out.data_vars if v not in ("precip", "ssrd")]:
        out[v] = out[v].where(complete.reindex(day=out.day))
    return out.rename({"day": "time"})


def to_grid(
    daily: xr.Dataset,
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    z_cell: np.ndarray | None = None,
    z_era: xr.DataArray | None = None,
    lapse_k_per_km: float = -6.5,
) -> xr.Dataset:
    """Bilinear interpolation onto grid-cell centres (lon2d/lat2d, shape (rows, cols)).

    If elevations are given, temperatures are lapse-rate corrected and RH / VPD recomputed with
    the dewpoint shifted so that actual vapour pressure (≈ specific humidity) is unchanged.
    """
    lon = xr.DataArray(lon2d, dims=("y", "x"))
    lat = xr.DataArray(lat2d, dims=("y", "x"))
    out = daily.interp(longitude=lon, latitude=lat, method="linear")
    if z_cell is not None and z_era is not None:
        zs = z_era.interp(longitude=lon, latitude=lat, method="linear")
        # actual vapour pressure from original tmean and rh_mean
        ea = saturation_vapour_pressure_kpa(out["tmean"]) * out["rh_mean"] / 100.0
        for v in ("tmax", "tmean", "tmin"):
            out[v] = xr.apply_ufunc(lapse_rate_correct, out[v], z_cell, zs, kwargs={"lapse_k_per_km": lapse_k_per_km})
        es_mean = saturation_vapour_pressure_kpa(out["tmean"])
        es_max = saturation_vapour_pressure_kpa(out["tmax"])
        out["rh_mean"] = (100.0 * ea / es_mean).clip(0, 100)
        out["rh_min"] = (100.0 * ea / es_max).clip(0, 100)
        out["vpd_max"] = (es_max - ea).clip(min=0)
    return out


def geopotential_to_height(z: xr.DataArray) -> xr.DataArray:
    """ERA5 geopotential (m2 s-2) -> height (m)."""
    return z / 9.80665
