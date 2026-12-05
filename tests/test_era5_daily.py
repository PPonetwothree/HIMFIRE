import numpy as np
import pandas as pd
import xarray as xr

from himfire.process.era5_daily import daily_ist, deaccumulate_hourly, to_grid


def synthetic(hours=24 * 4, start="2024-03-31T01:00"):
    t = pd.date_range(start, periods=hours, freq="h")
    lat = np.array([30.0, 30.1])
    lon = np.array([79.0, 79.1])
    shape = (hours, 2, 2)
    # 1 mm/h of rain every hour, accumulated since 00 UTC (value at 00 UTC = 24 h total)
    hr = t.hour.to_numpy()
    acc_hours = np.where(hr == 0, 24, hr)
    tp = (acc_hours * 0.001)[:, None, None] * np.ones(shape)
    ds = xr.Dataset(
        {
            "t2m": (("valid_time", "latitude", "longitude"), np.full(shape, 293.15)),
            "d2m": (("valid_time", "latitude", "longitude"), np.full(shape, 283.15)),
            "tp": (("valid_time", "latitude", "longitude"), tp),
            "ssrd": (("valid_time", "latitude", "longitude"), tp * 1e9),  # 1 MJ per hour
            "u10": (("valid_time", "latitude", "longitude"), np.full(shape, 3.0)),
            "v10": (("valid_time", "latitude", "longitude"), np.full(shape, 4.0)),
            "swvl1": (("valid_time", "latitude", "longitude"), np.full(shape, 0.2)),
        },
        coords={"valid_time": t, "latitude": lat, "longitude": lon},
    )
    return ds


def test_deaccumulate_constant_rate():
    ds = synthetic().rename({"valid_time": "time"})
    inc = deaccumulate_hourly(ds["tp"])
    assert np.allclose(inc.values, 0.001)


def test_daily_ist_aggregates():
    d = daily_ist(synthetic())
    full = d.dropna("time", subset=["precip", "tmax"])
    assert len(full.time) >= 2
    assert np.allclose(full["precip"], 24.0)       # 24 h x 1 mm
    assert np.allclose(full["tmax"], 20.0)
    assert np.allclose(full["wind_mean"], 5.0)
    assert np.allclose(full["ssrd"], 24.0)         # MJ m-2
    # partial first/last IST days are masked
    assert d["precip"].isel(time=0).isnull().all()


def test_ist_day_boundary():
    # 18:00 UTC = 23:30 IST same day; 19:00 UTC = 00:30 IST next day
    d = daily_ist(synthetic(hours=24 * 3, start="2024-04-01T01:00"), min_hours=1)
    days = pd.DatetimeIndex(d.time.values)
    assert days[0] == pd.Timestamp("2024-04-01") and days[-1] == pd.Timestamp("2024-04-04")


def test_lapse_rate_to_grid():
    d = daily_ist(synthetic())
    lon2d, lat2d = np.meshgrid([79.05], [30.05])
    z_era = xr.DataArray(np.zeros((2, 2)), dims=("latitude", "longitude"), coords={"latitude": [30.0, 30.1], "longitude": [79.0, 79.1]})
    g = to_grid(d, lon2d, lat2d, z_cell=np.full((1, 1), 1000.0), z_era=z_era)
    full = g.dropna("time", subset=["tmax"])
    assert np.allclose(full["tmax"], 20.0 - 6.5)
    assert (full["rh_mean"] > d["rh_mean"].dropna("time").mean()).all()  # colder -> higher RH
