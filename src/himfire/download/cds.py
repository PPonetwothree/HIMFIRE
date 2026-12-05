"""Copernicus CDS downloads: ERA5-Land hourly, ERA5-Land orography, CEMS fire danger (BLUEPRINT §4.2).

Requires ``cdsapi>=0.7.7`` and ``~/.cdsapirc``::

    url: https://cds.climate.copernicus.eu/api
    key: <personal access token>

Accept each dataset's licence on its CDS web page before the first request.
"""

from __future__ import annotations

import calendar
from pathlib import Path

HOURS = [f"{h:02d}:00" for h in range(24)]


def era5_land_request(variables: list[str], year: int, month: int, area_nwse: list[float]) -> dict:
    """Request body for one month of ERA5-Land hourly data over the study area."""
    n_days = calendar.monthrange(year, month)[1]
    return {
        "variable": variables,
        "year": str(year),
        "month": f"{month:02d}",
        "day": [f"{d:02d}" for d in range(1, n_days + 1)],
        "time": HOURS,
        "area": area_nwse,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def download_era5_land(
    variable_groups: dict[str, list[str]],
    years: range,
    area_nwse: list[float],
    out_dir: str | Path,
    months=range(1, 13),
) -> None:
    """One request per variable group × month. Skips files that already exist.

    ``months`` defaults to the whole year; the config uses Dec–Jun because the Feb–Jun season
    needs up to 60 days of history. December files belong to the request year (so the
    December before the 2012 season is fetched with start_year=2011).
    """
    import cdsapi  # optional dependency (geo extra)

    client = cdsapi.Client()
    out = Path(out_dir) / "era5_land"
    out.mkdir(parents=True, exist_ok=True)
    for group, variables in variable_groups.items():
        for y in years:
            for m in months:
                target = out / f"{group}_{y}{m:02d}.nc"
                if target.exists():
                    continue
                client.retrieve("reanalysis-era5-land", era5_land_request(variables, y, m, area_nwse), str(target))


FWI_VARIABLES = [
    "fire_weather_index",
    "fine_fuel_moisture_code",
    "duff_moisture_code",
    "drought_code",
    "initial_fire_spread_index",
    "build_up_index",
]
EWDS_URL = "https://ewds.climate.copernicus.eu/api"


def cems_fwi_request(year: int, area_nwse: list[float], variables: list[str] | None = None) -> dict:
    """One year of CEMS historical fire danger indices (daily, 0.25° interpolated grid).

    The dataset lives on the Early Warning Data Store (EWDS), not the CDS.
    """
    return {
        "product_type": "reanalysis",
        "variable": variables or FWI_VARIABLES,
        "dataset_type": "consolidated_dataset",
        "system_version": ["4_1"],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "grid": "0.25/0.25",
        "area": area_nwse,
        "data_format": "netcdf",
    }


def download_cems_fwi(years: range, area_nwse: list[float], out_dir: str | Path, key: str | None = None) -> None:
    """CEMS fire danger indices from EWDS. Uses EWDS_KEY env var (or ``key``); the token is the
    ECMWF account token, and the dataset licence must be accepted on the EWDS dataset page."""
    import os

    import cdsapi

    key = key or os.environ.get("EWDS_KEY") or os.environ.get("CDSAPI_KEY")
    client = cdsapi.Client(url=EWDS_URL, key=key) if key else cdsapi.Client(url=EWDS_URL)
    out = Path(out_dir) / "cems_fwi"
    out.mkdir(parents=True, exist_ok=True)
    for y in years:
        target = out / f"fwi_{y}.nc"
        if not target.exists():
            client.retrieve("cems-fire-historical-v1", cems_fwi_request(y, area_nwse), str(target))
