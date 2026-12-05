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
    months: range = range(1, 13),
) -> None:
    """One request per variable group × month. Skips files that already exist.

    Note: we need January (and late December of the previous year) for 30-day history features
    at the season start, so download full years even though modelling uses Feb–Jun.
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


def download_cems_fwi(*args, **kwargs) -> None:
    """TODO(M1): CEMS historical fire danger indices. Verify dataset id (configs/data/cds.yaml)
    and the request keys on the CDS dataset page before implementing; do not guess them."""
    raise NotImplementedError
