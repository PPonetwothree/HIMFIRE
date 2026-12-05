"""Earth Engine exports aligned to the HIMFIRE grid (BLUEPRINT §4.3–4.5).

Every export uses ``crs=HIMFIRE_AEA`` and ``crsTransform=grid.ee_crs_transform`` so pixels land
exactly on grid cells. Requires ``earthengine-api`` and ``EE_PROJECT``.
"""

from __future__ import annotations

import os

from himfire.grid import HimfireGrid


def init_ee():
    import ee

    project = os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError("Set EE_PROJECT to your Earth Engine cloud project id")
    ee.Initialize(project=project)
    return ee


def export_kwargs(grid: HimfireGrid, description: str, folder: str = "himfire") -> dict:
    """Common export arguments for Export.image.toDrive."""
    return {
        "description": description,
        "folder": folder,
        "crs": grid.crs,
        "crsTransform": grid.ee_crs_transform,
        "dimensions": f"{grid.n_cols}x{grid.n_rows}",
        "maxPixels": 1e10,
        "fileFormat": "GeoTIFF",
    }


def modis_daily_indices(ee, start: str, end: str, collection: str = "MODIS/061/MOD09GA"):
    """TODO(M1): QA-masked NDVI/EVI/NDMI/NBR from MOD09GA/MYD09GA (state_1km cloud/shadow/snow
    bits), then an 8-day BACKWARD composite per day (window ends on the day). Never use a
    centred composite. Reduce 500 m -> 1 km with mean and export a valid-fraction band."""
    raise NotImplementedError


def static_layers(ee, grid: HimfireGrid):
    """TODO(M1): Copernicus GLO-30 terrain derivatives computed at 30 m then aggregated;
    WorldCover class fractions; Hansen treecover2000/lossyear; MCD12Q1 annual."""
    raise NotImplementedError
