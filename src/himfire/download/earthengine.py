"""Earth Engine exports aligned to the HIMFIRE grid (BLUEPRINT §4.3–4.5).

Every export uses ``crs=grid.crs`` and ``crsTransform=grid.ee_crs_transform`` with
``dimensions`` so pixels land exactly on grid cells. Requires ``earthengine-api``, a registered
Cloud project in ``EE_PROJECT``, and ``earthengine authenticate`` once on the machine.

Exports go to Google Drive (folder ``himfire``) by default; download them into
``data/raw/ee/``. Tasks run on Google's servers, so the local machine can be off meanwhile.

Not runnable in CI (needs credentials); pure helpers are unit-tested.
"""

from __future__ import annotations

import os
from datetime import date, timedelta

from himfire.grid import HimfireGrid

MODIS_SR = ["MODIS/061/MOD09GA", "MODIS/061/MYD09GA"]
SCALE_SR = 1e-4
INDEX_SCALE = 10000  # indices exported as int16 = round(index * 10000)
WORLDCOVER_CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 70: "snow", 80: "water", 90: "wetland"}


def init_ee():
    import ee

    project = os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError("Set EE_PROJECT to your Earth Engine cloud project id")
    ee.Initialize(project=project)
    return ee


def export_kwargs(grid: HimfireGrid, description: str, folder: str = "himfire") -> dict:
    """Common arguments for Export.image.toDrive (grid-aligned)."""
    return {
        "description": description,
        "folder": folder,
        "fileNamePrefix": description,
        "crs": grid.crs,
        "crsTransform": grid.ee_crs_transform,
        "dimensions": f"{grid.n_cols}x{grid.n_rows}",
        "maxPixels": 1e10,
        "fileFormat": "GeoTIFF",
    }


def season_days(year: int, start_mmdd: str = "02-01", end_mmdd: str = "06-30") -> list[date]:
    s = date.fromisoformat(f"{year}-{start_mmdd}")
    e = date.fromisoformat(f"{year}-{end_mmdd}")
    return [s + timedelta(days=i) for i in range((e - s).days + 1)]


def composite_window(day: date, window_days: int = 8) -> tuple[date, date]:
    """Backward window [day - window + 1, day] as (start inclusive, end exclusive) dates.

    Ends on the issue day: never centred, never future (BLUEPRINT §4.3)."""
    return day - timedelta(days=window_days - 1), day + timedelta(days=1)


# ----------------------------------------------------------------------------- MODIS indices
def _mask_mod09(ee, img):
    """Clear-sky, no shadow, no snow, no internal cloud (state_1km bits)."""
    qa = img.select("state_1km")
    cloud_state = qa.bitwiseAnd(3)              # bits 0-1: 00 clear
    shadow = qa.rightShift(2).bitwiseAnd(1)      # bit 2
    internal_cloud = qa.rightShift(10).bitwiseAnd(1)  # bit 10
    snow = qa.rightShift(15).bitwiseAnd(1)       # bit 15 internal snow mask
    ok = cloud_state.eq(0).And(shadow.eq(0)).And(internal_cloud.eq(0)).And(snow.eq(0))
    return img.updateMask(ok)


def _indices(ee, img):
    red = img.select("sur_refl_b01").multiply(SCALE_SR)
    nir = img.select("sur_refl_b02").multiply(SCALE_SR)
    blue = img.select("sur_refl_b03").multiply(SCALE_SR)
    swir1 = img.select("sur_refl_b06").multiply(SCALE_SR)
    swir2 = img.select("sur_refl_b07").multiply(SCALE_SR)
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
    ndmi = nir.subtract(swir1).divide(nir.add(swir1)).rename("NDMI")
    nbr = nir.subtract(swir2).divide(nir.add(swir2)).rename("NBR")
    evi = nir.subtract(red).multiply(2.5).divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)).rename("EVI")
    return ee.Image.cat([ndvi, ndmi, nbr, evi]).copyProperties(img, ["system:time_start"])


def modis_season_indices(ee, grid: HimfireGrid, year: int, index: str, window_days: int = 8, season=("02-01", "06-30")):
    """One multiband image for a season: band ``dYYYYMMDD`` = backward ``window_days`` median of
    ``index`` from Terra + Aqua, at 1 km (mean of 500 m), int16 scaled by 10000, plus a separate
    valid-observation count image."""
    days = season_days(year, *season)
    first, _ = composite_window(days[0], window_days)
    coll = (
        ee.ImageCollection(MODIS_SR[0]).merge(ee.ImageCollection(MODIS_SR[1]))
        .filterDate(first.isoformat(), (days[-1] + timedelta(days=1)).isoformat())
        .map(lambda im: _indices(ee, _mask_mod09(ee, im)).select(index))
    )
    proj = ee.Projection(grid.crs, grid.ee_crs_transform)
    bands, counts = [], []
    for d in days:
        s, e = composite_window(d, window_days)
        sub = coll.filterDate(s.isoformat(), e.isoformat())
        tag = d.strftime("d%Y%m%d")
        val = sub.median().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(proj)
        bands.append(val.multiply(INDEX_SCALE).round().toInt16().rename(tag))
        counts.append(sub.count().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(proj).toUint8().rename(tag))
    return ee.Image.cat(bands).unmask(-32768), ee.Image.cat(counts)


# ----------------------------------------------------------------------------- static layers
def terrain_1km(ee, grid: HimfireGrid):
    """Copernicus GLO-30 derivatives computed at 30 m, aggregated to 1 km.

    Bands: elev_mean, elev_std, elev_min, elev_max, slope_mean, slope_p90, northness, eastness,
    tri (mean of 3×3 focal std at 30 m). TPI and heat-load are computed locally from these
    (process/static_layers.py)."""
    glo = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    dem = glo.mosaic().setDefaultProjection(glo.first().projection())
    slope = ee.Terrain.slope(dem)
    aspect = ee.Terrain.aspect(dem).multiply(3.141592653589793 / 180)
    tri = dem.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.square(1))
    proj = ee.Projection(grid.crs, grid.ee_crs_transform)

    def agg(img, reducer):
        return img.reduceResolution(reducer, maxPixels=2048).reproject(proj)

    return ee.Image.cat([
        agg(dem, ee.Reducer.mean()).rename("elev_mean"),
        agg(dem, ee.Reducer.stdDev()).rename("elev_std"),
        agg(dem, ee.Reducer.min()).rename("elev_min"),
        agg(dem, ee.Reducer.max()).rename("elev_max"),
        agg(slope, ee.Reducer.mean()).rename("slope_mean"),
        agg(slope, ee.Reducer.percentile([90])).rename("slope_p90"),
        agg(aspect.cos(), ee.Reducer.mean()).rename("northness"),
        agg(aspect.sin(), ee.Reducer.mean()).rename("eastness"),
        agg(tri, ee.Reducer.mean()).rename("tri"),
    ]).toFloat()


def worldcover_fractions(ee, grid: HimfireGrid, version: str = "v200"):
    """Per-class fractions of ESA WorldCover (10 m) per 1 km cell. Two-step aggregation
    (10 m -> 100 m -> 1 km) keeps reduceResolution within pixel limits."""
    wc = ee.ImageCollection(f"ESA/WorldCover/{version}").first().select("Map")
    proj100 = ee.Projection(grid.crs).atScale(100)
    proj = ee.Projection(grid.crs, grid.ee_crs_transform)
    fr = []
    for code, name in WORLDCOVER_CLASSES.items():
        f = wc.eq(code).reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject(proj100)
        f = f.reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject(proj)
        fr.append(f.rename(f"frac_{name}"))
    return ee.Image.cat(fr).toFloat()


def hansen_layers(ee, grid: HimfireGrid, asset: str = "UMD/hansen/global_forest_change_2024_v1_12"):
    """treecover2000 (mean %) and loss fraction per loss year (bands loss_YYYY)."""
    h = ee.Image(asset)
    proj = ee.Projection(grid.crs, grid.ee_crs_transform)
    tc = h.select("treecover2000").reduceResolution(ee.Reducer.mean(), maxPixels=2048).reproject(proj).rename("treecover2000")
    ly = h.select("lossyear")
    loss = [
        ly.eq(k).reduceResolution(ee.Reducer.mean(), maxPixels=2048).reproject(proj).rename(f"loss_{2000 + k}")
        for k in range(1, 25)
    ]
    return ee.Image.cat([tc, *loss]).toFloat()


def mcd12q1_annual(ee, grid: HimfireGrid, years: range):
    """MODIS IGBP land cover (mode at 1 km), one band per available year (lc_YYYY)."""
    proj = ee.Projection(grid.crs, grid.ee_crs_transform)
    coll = ee.ImageCollection("MODIS/061/MCD12Q1").select("LC_Type1")
    bands = []
    for y in years:
        img = coll.filterDate(f"{y}-01-01", f"{y + 1}-01-01").first()
        bands.append(img.reduceResolution(ee.Reducer.mode(), maxPixels=64).reproject(proj).rename(f"lc_{y}"))
    return ee.Image.cat(bands).toUint8()


# ----------------------------------------------------------------------------- submit
def submit(ee, image, grid: HimfireGrid, description: str, folder: str = "himfire"):
    task = ee.batch.Export.image.toDrive(image=image, **export_kwargs(grid, description, folder))
    task.start()
    return task


def submit_static(grid: HimfireGrid, folder: str = "himfire") -> list:
    ee = init_ee()
    return [
        submit(ee, terrain_1km(ee, grid), grid, "himfire_terrain_1km", folder),
        submit(ee, worldcover_fractions(ee, grid, "v200"), grid, "himfire_worldcover2021_1km", folder),
        submit(ee, worldcover_fractions(ee, grid, "v100"), grid, "himfire_worldcover2020_1km", folder),
        submit(ee, hansen_layers(ee, grid), grid, "himfire_hansen_1km", folder),
        submit(ee, mcd12q1_annual(ee, grid, range(2011, 2024)), grid, "himfire_mcd12q1_1km", folder),
    ]


def submit_modis(grid: HimfireGrid, years: range, indices=("NDVI", "NDMI", "EVI", "NBR"), folder: str = "himfire") -> list:
    """One task per (year, index) plus one count image per year. 14 seasons × 5 = 70 tasks."""
    ee = init_ee()
    tasks = []
    for y in years:
        for i, idx in enumerate(indices):
            vals, counts = modis_season_indices(ee, grid, y, idx)
            tasks.append(submit(ee, vals, grid, f"himfire_modis_{idx.lower()}_{y}", folder))
            if i == 0:
                tasks.append(submit(ee, counts, grid, f"himfire_modis_nobs_{y}", folder))
    return tasks
