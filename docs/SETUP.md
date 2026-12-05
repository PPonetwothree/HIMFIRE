# Setup and Phase 1 data download (Windows laptop)

Expected disk use: about 10 GB for Uttarakhand (estimate, BLUEPRINT §4.7). Keep the repo on a
drive with ~25 GB free (for example `D:\HIMFIRE`).

## 1. Python environment

geopandas and rasterio install most reliably from conda-forge on Windows.

```powershell
# Miniforge: https://conda-forge.org/download/
conda create -n himfire -c conda-forge python=3.11 geopandas rasterio xarray netcdf4 zarr dask pyproj
conda activate himfire
git clone https://github.com/PPonetwothree/HIMFIRE.git D:\HIMFIRE
cd D:\HIMFIRE
pip install -e ".[geo,dev]"
pytest -q
```

## 2. Credentials (never commit or paste these anywhere)

| Service | Get it | Put it |
|---------|--------|--------|
| NASA FIRMS | https://firms.modaps.eosdis.nasa.gov/api/map_key/ | `.env`: `FIRMS_MAP_KEY=...` |
| Copernicus CDS (ERA5-Land) | Register at https://cds.climate.copernicus.eu, token at https://cds.climate.copernicus.eu/how-to-api; accept the ERA5-Land licence on its dataset page | `%USERPROFILE%\.cdsapirc` with `url: https://cds.climate.copernicus.eu/api` and `key: <token>` |
| Copernicus EWDS (fire danger indices) | Same ECMWF login at https://ewds.climate.copernicus.eu; accept the licence on the `cems-fire-historical-v1` page | `.env`: `EWDS_KEY=<same token>` |
| Google Earth Engine | Register a noncommercial project at https://code.earthengine.google.com/register | `.env`: `EE_PROJECT=<project id>`, then run `earthengine authenticate` once |

Load `.env` in PowerShell before running commands (or use `python-dotenv`):

```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^#=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
```

## 3. Phase 1 commands (in order)

```powershell
himfire grid-info                    # 360 x 392 cells for Uttarakhand
himfire download boundaries          # geoBoundaries -> data/external/boundaries/*.gpkg
himfire build-grid                   # -> data/processed/grid.nc
himfire download firms               # VIIRS_SNPP_SP 2012-2025 (~510 requests of 10 days)
himfire download firms --source MODIS_SP
himfire download era5-land           # Dec-Jun, 2011-2025; CDS queues can take hours
himfire download fwi                 # CEMS fire danger indices from EWDS
himfire download ee-static           # Earth Engine tasks -> Google Drive folder "himfire"
himfire download ee-modis            # 70 Earth Engine tasks; run on Google's servers
```

Earth Engine exports land in Google Drive; copy the `himfire` folder to `data/raw/ee/`.
All downloaders skip files that already exist, so re-running after an interruption is safe.
