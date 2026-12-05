"""Rasterise boundaries onto the region grid (BLUEPRINT §3.3–3.4) -> data/processed/grid.nc.

Layers: cell_id (master ids), in_state, keep (in state or within the context buffer),
district (index), division (0 outside, 1 garhwal, 2 kumaon). forest_domain is added once the
land-cover exports exist (process/static_layers.py).
"""

from __future__ import annotations

import numpy as np

from himfire.grid import HimfireGrid

DIVISION_CODES = {"garhwal": 1, "kumaon": 2}


def rasterise(geoms, values, grid: HimfireGrid, fill: int = 0, dtype="int16") -> np.ndarray:
    """Rasterise (geometry, value) pairs by cell-centre inclusion."""
    from affine import Affine
    from rasterio.features import rasterize

    return rasterize(
        list(zip(geoms, values)),
        out_shape=grid.shape,
        transform=Affine(*grid.transform),
        fill=fill,
        dtype=dtype,
        all_touched=False,
    )


def build_grid_layers(grid: HimfireGrid, state_gdf, district_gdf, buffer_km: float = 10.0):
    """Return an xarray Dataset with the grid layers."""
    import xarray as xr

    st = state_gdf.to_crs(grid.crs)
    dist = district_gdf.to_crs(grid.crs).reset_index(drop=True)
    in_state = rasterise(st.geometry, [1] * len(st), grid, dtype="uint8").astype(bool)
    keep = rasterise(st.geometry.buffer(buffer_km * 1000.0), [1] * len(st), grid, dtype="uint8").astype(bool)
    district = rasterise(dist.geometry, list(range(1, len(dist) + 1)), grid)
    division = rasterise(dist.geometry, [DIVISION_CODES[d] for d in dist["division"]], grid, dtype="uint8")
    rows, cols = np.indices(grid.shape)
    x, y = grid.cell_centers()
    ds = xr.Dataset(
        {
            "cell_id": (("y", "x"), grid.rowcol_to_id(rows, cols).astype("int32")),
            "in_state": (("y", "x"), in_state),
            "keep": (("y", "x"), keep),
            "district": (("y", "x"), district),
            "division": (("y", "x"), division),
        },
        coords={"x": x, "y": y},
        attrs={
            "crs": grid.crs,
            "transform": list(grid.transform),
            "row_off": grid.row_off,
            "col_off": grid.col_off,
            "district_names": ",".join(dist["district"]),
            "division_codes": "0=outside,1=garhwal,2=kumaon",
            "boundary_source": str(st["source"].iloc[0]) if "source" in st else "unknown",
        },
    )
    return ds
