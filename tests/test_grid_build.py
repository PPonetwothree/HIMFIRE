import geopandas as gpd
import numpy as np
from shapely.geometry import box

from himfire.config import load_config
from himfire.download.boundaries import normalise_district
from himfire.grid import HimfireGrid
from himfire.process.grid_build import build_grid_layers


def test_region_window_keeps_master_ids():
    cfg = load_config("base")
    master = HimfireGrid.for_region(cfg, "uk_hp")
    uk = HimfireGrid.for_region(cfg, "uk")
    assert uk.shape == (360, 392)
    # same lon/lat -> same cell id in both grids
    lon, lat = np.array([79.0, 80.5]), np.array([30.0, 29.3])
    ru, cu = uk.lonlat_to_rowcol(lon, lat)
    rm, cm = master.lonlat_to_rowcol(lon, lat)
    assert (uk.rowcol_to_id(ru, cu) == master.rowcol_to_id(rm, cm)).all()
    r2, c2 = uk.id_to_rowcol(uk.rowcol_to_id(ru, cu))
    assert (r2 == ru).all() and (c2 == cu).all()


def test_build_grid_layers_synthetic():
    g = HimfireGrid(x_min=0, y_max=50_000, n_cols=50, n_rows=50)
    state = gpd.GeoDataFrame({"state": ["X"], "source": ["test"]}, geometry=[box(10_000, 10_000, 40_000, 40_000)], crs=g.crs)
    districts = gpd.GeoDataFrame(
        {"district": ["A", "B"], "division": ["garhwal", "kumaon"]},
        geometry=[box(10_000, 10_000, 25_000, 40_000), box(25_000, 10_000, 40_000, 40_000)],
        crs=g.crs,
    )
    ds = build_grid_layers(g, state, districts, buffer_km=5)
    assert int(ds.in_state.sum()) == 30 * 30
    assert int(ds.keep.sum()) > 30 * 30 and int(ds.keep.sum()) <= 40 * 40
    assert int((ds.division == 1).sum()) == 15 * 30 and int((ds.division == 2).sum()) == 15 * 30
    assert not bool((ds.in_state & ~ds.keep).any())


def test_district_aliases():
    assert normalise_district("Udam Singh Nagar") == "Udham Singh Nagar"
    assert normalise_district("Garhwal") == "Pauri Garhwal"
    assert normalise_district("Hardwar") == "Haridwar"
    assert normalise_district("Mumbai") is None
