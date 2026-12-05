import numpy as np
from pyproj import CRS, Geod, Transformer

from himfire.grid import HIMFIRE_AEA, HimfireGrid


def test_grid_covers_bbox_and_is_whole_km():
    g = HimfireGrid.from_bbox()
    assert g.x_min % 1000 == 0 and g.y_max % 1000 == 0
    assert 400 < g.n_cols < 800 and 400 < g.n_rows < 800
    # bbox corners fall inside the grid
    r, c = g.lonlat_to_rowcol([75.3, 81.3, 75.3, 81.3], [28.5, 28.5, 33.5, 33.5])
    assert (r >= 0).all() and (c >= 0).all()


def test_cell_area_is_one_km2_on_ellipsoid():
    g = HimfireGrid.from_bbox()
    to_ll = Transformer.from_crs(CRS.from_proj4(HIMFIRE_AEA), "EPSG:4326", always_xy=True)
    geod = Geod(ellps="WGS84")
    for row, col in [(10, 10), (g.n_rows // 2, g.n_cols // 2), (g.n_rows - 10, g.n_cols - 10)]:
        x0 = g.x_min + col * 1000
        y0 = g.y_max - row * 1000
        xs = [x0, x0 + 1000, x0 + 1000, x0]
        ys = [y0, y0, y0 - 1000, y0 - 1000]
        lon, lat = to_ll.transform(xs, ys)
        area, _ = geod.polygon_area_perimeter(lon, lat)
        assert abs(abs(area) - 1e6) / 1e6 < 1e-3


def test_id_roundtrip_and_outside():
    g = HimfireGrid.from_bbox()
    rows = np.array([0, 5, g.n_rows - 1])
    cols = np.array([0, 7, g.n_cols - 1])
    ids = g.rowcol_to_id(rows, cols)
    r2, c2 = g.id_to_rowcol(ids)
    assert (r2 == rows).all() and (c2 == cols).all()
    r, c = g.xy_to_rowcol(np.array([g.x_min - 1]), np.array([g.y_max + 1]))
    assert r[0] == -1 and c[0] == -1
