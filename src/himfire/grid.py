"""The single HIMFIRE 1 km equal-area grid (BLUEPRINT §3.3).

Every dataset is resampled onto this grid. Cells are addressed by (row, col) with row 0 at the
north edge, and by ``cell_id = row * n_cols + col``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer

HIMFIRE_AEA = (
    "+proj=aea +lat_1=29.5 +lat_2=32.5 +lat_0=31 +lon_0=78.3 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)
DEFAULT_BBOX_WSEN = (75.3, 28.5, 81.3, 33.5)


@dataclass(frozen=True)
class HimfireGrid:
    """Regular grid in the HIMFIRE-AEA projection.

    Attributes:
        x_min, y_max: coordinates (m) of the grid's upper-left corner.
        n_cols, n_rows: grid shape.
        cell_size: cell edge in metres.
        crs: proj string.
    """

    x_min: float
    y_max: float
    n_cols: int
    n_rows: int
    cell_size: float = 1000.0
    crs: str = HIMFIRE_AEA
    # Position inside the master grid (UK+HP). Cell ids are always master ids, so a region grid
    # (e.g. Uttarakhand only) and the combined grid agree on every cell.
    row_off: int = 0
    col_off: int = 0
    master_n_cols: int | None = None

    # ---------- construction ----------
    @classmethod
    def from_bbox(
        cls,
        bbox_wsen: tuple[float, float, float, float] = DEFAULT_BBOX_WSEN,
        cell_size: float = 1000.0,
        crs: str = HIMFIRE_AEA,
        densify: int = 200,
    ) -> HimfireGrid:
        """Build the grid covering a lon/lat bbox, snapped outward to whole cells."""
        w, s, e, n = bbox_wsen
        to_xy = Transformer.from_crs("EPSG:4326", CRS.from_proj4(crs), always_xy=True)
        # densify the bbox edges: a lon/lat rectangle is curved in a conic projection
        lons = np.concatenate([
            np.linspace(w, e, densify), np.full(densify, e),
            np.linspace(e, w, densify), np.full(densify, w),
        ])
        lats = np.concatenate([
            np.full(densify, s), np.linspace(s, n, densify),
            np.full(densify, n), np.linspace(n, s, densify),
        ])
        xs, ys = to_xy.transform(lons, lats)
        x_min = math.floor(xs.min() / cell_size) * cell_size
        x_max = math.ceil(xs.max() / cell_size) * cell_size
        y_min = math.floor(ys.min() / cell_size) * cell_size
        y_max = math.ceil(ys.max() / cell_size) * cell_size
        return cls(
            x_min=x_min,
            y_max=y_max,
            n_cols=round((x_max - x_min) / cell_size),
            n_rows=round((y_max - y_min) / cell_size),
            cell_size=cell_size,
            crs=crs,
        )

    def window(self, bbox_wsen: tuple[float, float, float, float]) -> HimfireGrid:
        """Sub-grid covering ``bbox_wsen``, aligned to this grid's cells, keeping master ids."""
        sub = HimfireGrid.from_bbox(bbox_wsen, self.cell_size, self.crs)
        x_min = max(sub.x_min, self.x_min)
        y_max = min(sub.y_max, self.y_max)
        x_max = min(sub.x_min + sub.n_cols * self.cell_size, self.x_min + self.n_cols * self.cell_size)
        y_min = max(sub.y_max - sub.n_rows * self.cell_size, self.y_max - self.n_rows * self.cell_size)
        return HimfireGrid(
            x_min=x_min,
            y_max=y_max,
            n_cols=round((x_max - x_min) / self.cell_size),
            n_rows=round((y_max - y_min) / self.cell_size),
            cell_size=self.cell_size,
            crs=self.crs,
            row_off=self.row_off + round((self.y_max - y_max) / self.cell_size),
            col_off=self.col_off + round((x_min - self.x_min) / self.cell_size),
            master_n_cols=self.master_n_cols or self.n_cols,
        )

    @classmethod
    def for_region(cls, base_cfg: dict, region: str | None = None) -> HimfireGrid:
        """Grid for a region preset in configs/base.yaml (default: ``active_region``)."""
        sa = base_cfg["study_area"]
        region = region or sa["active_region"]
        size = base_cfg["grid"]["cell_size_m"]
        crs = base_cfg["grid"]["crs_proj4"]
        master = cls.from_bbox(tuple(sa["regions"][sa["master_region"]]["bbox_wsen"]), size, crs)
        if region == sa["master_region"]:
            return master
        return master.window(tuple(sa["regions"][region]["bbox_wsen"]))

    # ---------- geometry ----------
    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.n_cols)

    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """Affine transform in GDAL/rasterio order (a, b, c, d, e, f)."""
        return (self.cell_size, 0.0, self.x_min, 0.0, -self.cell_size, self.y_max)

    @property
    def ee_crs_transform(self) -> list[float]:
        """Earth Engine ``crsTransform`` [xScale, xShear, xTranslation, yShear, yScale, yTranslation]."""
        return [self.cell_size, 0.0, self.x_min, 0.0, -self.cell_size, self.y_max]

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """1-D arrays of cell-centre x (per column) and y (per row) in metres."""
        x = self.x_min + (np.arange(self.n_cols) + 0.5) * self.cell_size
        y = self.y_max - (np.arange(self.n_rows) + 0.5) * self.cell_size
        return x, y

    # ---------- indexing ----------
    def xy_to_rowcol(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projected coordinates → (row, col). Points outside the grid get -1."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        col = np.floor((x - self.x_min) / self.cell_size).astype(np.int64)
        row = np.floor((self.y_max - y) / self.cell_size).astype(np.int64)
        outside = (col < 0) | (col >= self.n_cols) | (row < 0) | (row >= self.n_rows)
        row[outside] = -1
        col[outside] = -1
        return row, col

    def lonlat_to_rowcol(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        to_xy = Transformer.from_crs("EPSG:4326", CRS.from_proj4(self.crs), always_xy=True)
        x, y = to_xy.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        return self.xy_to_rowcol(x, y)

    def rowcol_to_id(self, row, col) -> np.ndarray:
        """Local (row, col) -> master cell id."""
        row = np.asarray(row, dtype=np.int64)
        col = np.asarray(col, dtype=np.int64)
        mcols = self.master_n_cols or self.n_cols
        ids = (row + self.row_off) * mcols + (col + self.col_off)
        return np.where((row < 0) | (col < 0), -1, ids)

    def id_to_rowcol(self, cell_id) -> tuple[np.ndarray, np.ndarray]:
        """Master cell id -> local (row, col)."""
        cell_id = np.asarray(cell_id, dtype=np.int64)
        mcols = self.master_n_cols or self.n_cols
        return cell_id // mcols - self.row_off, cell_id % mcols - self.col_off
