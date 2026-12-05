"""FIRMS points -> daily detection grid (BLUEPRINT §4.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from himfire.grid import HimfireGrid
from himfire.timeutils import firms_utc_to_ist_day


def filter_detections(
    df: pd.DataFrame,
    type_keep=(0,),
    viirs_confidence_keep=("n", "h"),
    modis_confidence_min: int = 30,
) -> pd.DataFrame:
    """Apply type and confidence filters. Handles VIIRS (categorical) and MODIS (0-100) confidence."""
    out = df
    if "type" in out.columns:
        out = out[out["type"].isin(type_keep)]
    conf = out["confidence"]
    if pd.api.types.is_numeric_dtype(conf):
        out = out[conf >= modis_confidence_min]
    else:
        c = conf.astype(str).str.lower().str[0]
        out = out[c.isin([v[0] for v in viirs_confidence_keep])]
    return out


def grid_detections(df: pd.DataFrame, grid: HimfireGrid) -> pd.DataFrame:
    """Return per (day_ist, row, col): n_det, max_frp. Points outside the grid are dropped."""
    day = firms_utc_to_ist_day(df["acq_date"], df["acq_time"])
    row, col = grid.lonlat_to_rowcol(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    g = pd.DataFrame({"day_ist": day.to_numpy(), "row": row, "col": col, "frp": df["frp"].to_numpy()})
    g = g[(g.row >= 0) & (g.col >= 0)]
    return (
        g.groupby(["day_ist", "row", "col"], as_index=False)
        .agg(n_det=("frp", "size"), max_frp=("frp", "max"))
    )


def to_daily_array(cells: pd.DataFrame, grid: HimfireGrid, days: pd.DatetimeIndex, invalid_days=()) -> np.ndarray:
    """Dense (time, rows, cols) float array: 1 detection, 0 none, NaN invalid day."""
    arr = np.zeros((len(days), *grid.shape), dtype=np.float32)
    idx = pd.Series(np.arange(len(days)), index=days)
    sel = cells[cells.day_ist.isin(days)]
    arr[idx[sel.day_ist].to_numpy(), sel.row.to_numpy(), sel.col.to_numpy()] = 1.0
    for d in invalid_days:
        if d in idx.index:
            arr[idx[d]] = np.nan
    return arr
