"""One clock: IST calendar days (BLUEPRINT §5)."""

from __future__ import annotations

import pandas as pd

IST = "Asia/Kolkata"


def firms_utc_to_ist_day(acq_date: pd.Series, acq_time: pd.Series) -> pd.Series:
    """FIRMS acq_date (YYYY-MM-DD, UTC) + acq_time (HHMM, UTC) → IST calendar date (datetime64, day)."""
    hhmm = acq_time.astype(int).astype(str).str.zfill(4)
    ts = pd.to_datetime(acq_date.astype(str) + " " + hhmm, format="%Y-%m-%d %H%M", utc=True)
    return ts.dt.tz_convert(IST).dt.tz_localize(None).dt.normalize()


def in_season(dates: pd.Series | pd.DatetimeIndex, start_mmdd: str, end_mmdd: str):
    """Boolean mask: date falls in [start_mmdd, end_mmdd] inclusive (same calendar year)."""
    d = pd.DatetimeIndex(dates)
    key = d.month * 100 + d.day
    s = int(start_mmdd.replace("-", ""))
    e = int(end_mmdd.replace("-", ""))
    return (key >= s) & (key <= e)
