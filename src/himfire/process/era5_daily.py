"""ERA5-Land hourly -> daily IST aggregates on the 1 km grid (BLUEPRINT §4.2). TODO(M2).

Steps: de-accumulate tp and ssrd (ERA5-Land accumulates from 00 UTC); shift to IST; daily
Tmax/Tmean/Tmin, RHmin/mean, VPDmax, precip sum, wind mean/max, swvl1 mean, ssrd sum;
bilinear to grid; lapse-rate correct T (himfire.features.weather.lapse_rate_correct) and keep
specific humidity constant to recompute Td, RH, VPD.
"""


def deaccumulate_hourly(acc, axis: int = 0):
    """Convert ERA5-Land accumulations (reset at 00 UTC, value at 00 UTC = previous day's total)
    into hourly increments. TODO(M2): implement with tests against a synthetic series."""
    raise NotImplementedError
