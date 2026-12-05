from datetime import date

from himfire.download.earthengine import composite_window, export_kwargs, season_days
from himfire.grid import HimfireGrid


def test_composite_window_is_backward():
    s, e = composite_window(date(2024, 4, 10), 8)
    assert s == date(2024, 4, 3) and e == date(2024, 4, 11)  # end exclusive -> includes Apr 10 only up to issue day


def test_season_days():
    d = season_days(2024)
    assert d[0] == date(2024, 2, 1) and d[-1] == date(2024, 6, 30) and len(d) == 151  # leap year


def test_export_kwargs_aligned():
    g = HimfireGrid(x_min=-98000, y_max=82000, n_cols=392, n_rows=360)
    k = export_kwargs(g, "x")
    assert k["crsTransform"] == [1000, 0.0, -98000, 0.0, -1000, 82000]
    assert k["dimensions"] == "392x360"
