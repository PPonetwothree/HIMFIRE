import numpy as np

from himfire.config import load_config
from himfire.features.build import correct_subsampled_probability
from himfire.features.leakage import check_feature_spec
from himfire.features.vegetation import backward_composite, ndmi, ndvi
from himfire.features.weather import (
    consecutive_dry_days,
    relative_humidity,
    rolling_sum_trailing,
    vapour_pressure_deficit_kpa,
    wind_from_direction_deg,
)


def test_rh_and_vpd():
    assert np.isclose(relative_humidity(20.0, 20.0), 100.0)
    assert np.isclose(vapour_pressure_deficit_kpa(20.0, 20.0), 0.0)
    # es(30 C) ~ 4.24 kPa
    assert np.isclose(vapour_pressure_deficit_kpa(30.0, -50.0), 4.24, atol=0.05)
    assert 20 < relative_humidity(30.0, 5.0) < 25


def test_wind_direction():
    assert np.isclose(wind_from_direction_deg(0.0, -5.0), 0.0)   # blowing south -> from north
    assert np.isclose(wind_from_direction_deg(-5.0, 0.0), 90.0)  # blowing west -> from east


def test_trailing_window_is_causal():
    x = np.arange(10, dtype=float)
    s = rolling_sum_trailing(x, 3)
    assert np.isnan(s[:2]).all() and s[2] == 0 + 1 + 2 and s[9] == 7 + 8 + 9
    x2 = x.copy()
    x2[9] = 1000  # changing the future must not change the past
    assert np.array_equal(rolling_sum_trailing(x2, 3)[:9], s[:9], equal_nan=True)


def test_consecutive_dry_days():
    p = np.array([5, 0, 0, 0.5, 2, 0], dtype=float)
    assert consecutive_dry_days(p).tolist() == [0, 1, 2, 3, 0, 1]


def test_indices_and_backward_composite():
    assert np.isclose(ndvi(0.4, 0.1), 0.6)
    assert np.isclose(ndmi(0.4, 0.2), 1 / 3)
    v = np.array([1, 2, 3, 100], dtype=float)
    out = backward_composite(v, np.ones(4, bool), window=2, how="mean")
    assert out[2] == 2.5  # day 3 value never seen on day 2


def test_feature_config_has_no_leakage():
    assert check_feature_spec(load_config("features")) == []


def test_leakage_check_catches_future_window():
    spec = {"groups": {"X": [{"name": "bad", "window_days": [0, 1]}]}, "forbidden_features": []}
    assert check_feature_spec(spec)


def test_probability_correction():
    # model trained with negatives kept at 1/20 -> weight 20
    assert np.isclose(correct_subsampled_probability(0.5, 20), 1 / 21)


def test_fire_history_respects_outages():
    from himfire.features.fire_history import days_since_detection, detections_in_neighbourhood

    f = np.zeros((6, 3, 3))
    f[0, 1, 1] = 1
    f[2] = np.nan
    nb = detections_in_neighbourhood(f, 3, 2)
    assert np.isnan(nb[2]).all() and np.isnan(nb[3]).all() and nb[4, 1, 1] == 0
    ds = days_since_detection(f, cap=10)
    assert ds[1, 1, 1] == 1 and np.isnan(ds[3, 1, 1])
    f[4, 1, 1] = 1
    assert days_since_detection(f, cap=10)[4, 1, 1] == 0
