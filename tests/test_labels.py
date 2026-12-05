import numpy as np

from himfire.labels import label_any, label_new


def make_fire(T=6):
    f = np.zeros((T, 5, 5))
    f[3, 2, 2] = 1  # fire on day 3 at centre
    return f


def test_any_24h_is_next_day():
    y = label_any(make_fire(), 24)
    assert y[2, 2, 2] == 1 and y[3, 2, 2] == 0 and y[1, 2, 2] == 0
    assert np.isnan(y[-1]).all()  # window past end of record


def test_any_48h_covers_t1_t2():
    y = label_any(make_fire(), 48)
    assert y[1, 2, 2] == 1 and y[2, 2, 2] == 1 and y[0, 2, 2] == 0 and y[3, 2, 2] == 0
    assert np.isnan(y[-2:]).all()


def test_invalid_day_propagates_nan():
    f = make_fire()
    f[4] = np.nan
    y = label_any(f, 48)
    assert np.isnan(y[2]).all() and np.isnan(y[3]).all()
    assert y[1, 2, 2] == 1


def test_label_does_not_use_issue_day():
    f = np.zeros((4, 3, 3))
    f[1, 1, 1] = 1
    y = label_any(f, 24)
    assert y[1, 1, 1] == 0  # fire ON the issue day is not the label
    assert y[0, 1, 1] == 1


def test_new_fire_excludes_ongoing():
    f = np.zeros((8, 5, 5))
    f[2, 2, 3] = 1   # neighbour burning on day 2
    f[4, 2, 2] = 1   # centre fire day 4
    f[7, 0, 0] = 1
    y = label_new(f, 24, neighbourhood=3, lookback_days=3)
    # issue day 3: neighbour fire on day 2 is within lookback -> not new
    assert y[3, 2, 2] == 0
    # corner fire on day 7 with no recent neighbours -> new (issue day 6)
    assert y[6, 0, 0] == 1


def test_new_fire_unknown_when_lookback_has_outage():
    f = np.zeros((8, 5, 5))
    f[2] = np.nan            # outage inside the lookback for issue day 3
    f[4, 2, 2] = 1
    y = label_new(f, 24, neighbourhood=3, lookback_days=3)
    assert np.isnan(y[3, 2, 2])  # could have been burning during the outage
    assert np.isnan(y[4]).all() and y[5, 2, 2] == 0  # day 5 lookback (3..5) is clean
