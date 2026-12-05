import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from himfire.evaluate.bootstrap import block_bootstrap
from himfire.evaluate.metrics import best_threshold, evaluate, threshold_metrics, top_k_capture
from himfire.process.firms_grid import filter_detections
from himfire.timeutils import firms_utc_to_ist_day


def toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    p = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.1, n), 0, 1)
    return y, p


def test_pr_auc_matches_sklearn():
    y, p = toy()
    assert np.isclose(evaluate(y, p)["pr_auc"], average_precision_score(y, p))


def test_threshold_metrics_and_false_alarms():
    y = np.array([1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2, 0.05])
    m = threshold_metrics(y, p, 0.5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert np.isclose(m["false_alarms_per_1000"], 200.0)


def test_top_k_and_best_threshold():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0.1, 10)
    assert top_k_capture(y, p, 0.2) == 1.0
    assert best_threshold(y, p) == p[1]


def test_block_bootstrap_paired():
    y, p = toy()
    blocks = np.arange(len(y)) // 50
    r = block_bootstrap(average_precision_score, y, (p, np.full_like(p, 0.05)), blocks, n_replicates=100)
    assert r["ci_low"] > 0  # informative model beats constant


def test_firms_time_and_filters():
    df = pd.DataFrame({
        "acq_date": ["2024-04-01", "2024-04-01"],
        "acq_time": [1900, 800],          # 19:00 UTC -> 00:30 IST next day
        "confidence": ["h", "l"],
        "type": [0, 0],
    })
    days = firms_utc_to_ist_day(df.acq_date, df.acq_time)
    assert str(days.iloc[0].date()) == "2024-04-02" and str(days.iloc[1].date()) == "2024-04-01"
    assert len(filter_detections(df)) == 1
