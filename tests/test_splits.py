import numpy as np
import pandas as pd

from himfire.splits import TemporalSplit, assign_block_folds, fold_masks, spatial_blocks


def test_temporal_split_and_embargo():
    s = TemporalSplit((2012, 2020), (2021, 2022), (2023, 2025), embargo_days=3)
    dates = pd.to_datetime(["2020-06-01", "2020-12-29", "2020-12-31", "2021-03-01", "2022-12-30", "2024-04-01"])
    a = s.assign(dates)
    assert list(a) == ["train", "", "", "val", "", "test"]


def test_spatial_folds_disjoint_with_buffer():
    R, C = 60, 60
    blocks = spatial_blocks(R, C, 10)
    valid = np.ones((R, C), bool)
    pos = np.random.default_rng(0).poisson(1.0, (R, C))
    mapping = assign_block_folds(blocks, pos, valid, n_folds=5, seed=1)
    assert set(mapping.values()) == set(range(5))
    covered = np.zeros((R, C), int)
    for k in range(5):
        train, test = fold_masks(blocks, mapping, k, buffer_cells=3, valid=valid)
        assert not (train & test).any()
        # no training cell within 3 cells (Chebyshev) of a test cell
        tr = np.argwhere(train)
        te = np.argwhere(test)
        d = np.abs(tr[:, None, :] - te[None, :, :]).max(axis=2).min(axis=1)
        assert d.min() > 3
        covered += test
    assert (covered == 1).all()  # each cell tested exactly once
