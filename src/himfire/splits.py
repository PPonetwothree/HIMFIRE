"""Leakage-safe splits (BLUEPRINT §9). Never random-split cell-days."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train_years: tuple[int, int]
    val_years: tuple[int, int]
    test_years: tuple[int, int]
    embargo_days: int = 3

    def assign(self, dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        """Return an array of 'train' / 'val' / 'test' / '' (excluded) per date.

        The last ``embargo_days`` days before the first day of the next split are excluded,
        so no label window (up to 72 h) crosses a split boundary.
        """
        d = pd.DatetimeIndex(dates)
        y = d.year
        out = np.full(len(d), "", dtype=object)
        out[(y >= self.train_years[0]) & (y <= self.train_years[1])] = "train"
        out[(y >= self.val_years[0]) & (y <= self.val_years[1])] = "val"
        out[(y >= self.test_years[0]) & (y <= self.test_years[1])] = "test"
        for next_start_year in (self.val_years[0], self.test_years[0]):
            boundary = pd.Timestamp(year=next_start_year, month=1, day=1)
            cut = (d >= boundary - pd.Timedelta(days=self.embargo_days)) & (d < boundary)
            out[cut] = ""
        return out


def spatial_blocks(n_rows: int, n_cols: int, block_cells: int) -> np.ndarray:
    """Block id per grid cell for square blocks of ``block_cells`` × ``block_cells``."""
    rb = np.arange(n_rows) // block_cells
    cb = np.arange(n_cols) // block_cells
    n_cb = int(cb.max()) + 1
    return rb[:, None] * n_cb + cb[None, :]


def assign_block_folds(
    block_id: np.ndarray,
    positives: np.ndarray,
    valid: np.ndarray,
    n_folds: int,
    seed: int = 0,
) -> dict[int, int]:
    """Greedy assignment of blocks to folds balancing positive counts.

    Args:
        block_id: (R, C) block ids.
        positives: (R, C) count of positive cell-days per cell (training years only).
        valid: (R, C) bool, cells in the study domain.
    Returns:
        mapping block_id -> fold.
    """
    rng = np.random.default_rng(seed)
    blocks = np.unique(block_id[valid])
    pos = {b: float(positives[(block_id == b) & valid].sum()) for b in blocks}
    order = sorted(blocks, key=lambda b: (-pos[b], rng.random()))
    load = np.zeros(n_folds)
    n_in = np.zeros(n_folds)
    mapping: dict[int, int] = {}
    for b in order:
        f = int(np.lexsort((n_in, load))[0])  # least positives, then fewest blocks
        mapping[int(b)] = f
        load[f] += pos[b]
        n_in[f] += 1
    return mapping


def fold_masks(
    block_id: np.ndarray,
    mapping: dict[int, int],
    fold: int,
    buffer_cells: int,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(train_mask, test_mask) for one fold. Training excludes cells within ``buffer_cells``
    (Chebyshev distance) of any test cell."""
    fold_of = np.vectorize(lambda b: mapping.get(int(b), -1))(block_id)
    test = (fold_of == fold) & valid
    if buffer_cells > 0:
        from himfire.labels import _neighbourhood_max

        near_test = _neighbourhood_max(test[None].astype(float), 2 * buffer_cells + 1)[0] > 0
    else:
        near_test = test
    train = valid & ~near_test & (fold_of >= 0)
    return train, test
