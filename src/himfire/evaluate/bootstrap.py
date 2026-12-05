"""Space-time block bootstrap for CIs and paired model comparisons (BLUEPRINT §9.5)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def block_bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_prob: np.ndarray | tuple[np.ndarray, np.ndarray],
    block_ids: np.ndarray,
    n_replicates: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Resample whole blocks (space-block × time-block ids) with replacement.

    If ``y_prob`` is a tuple (a, b), returns the CI of metric(a) - metric(b) on the same
    resamples (paired comparison).
    """
    rng = np.random.default_rng(seed)
    blocks = np.unique(block_ids)
    index = {b: np.flatnonzero(block_ids == b) for b in blocks}
    paired = isinstance(y_prob, tuple)

    def stat(idx):
        if paired:
            return metric(y_true[idx], y_prob[0][idx]) - metric(y_true[idx], y_prob[1][idx])
        return metric(y_true[idx], y_prob[idx])

    point = stat(np.arange(len(y_true)))
    reps = np.empty(n_replicates)
    for r in range(n_replicates):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        reps[r] = stat(np.concatenate([index[b] for b in pick]))
    lo, hi = np.nanquantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi)}
