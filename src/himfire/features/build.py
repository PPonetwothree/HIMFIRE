"""Builders for tabular samples and DL tensors (BLUEPRINT §7.3–7.4).

TODO(M2): implement
- ``build_tabular(cube, labels, split, config)``: all positives + stratified negatives
  (state × month × elevation band), sample weights, written to parquet per split.
- ``DLPatchDataset``: (T, C, 64, 64) patches + (3, 64, 64) targets + loss mask, patches
  confined to training area for spatial folds.
- ``correct_subsampled_probability``: implemented below.
"""

from __future__ import annotations

import numpy as np


def correct_subsampled_probability(p_s, negative_weight: float):
    """Map probabilities from a model trained on negatives subsampled at rate 1/w back to the
    population base rate: p = p_s / (p_s + (1 - p_s) * w)."""
    p_s = np.asarray(p_s, float)
    return p_s / (p_s + (1.0 - p_s) * negative_weight)
