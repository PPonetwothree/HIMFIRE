"""Post-hoc calibration fitted on VALIDATION predictions (BLUEPRINT §8.5)."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def fit_isotonic(p_val, y_val) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val, y_val)


def fit_platt(p_val, y_val) -> LogisticRegression:
    logit = np.log(np.clip(p_val, 1e-7, 1 - 1e-7) / (1 - np.clip(p_val, 1e-7, 1 - 1e-7)))
    return LogisticRegression().fit(logit.reshape(-1, 1), y_val)
