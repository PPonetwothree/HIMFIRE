"""Evaluation metrics (BLUEPRINT §9.5). Computed on the full held-out population."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _clean(y_true, y_prob, weight=None):
    y_true = np.asarray(y_true, float).ravel()
    y_prob = np.asarray(y_prob, float).ravel()
    ok = ~(np.isnan(y_true) | np.isnan(y_prob))
    w = None if weight is None else np.asarray(weight, float).ravel()[ok]
    return y_true[ok].astype(int), y_prob[ok], w


def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    """ECE with equal-mass bins."""
    y, p, _ = _clean(y_true, y_prob)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    n = len(p)
    return float(sum(len(b) / n * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def threshold_metrics(y_true, y_prob, threshold: float) -> dict[str, float]:
    y, p, _ = _clean(y_true, y_prob)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "false_alarms_per_1000": 1000.0 * fp / len(y),
    }


def top_k_capture(y_true, y_prob, frac: float) -> float:
    """Share of positives inside the top ``frac`` of cell-days by predicted risk."""
    y, p, _ = _clean(y_true, y_prob)
    k = max(1, round(frac * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / max(1, y.sum()))


def best_threshold(y_true, y_prob, beta: float = 2.0) -> float:
    """Threshold maximising F-beta. Fit on VALIDATION data only."""
    y, p, _ = _clean(y_true, y_prob)
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp)
    rec = tp / max(1, ys.sum())
    b2 = beta**2
    with np.errstate(invalid="ignore", divide="ignore"):
        f = (1 + b2) * prec * rec / (b2 * prec + rec)
    i = int(np.nanargmax(f))
    return float(p[order][i])


def evaluate(y_true, y_prob, threshold: float | None = None, top_fracs=(0.01, 0.05, 0.10)) -> dict:
    y, p, _ = _clean(y_true, y_prob)
    out = {
        "n": len(y),
        "n_pos": int(y.sum()),
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if y.any() else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }
    for f in top_fracs:
        out[f"capture_top_{int(f * 100)}pct"] = top_k_capture(y, p, f)
    if threshold is not None:
        out.update(threshold_metrics(y, p, threshold))
    return out
