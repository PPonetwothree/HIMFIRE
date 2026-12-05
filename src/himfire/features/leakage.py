"""Issue-time leakage checks on configs/features.yaml (CLAUDE.md rule 3)."""

from __future__ import annotations

from typing import Any

BANNED_SOURCES_WITHOUT_LAG = {"mcd43a4": 9}


def check_feature_spec(spec: dict[str, Any]) -> list[str]:
    """Return a list of violations (empty = OK)."""
    problems: list[str] = []
    forbidden = set(spec.get("forbidden_features", []))
    for group, feats in spec["groups"].items():
        for f in feats:
            name = f["name"]
            if name in forbidden:
                problems.append(f"{group}.{name}: forbidden identifier feature")
            if f.get("static"):
                continue
            win = f.get("window_days")
            if win is None:
                problems.append(f"{group}.{name}: dynamic feature without window_days")
                continue
            start, end = win
            lag = f.get("availability_lag_days", 0)
            if start > end:
                problems.append(f"{group}.{name}: window start after end")
            if end + lag > 0:
                problems.append(f"{group}.{name}: uses data after issue day t (end={end}, lag={lag})")
            src = str(f.get("source", "")).lower()
            if src in BANNED_SOURCES_WITHOUT_LAG and end > -BANNED_SOURCES_WITHOUT_LAG[src]:
                problems.append(f"{group}.{name}: {src} needs lag >= {BANNED_SOURCES_WITHOUT_LAG[src]} days")
    return problems
