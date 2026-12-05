"""NASA FIRMS Area API downloader (BLUEPRINT §4.1).

URL: {api_base}/{MAP_KEY}/{SOURCE}/{W,S,E,N}/{DAY_RANGE}/{YYYY-MM-DD}; DAY_RANGE is 1-10.
Writes one CSV per request to data/raw/firms/<SOURCE>/<start>_<days>.csv and a manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests


def date_chunks(start: date, end: date, day_range: int = 10) -> Iterator[tuple[date, int]]:
    """Yield (chunk_start, n_days) covering [start, end] inclusive with n_days <= day_range."""
    if not 1 <= day_range <= 10:
        raise ValueError("FIRMS DAY_RANGE must be between 1 and 10")
    d = start
    while d <= end:
        n = min(day_range, (end - d).days + 1)
        yield d, n
        d += timedelta(days=n)


def build_url(api_base: str, map_key: str, source: str, bbox_wsen, start: date, n_days: int) -> str:
    area = ",".join(f"{v:g}" for v in bbox_wsen)
    return f"{api_base.rstrip('/')}/{map_key}/{source}/{area}/{n_days}/{start.isoformat()}"


def download(
    source: str,
    bbox_wsen,
    start: date,
    end: date,
    out_dir: str | Path,
    api_base: str = "https://firms.modaps.eosdis.nasa.gov/api/area/csv",
    map_key: str | None = None,
    day_range: int = 10,
    sleep_seconds: float = 1.0,
    session: requests.Session | None = None,
) -> Path:
    """Download FIRMS detections for a source over [start, end]. Idempotent. Returns out dir."""
    map_key = map_key or os.environ.get("FIRMS_MAP_KEY")
    if not map_key:
        raise RuntimeError("Set FIRMS_MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key/)")
    out = Path(out_dir) / source
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}
    s = session or requests.Session()
    for chunk_start, n in date_chunks(start, end, day_range):
        fname = f"{chunk_start.isoformat()}_{n}.csv"
        fpath = out / fname
        if fpath.exists() and fname in manifest["files"]:
            continue
        url = build_url(api_base, map_key, source, bbox_wsen, chunk_start, n)
        for attempt in range(5):
            r = s.get(url, timeout=120)
            if r.status_code == 200 and not r.text.lower().startswith("invalid"):
                break
            time.sleep(2 ** attempt * 5)
        else:
            raise RuntimeError(f"FIRMS request failed for {source} {chunk_start} (+{n}d): {r.status_code}")
        fpath.write_bytes(r.content)
        manifest["files"][fname] = {
            "url": url.replace(map_key, "<MAP_KEY>"),
            "sha256": hashlib.sha256(r.content).hexdigest(),
            "bytes": len(r.content),
            "downloaded_utc": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        time.sleep(sleep_seconds)
    return out
