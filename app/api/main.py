"""HIMFIRE research dashboard API (PRD §6). Skeleton.

Every metric served here is read from results/ produced by the pipeline. There are no
hard-coded or placeholder values: when nothing has been run, endpoints return empty lists.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException

RESULTS = Path(__file__).resolve().parents[2] / "results"
DISCLAIMER = (
    "Research prototype. Predicts satellite-observed fire detections in historical hindcasts. "
    "Not an operational warning system."
)

app = FastAPI(title="HIMFIRE API", version="0.0.1", description=DISCLAIMER)


def _runs() -> list[dict]:
    runs = []
    for mfile in sorted(RESULTS.glob("*/*/metrics.json")):
        run_dir = mfile.parent
        runs.append({
            "experiment": run_dir.parent.name,
            "run_id": run_dir.name,
            "metrics": json.loads(mfile.read_text()),
        })
    return runs


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.get("/runs")
def list_runs() -> list[dict]:
    return _runs()


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    for r in _runs():
        if r["run_id"] == run_id:
            return r
    raise HTTPException(404, "run not found")


# TODO(M6): /predictions, /cells/{id}, /cells/{id}/timeseries, /regions/.../summary,
# /scenario, /explain/..., /detections (PRD §6 API table).
