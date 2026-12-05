"""Administrative boundaries (BLUEPRINT §3.1).

Default: geoBoundaries gbOpen for India (ADM1 states, ADM2 districts), CC-BY 4.0.
Swap for Survey of India / Bhuvan boundaries by dropping a GeoPackage at the same paths with
the same columns (``state``, ``district``, ``division``, ``source``, ``version``).
"""

from __future__ import annotations

import re
from pathlib import Path

import requests

GB_API = "https://www.geoboundaries.org/api/current/gbOpen/IND/{level}/"

# Alternative spellings seen across boundary datasets -> canonical district name.
DISTRICT_ALIASES = {
    "garhwal": "Pauri Garhwal",
    "pauri": "Pauri Garhwal",
    "pauri garhwal": "Pauri Garhwal",
    "tehri": "Tehri Garhwal",
    "tehri garhwal": "Tehri Garhwal",
    "udam singh nagar": "Udham Singh Nagar",
    "udham singh nagar": "Udham Singh Nagar",
    "hardwar": "Haridwar",
    "haridwar": "Haridwar",
    "dehra dun": "Dehradun",
    "dehradun": "Dehradun",
    "naini tal": "Nainital",
    "nainital": "Nainital",
    "rudra prayag": "Rudraprayag",
    "rudraprayag": "Rudraprayag",
    "champawat": "Champawat",
    "almora": "Almora",
    "bageshwar": "Bageshwar",
    "pithoragarh": "Pithoragarh",
    "chamoli": "Chamoli",
    "uttarkashi": "Uttarkashi",
    "uttar kashi": "Uttarkashi",
}


def normalise_district(name: str) -> str | None:
    key = re.sub(r"[^a-z ]", " ", name.lower())
    key = re.sub(r"\s+", " ", key).strip()
    key = key.removesuffix(" district").strip()
    return DISTRICT_ALIASES.get(key)


def geoboundaries_meta(level: str, session: requests.Session | None = None) -> dict:
    s = session or requests.Session()
    r = s.get(GB_API.format(level=level), timeout=60)
    r.raise_for_status()
    return r.json()


def download_geoboundaries(out_dir: str | Path, levels=("ADM1", "ADM2")) -> dict[str, Path]:
    """Download full-resolution geoBoundaries GeoJSON for India. Returns {level: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    paths = {}
    for level in levels:
        meta = geoboundaries_meta(level, s)
        path = out / f"geoBoundaries-IND-{level}.geojson"
        if not path.exists():
            r = s.get(meta["gjDownloadURL"], timeout=600)
            r.raise_for_status()
            path.write_bytes(r.content)
        (out / f"geoBoundaries-IND-{level}.meta.json").write_text(_meta_json(meta))
        paths[level] = path
    return paths


def _meta_json(meta: dict) -> str:
    import json

    keep = ("boundaryID", "boundaryName", "boundaryYearRepresented", "boundarySource", "boundaryLicense", "buildDate", "gjDownloadURL")
    return json.dumps({k: meta.get(k) for k in keep}, indent=2)


def build_study_layers(adm1_path, adm2_path, state: str, divisions: dict[str, list[str]], out_dir, source: str = "geoBoundaries gbOpen"):
    """Write states.gpkg (one polygon) and districts.gpkg (with division) for the study state.

    Districts are selected by overlap with the state polygon (> 50% of district area), then
    mapped to divisions by name. Unmatched names raise with the list, so nothing is silently
    dropped.
    """
    import geopandas as gpd

    adm1 = gpd.read_file(adm1_path)
    st = adm1[adm1["shapeName"].str.lower() == state.lower()]
    if len(st) != 1:
        raise ValueError(f"State {state!r} not found uniquely in ADM1; names: {sorted(adm1['shapeName'])[:50]}")
    st = st[["shapeName", "geometry"]].rename(columns={"shapeName": "state"})

    adm2 = gpd.read_file(adm2_path).to_crs(st.crs)
    area_crs = "+proj=aea +lat_1=29.5 +lat_2=32.5 +lat_0=31 +lon_0=78.3 +datum=WGS84 +units=m"
    a2 = adm2.to_crs(area_crs)
    s_geom = st.to_crs(area_crs).geometry.iloc[0]
    frac = a2.geometry.intersection(s_geom).area / a2.geometry.area
    d = adm2[frac.to_numpy() > 0.5].copy()
    d["district"] = d["shapeName"].map(normalise_district)
    unknown = sorted(d.loc[d["district"].isna(), "shapeName"])
    if unknown:
        raise ValueError(f"Unmapped district names (add to DISTRICT_ALIASES): {unknown}")
    div_of = {name: div for div, names in divisions.items() for name in names}
    d["division"] = d["district"].map(div_of)
    missing = sorted(set(div_of) - set(d["district"]))
    if missing:
        raise ValueError(f"Districts expected but not found in ADM2: {missing}")
    d = d[["district", "division", "geometry"]]
    for gdf in (st, d):
        gdf["source"] = source
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st.to_file(out / "states.gpkg", driver="GPKG")
    d.to_file(out / "districts.gpkg", driver="GPKG")
    return st, d
