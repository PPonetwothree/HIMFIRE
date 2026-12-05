"""`himfire` command-line interface."""

from __future__ import annotations

from datetime import date

import typer

from himfire.config import load_config

app = typer.Typer(help="HIMFIRE research pipeline", no_args_is_help=True)
download_app = typer.Typer(help="Download raw data")
app.add_typer(download_app, name="download")


def _active_bbox(base: dict) -> list[float]:
    sa = base["study_area"]
    return sa["regions"][sa["active_region"]]["bbox_wsen"]


def _area_nwse(base: dict) -> list[float]:
    w, s, e, n = _active_bbox(base)
    return [n, w, s, e]


@app.command()
def grid_info() -> None:
    """Print the HIMFIRE grid definition."""
    from himfire.grid import HimfireGrid

    cfg = load_config("base")
    region = cfg["study_area"]["active_region"]
    g = HimfireGrid.for_region(cfg)
    typer.echo(f"region: {region}  shape (rows, cols): {g.shape}  cells: {g.n_cells}")
    typer.echo(f"offset in master grid (row, col): ({g.row_off}, {g.col_off})")
    typer.echo(f"transform: {g.transform}")


@app.command()
def check_features() -> None:
    """Run the issue-time leakage check on configs/features.yaml."""
    from himfire.features.leakage import check_feature_spec

    problems = check_feature_spec(load_config("features"))
    for p in problems:
        typer.echo(f"LEAK: {p}")
    raise typer.Exit(code=1 if problems else 0)


@download_app.command("firms")
def download_firms(source: str = "VIIRS_SNPP_SP", start: str | None = None, end: str | None = None) -> None:
    """Download FIRMS detections (needs FIRMS_MAP_KEY)."""
    from himfire.download import firms

    base = load_config("base")
    fc = load_config("data/firms")
    firms.download(
        source=source,
        bbox_wsen=_active_bbox(base),
        start=date.fromisoformat(start or base["period"]["start"]),
        end=date.fromisoformat(end or base["period"]["end"]),
        out_dir=fc["out_dir"],
        api_base=fc["api_base"],
        day_range=fc["day_range"],
        sleep_seconds=fc["sleep_seconds"],
    )


@download_app.command("era5-land")
def download_era5_land(start_year: int = 2011, end_year: int = 2025) -> None:
    """Download ERA5-Land hourly (needs ~/.cdsapirc). Starts 2011 for history features in Jan 2012."""
    from himfire.download import cds

    base = load_config("base")
    cc = load_config("data/cds")
    cds.download_era5_land(
        cc["datasets"]["era5_land"]["variable_groups"],
        range(start_year, end_year + 1),
        _area_nwse(base),
        cc["out_dir"],
        months=base["storage"]["era5_months"],
    )


@download_app.command("fwi")
def download_fwi(start_year: int = 2011, end_year: int = 2025) -> None:
    """Download CEMS fire danger indices from EWDS (needs EWDS licence + token)."""
    from himfire.download import cds

    base = load_config("base")
    cds.download_cems_fwi(range(start_year, end_year + 1), _area_nwse(base), load_config("data/cds")["out_dir"])


@download_app.command("boundaries")
def download_boundaries() -> None:
    """Download geoBoundaries India ADM1/ADM2 and write states.gpkg + districts.gpkg for the study state."""
    from pathlib import Path

    from himfire.download import boundaries

    base = load_config("base")
    sa = base["study_area"]
    region = sa["regions"][sa["active_region"]]
    out = Path(sa["boundaries"]["path"]).parent
    paths = boundaries.download_geoboundaries(out / "raw")
    if len(region["states"]) != 1:
        raise typer.BadParameter("build_study_layers currently supports one state per region")
    boundaries.build_study_layers(paths["ADM1"], paths["ADM2"], region["states"][0], sa["divisions"], out)
    typer.echo(f"wrote {out / 'states.gpkg'} and {out / 'districts.gpkg'}")


@download_app.command("ee-static")
def download_ee_static() -> None:
    """Submit Earth Engine exports for terrain, WorldCover, Hansen, MCD12Q1 (to Google Drive)."""
    from himfire.download import earthengine
    from himfire.grid import HimfireGrid

    tasks = earthengine.submit_static(HimfireGrid.for_region(load_config("base")))
    typer.echo(f"submitted {len(tasks)} tasks; watch them at https://code.earthengine.google.com/tasks")


@download_app.command("ee-modis")
def download_ee_modis(start_year: int = 2012, end_year: int = 2025) -> None:
    """Submit Earth Engine exports of season MODIS indices (8-day backward composites)."""
    from himfire.download import earthengine
    from himfire.grid import HimfireGrid

    tasks = earthengine.submit_modis(HimfireGrid.for_region(load_config("base")), range(start_year, end_year + 1))
    typer.echo(f"submitted {len(tasks)} tasks; watch them at https://code.earthengine.google.com/tasks")


@app.command()
def build_grid() -> None:
    """Rasterise boundaries onto the active-region grid -> data/processed/grid.nc."""
    from pathlib import Path

    import geopandas as gpd

    from himfire.grid import HimfireGrid
    from himfire.process.grid_build import build_grid_layers

    base = load_config("base")
    sa = base["study_area"]
    bdir = Path(sa["boundaries"]["path"]).parent
    ds = build_grid_layers(
        HimfireGrid.for_region(base),
        gpd.read_file(bdir / "states.gpkg"),
        gpd.read_file(bdir / "districts.gpkg"),
        sa["context_buffer_km"],
    )
    out = Path(base["paths"]["processed"]) / "grid.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    typer.echo(f"wrote {out}: in_state cells = {int(ds.in_state.sum())}, kept cells = {int(ds.keep.sum())}")


if __name__ == "__main__":
    app()
