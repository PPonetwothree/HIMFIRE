"""`himfire` command-line interface."""

from __future__ import annotations

from datetime import date

import typer

from himfire.config import load_config

app = typer.Typer(help="HIMFIRE research pipeline", no_args_is_help=True)
download_app = typer.Typer(help="Download raw data")
app.add_typer(download_app, name="download")


@app.command()
def grid_info() -> None:
    """Print the HIMFIRE grid definition."""
    from himfire.grid import HimfireGrid

    cfg = load_config("base")
    g = HimfireGrid.from_bbox(tuple(cfg["study_area"]["bbox_wsen"]), cfg["grid"]["cell_size_m"], cfg["grid"]["crs_proj4"])
    typer.echo(f"shape (rows, cols): {g.shape}  cells: {g.n_cells}")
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
        bbox_wsen=base["study_area"]["bbox_wsen"],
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

    cc = load_config("data/cds")
    cds.download_era5_land(
        cc["datasets"]["era5_land"]["variable_groups"],
        range(start_year, end_year + 1),
        cc["area_nwse"],
        cc["out_dir"],
    )


if __name__ == "__main__":
    app()
