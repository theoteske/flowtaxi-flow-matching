from __future__ import annotations

import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from flowtaxi.data.schema import load_data_params

console = Console()

RAW_TRIP_FILENAME = "tlc_tripdata.parquet"
ZONES_FILENAME = "taxi_zones.zip"


def _progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def _download_file(
    *,
    url: str,
    destination: Path,
    overwrite: bool,
    timeout_seconds: float,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0 and not overwrite:
        console.print(f"[green]Skipping existing file:[/green] {destination}")
        return

    tmp_path = destination.with_name(f"{destination.name}.tmp")
    tmp_path.unlink(missing_ok=True)

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FlowTaxi/0.1 data downloader"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            length_header = response.headers.get("Content-Length")
            total = int(length_header) if length_header and length_header.isdigit() else None

            bytes_written = 0
            with _progress() as progress:
                task = progress.add_task(f"Downloading {destination.name}", total=total)

                with tmp_path.open("wb") as file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break

                        file.write(chunk)
                        bytes_written += len(chunk)
                        progress.update(task, advance=len(chunk))

        if bytes_written == 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded zero bytes from {url}")

        tmp_path.replace(destination)

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url} to {destination}") from exc


def _verify_zip(path: Path) -> None:
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"Downloaded taxi zone artifact is not a valid zip file: {path}")


def run(
    params_file: Annotated[
        Path,
        typer.Option(
            "--params-file",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to params.yaml.",
        ),
    ] = Path("params.yaml"),
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", file_okay=False, help="Directory for raw TLC trip data."),
    ] = Path("data/raw"),
    external_dir: Annotated[
        Path,
        typer.Option("--external-dir", file_okay=False, help="Directory for external artifacts."),
    ] = Path("data/external"),
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing nonempty files."),
    ] = False,
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout-seconds", min=1.0, help="HTTP request timeout in seconds."),
    ] = 60.0,
) -> None:
    params = load_data_params(params_file)

    trip_path = raw_dir / RAW_TRIP_FILENAME
    zones_path = external_dir / ZONES_FILENAME

    console.print("[bold]FlowTaxi data download[/bold]")
    console.print(f"Trip URL:  {params.trip_url}")
    console.print(f"Zones URL: {params.zones_url}")

    _download_file(
        url=params.trip_url,
        destination=trip_path,
        overwrite=overwrite,
        timeout_seconds=timeout_seconds,
    )

    _download_file(
        url=params.zones_url,
        destination=zones_path,
        overwrite=overwrite,
        timeout_seconds=timeout_seconds,
    )

    _verify_zip(zones_path)

    console.print("[green]Download artifacts are ready.[/green]")
    console.print(f"Raw trip parquet: {trip_path}")
    console.print(f"Taxi zones zip:   {zones_path}")


def main() -> None:
    typer.run(run)


if __name__ == "__main__":
    main()
