import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from flowtaxi.data.download import (
    _download_file,
    _verify_zip,
    main,
    run,
)


class DummyResponse:
    def __init__(self, data: bytes, headers: dict[str, str] | None = None) -> None:
        self._data_stream = io.BytesIO(data)
        self.headers = headers or {}

    def read(self, amt: int = -1) -> bytes:
        return self._data_stream.read(amt)

    def __enter__(self) -> "DummyResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


@pytest.fixture
def valid_zip_path(tmp_path: Path) -> Path:
    zip_file = tmp_path / "valid.zip"
    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("test.txt", "dummy content")
    return zip_file


# -----------------------------------------------------------------------------
# 1. _verify_zip Tests
# -----------------------------------------------------------------------------


def test_verify_zip_valid(valid_zip_path: Path) -> None:
    # Should not raise
    _verify_zip(valid_zip_path)


def test_verify_zip_invalid(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.zip"
    invalid_path.write_text("this is not a zip file content")

    with pytest.raises(RuntimeError, match=r"not a valid zip file"):
        _verify_zip(invalid_path)


# -----------------------------------------------------------------------------
# 2. _download_file Skipping & Overwrite Tests
# -----------------------------------------------------------------------------


def test_download_file_skip_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "existing.parquet"
    destination.write_bytes(b"existing content")

    urlopen_called = False

    def mock_urlopen(*_args: Any, **_kwargs: Any) -> None:
        nonlocal urlopen_called
        urlopen_called = True

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    _download_file(
        url="http://example.com/test.parquet",
        destination=destination,
        overwrite=False,
        timeout_seconds=10.0,
    )

    assert not urlopen_called
    assert destination.read_bytes() == b"existing content"


def test_download_file_overwrite_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "existing.parquet"
    destination.write_bytes(b"old content")

    def mock_urlopen(*_args: Any, **_kwargs: Any) -> DummyResponse:
        return DummyResponse(b"new content", headers={"Content-Length": "11"})

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    _download_file(
        url="http://example.com/test.parquet",
        destination=destination,
        overwrite=True,
        timeout_seconds=10.0,
    )

    assert destination.read_bytes() == b"new content"
    assert not destination.with_name("existing.parquet.tmp").exists()


# -----------------------------------------------------------------------------
# 3. Atomic Download & Error Handling Tests
# -----------------------------------------------------------------------------


def test_download_file_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "sample.parquet"

    def mock_urlopen(*_args: Any, **_kwargs: Any) -> DummyResponse:
        return DummyResponse(b"parquet binary data", headers={"Content-Length": "19"})

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    _download_file(
        url="http://example.com/sample.parquet",
        destination=destination,
        overwrite=False,
        timeout_seconds=10.0,
    )

    assert destination.exists()
    assert destination.read_bytes() == b"parquet binary data"
    assert not tmp_path.joinpath("sample.parquet.tmp").exists()


def test_download_file_zero_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "empty.parquet"

    def mock_urlopen(*_args: Any, **_kwargs: Any) -> DummyResponse:
        return DummyResponse(b"", headers={"Content-Length": "0"})

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(RuntimeError, match=r"Downloaded zero bytes"):
        _download_file(
            url="http://example.com/empty.parquet",
            destination=destination,
            overwrite=False,
            timeout_seconds=10.0,
        )

    assert not destination.exists()
    assert not tmp_path.joinpath("empty.parquet.tmp").exists()


def test_download_file_network_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "failed.parquet"

    def mock_urlopen(*_args: Any, **_kwargs: Any) -> None:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(RuntimeError, match=r"Failed to download"):
        _download_file(
            url="http://example.com/failed.parquet",
            destination=destination,
            overwrite=False,
            timeout_seconds=10.0,
        )

    assert not destination.exists()
    assert not tmp_path.joinpath("failed.parquet.tmp").exists()


# -----------------------------------------------------------------------------
# 4. CLI Entrypoint Runner Tests
# -----------------------------------------------------------------------------


def test_run_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text("""data:
  source: tlc_yellow_gps
  year: 2015
  month: 1
  trip_url: "https://example.com/trip.parquet"
  zones_url: "https://example.com/zones.zip"
  borough: Manhattan
  weekdays_only: true
  demo_default_hour: 18
  allow_zone_sampling_fallback: false
  bbox_lonlat:
    min_lon: -74.05
    max_lon: -73.70
    min_lat: 40.55
    max_lat: 40.90
  projected_crs: EPSG:32618
  max_train_points: 500000
  max_val_points: 50000
  max_test_points: 50000
  reference_points_per_hour: 2000
  seed: 42
""")

    raw_dir = tmp_path / "raw"
    external_dir = tmp_path / "external"

    downloaded_urls: list[str] = []

    def mock_download_file(
        *, url: str, destination: Path, overwrite: bool, timeout_seconds: float
    ) -> None:
        _ = (overwrite, timeout_seconds)
        downloaded_urls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if "zones.zip" in str(destination):
            with zipfile.ZipFile(destination, "w") as zf:
                zf.writestr("zone.txt", "zone data")
        else:
            destination.write_bytes(b"parquet bytes")

    monkeypatch.setattr("flowtaxi.data.download._download_file", mock_download_file)

    run(
        params_file=params_file,
        raw_dir=raw_dir,
        external_dir=external_dir,
        overwrite=True,
        timeout_seconds=15.0,
    )

    assert downloaded_urls == [
        "https://example.com/trip.parquet",
        "https://example.com/zones.zip",
    ]
    assert (raw_dir / "tlc_tripdata.parquet").exists()
    assert (external_dir / "taxi_zones.zip").exists()


def test_main_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    import typer

    called = False

    def mock_typer_run(func: Any) -> None:
        nonlocal called
        called = True
        assert func is run

    monkeypatch.setattr(typer, "run", mock_typer_run)
    main()
    assert called
