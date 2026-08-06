from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from flowtaxi.ml.network import ConditionalVectorFieldMLP

TINY_MODEL_CONFIG: dict[str, Any] = {
    "data_dim": 2,
    "condition_dim": 2,
    "hour_emb_dim": 4,
    "time_emb_dim": 8,
    "spatial_fourier_features": 0,
    "spatial_fourier_scale": 1.0,
    "hidden_dim": 16,
    "num_residual_blocks": 1,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _build_tiny_model() -> ConditionalVectorFieldMLP:
    return ConditionalVectorFieldMLP(
        data_dim=2,
        condition_dim=2,
        hour_emb_dim=4,
        time_emb_dim=8,
        spatial_fourier_features=0,
        spatial_fourier_scale=1.0,
        hidden_dim=16,
        num_residual_blocks=1,
    )


@pytest.fixture
def tiny_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    torch.manual_seed(1234)
    model = _build_tiny_model()

    model_path = model_dir / "model.safetensors"
    state_dict: dict[str, torch.Tensor] = {
        key: value.detach().cpu() for key, value in model.state_dict().items()
    }
    save_file(state_dict, str(model_path))

    model_sha256 = _sha256_file(model_path)

    normalizer_payload = {
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "mean": [585_000.0, 4_511_000.0],
        "std": [500.0, 500.0],
        "bounds_lonlat": {
            "min_lon": -74.05,
            "max_lon": -73.70,
            "min_lat": 40.55,
            "max_lat": 40.90,
        },
    }
    (model_dir / "normalizer.json").write_text(
        json.dumps(normalizer_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metadata_payload = {
        "model_type": "conditional_rectified_flow",
        "conditioned_on": ["weekday_hour"],
        "data_source": "synthetic-test-fixture",
        "model_config": TINY_MODEL_CONFIG,
        "normalizer_sha256": _sha256_file(model_dir / "normalizer.json"),
        "model_sha256": model_sha256,
        "git_commit": "test",
        "params_sha256": "test",
        "wandb_run_url": None,
        "training_finished_at": "2026-01-01T00:00:00Z",
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lons: list[float] = []
    lats: list[float] = []
    hours: list[int] = []
    zone_ids: list[int] = []
    h3_cells: list[str] = []

    for hour in range(24):
        for idx in range(60):
            lons.append(-73.99 + (hour - 12) * 0.0005 + idx * 0.00001)
            lats.append(40.75 + (idx - 30) * 0.0001)
            hours.append(hour)
            zone_ids.append(100 + hour)
            h3_cells.append(f"fixture-{hour}-{idx % 5}")

    reference_table = pa.Table.from_pydict(
        {
            "lon": lons,
            "lat": lats,
            "dropoff_hour": hours,
            "zone_id": zone_ids,
            "h3_r9": h3_cells,
        }
    )
    pq.write_table(reference_table, model_dir / "reference_points.parquet")

    return model_dir


@pytest.fixture
def api_client(
    tiny_model_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setenv("FLOWTAXI_APP_ENV", "test")
    monkeypatch.setenv("FLOWTAXI_MODEL_DIR", str(tiny_model_dir))
    monkeypatch.setenv("FLOWTAXI_ALLOWED_ORIGINS", '["http://testserver"]')
    monkeypatch.setenv("FLOWTAXI_TORCH_NUM_THREADS", "1")

    from services.api.main import create_app

    from flowtaxi.core.config import get_settings

    get_settings.cache_clear()
    app = create_app()

    try:
        with TestClient(app) as client:
            yield client
    finally:
        get_settings.cache_clear()
