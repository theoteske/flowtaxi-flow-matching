import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file

from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.serving.model_registry import ModelBundle, sha256_file

# -----------------------------------------------------------------------------
# Synthetic Test Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def toy_model_config() -> dict[str, Any]:
    return {
        "data_dim": 2,
        "condition_dim": 2,
        "hour_emb_dim": 16,
        "time_emb_dim": 32,
        "spatial_fourier_features": 2,
        "spatial_fourier_scale": 4.0,
        "hidden_dim": 16,
        "num_residual_blocks": 1,
    }


@pytest.fixture
def toy_normalizer_payload() -> dict[str, Any]:
    return {
        "mean": [585000.0, 4511000.0],
        "std": [4200.0, 6200.0],
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "bounds_lonlat": {
            "min_lon": -74.05,
            "max_lon": -73.70,
            "min_lat": 40.55,
            "max_lat": 40.90,
        },
    }


@pytest.fixture
def toy_model_dir(
    tmp_path: Path,
    toy_model_config: dict[str, Any],
    toy_normalizer_payload: dict[str, Any],
) -> Path:
    model_dir = tmp_path / "toy_model_bundle"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create model weights and safetensors
    torch.manual_seed(42)
    model = ConditionalVectorFieldMLP(**toy_model_config)
    model_path = model_dir / "model.safetensors"
    save_file(model.state_dict(), str(model_path))
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # 2. Create normalizer.json
    normalizer_path = model_dir / "normalizer.json"
    normalizer_path.write_text(json.dumps(toy_normalizer_payload), encoding="utf-8")
    normalizer_sha = hashlib.sha256(normalizer_path.read_bytes()).hexdigest()

    # 3. Create metadata.json
    metadata_payload = {
        "model_config": toy_model_config,
        "model_sha256": model_sha,
        "normalizer_sha256": normalizer_sha,
        "solver_defaults": {"solver": "midpoint", "steps": 48},
    }
    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata_payload), encoding="utf-8")

    # 4. Create reference_points.parquet
    ref_table = pa.Table.from_pydict(
        {
            "lon": [-73.98, -73.97, -73.96, -73.95, -73.94],
            "lat": [40.75, 40.76, 40.77, 40.78, 40.79],
            "dropoff_hour": [18, 18, 18, 18, 9],
        }
    )
    pq.write_table(ref_table, model_dir / "reference_points.parquet")

    return model_dir


# -----------------------------------------------------------------------------
# 1. sha256_file Utility Tests
# -----------------------------------------------------------------------------


def test_sha256_file_valid(tmp_path: Path) -> None:
    test_file = tmp_path / "test.bin"
    content = b"FlowTaxi serving bundle sha256 test"
    test_file.write_bytes(content)

    expected_sha = hashlib.sha256(content).hexdigest()
    assert sha256_file(test_file) == expected_sha


def test_sha256_file_missing(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing.bin"
    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        sha256_file(missing_file)


# -----------------------------------------------------------------------------
# 2. ModelBundle Load & Integration Tests
# -----------------------------------------------------------------------------


def test_model_bundle_load_success(toy_model_dir: Path) -> None:
    device = torch.device("cpu")
    bundle = ModelBundle.load(toy_model_dir, device=device)

    # Model evaluation state & parameters frozen
    assert isinstance(bundle.model, torch.nn.Module)
    assert not getattr(bundle.model, "training", False)
    for param in bundle.model.parameters():
        assert not param.requires_grad

    # Forward pass sanity check
    from flowtaxi.ml.conditioning import encode_hour

    x = torch.zeros((2, 2))
    t = torch.tensor([[0.5], [0.5]])
    cond = encode_hour(torch.tensor([18, 18]))
    out = bundle.model(x, t, cond)
    assert out.shape == (2, 2)

    # CoordinateNormalizer integration check
    assert bundle.normalizer.projected_crs == "EPSG:32618"
    lonlat = bundle.normalizer.normalized_to_lonlat(np.zeros((1, 2)))
    assert lonlat.shape == (1, 2)

    # Reference points check
    assert 18 in bundle.reference_by_hour
    assert 9 in bundle.reference_by_hour
    assert bundle.reference_by_hour[18].shape == (4, 2)
    assert bundle.reference_by_hour[9].shape == (1, 2)


def test_model_bundle_sha256_mismatch(toy_model_dir: Path) -> None:
    metadata_path = toy_model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # Corrupt model_sha256
    metadata["model_sha256"] = "0000000000000000000000000000000000000000000000000000000000000000"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="Model SHA mismatch"):
        ModelBundle.load(toy_model_dir, device=torch.device("cpu"))


def test_normalizer_sha256_mismatch(toy_model_dir: Path) -> None:
    metadata_path = toy_model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # Corrupt normalizer_sha256
    metadata["normalizer_sha256"] = (
        "0000000000000000000000000000000000000000000000000000000000000000"
    )
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="Normalizer SHA mismatch"):
        ModelBundle.load(toy_model_dir, device=torch.device("cpu"))


def test_model_bundle_missing_model_config(toy_model_dir: Path) -> None:
    metadata_path = toy_model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["model_config"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(
        ValueError, match=r"metadata\.json must contain object field 'model_config'"
    ):
        ModelBundle.load(toy_model_dir, device=torch.device("cpu"))


def test_model_bundle_missing_file(toy_model_dir: Path) -> None:
    (toy_model_dir / "model.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        ModelBundle.load(toy_model_dir, device=torch.device("cpu"))


# -----------------------------------------------------------------------------
# 3. ModelBundle Subsampling & Reference Points Tests
# -----------------------------------------------------------------------------


def test_reference_points_for_hour_subsampling(toy_model_dir: Path) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))

    # Hour 18 has 4 points. Requesting 2 points with seed 42
    pts_a = bundle.reference_points_for_hour(target_hour=18, n_points=2, seed=42)
    pts_b = bundle.reference_points_for_hour(target_hour=18, n_points=2, seed=42)

    assert pts_a.shape == (2, 2)
    assert np.array_equal(pts_a, pts_b)  # Deterministic by seed

    # Different seed yields different order / choice if distinct
    pts_c = bundle.reference_points_for_hour(target_hour=18, n_points=2, seed=123)
    assert pts_c.shape == (2, 2)


def test_reference_points_for_hour_overflow_n_points(toy_model_dir: Path) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))

    # Hour 18 has 4 points. Requesting 10 returns all 4 points
    pts = bundle.reference_points_for_hour(target_hour=18, n_points=10, seed=42)
    assert pts.shape == (4, 2)


def test_reference_points_for_hour_zero_n_points(toy_model_dir: Path) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))
    pts = bundle.reference_points_for_hour(target_hour=18, n_points=0, seed=42)
    assert pts.shape == (0, 2)


def test_reference_points_for_hour_missing_hour(toy_model_dir: Path) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))

    with pytest.raises(KeyError, match="No reference points available for hour 5"):
        bundle.reference_points_for_hour(target_hour=5, n_points=2, seed=42)


@pytest.mark.parametrize("invalid_hour", [-1, 24])
def test_reference_points_for_hour_invalid_hour(toy_model_dir: Path, invalid_hour: int) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="target_hour must be in \\[0, 23\\]"):
        bundle.reference_points_for_hour(target_hour=invalid_hour, n_points=2, seed=42)


def test_reference_points_for_hour_negative_n_points(toy_model_dir: Path) -> None:
    bundle = ModelBundle.load(toy_model_dir, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="n_points must be non-negative"):
        bundle.reference_points_for_hour(target_hour=18, n_points=-5, seed=42)
