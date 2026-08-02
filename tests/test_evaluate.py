from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file

from flowtaxi.ml.evaluate import (
    EvalConfig,
    EvaluationNormalizer,
    _load_model,
    _mean_metric,
    parse_eval_config,
    run_evaluation,
)
from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.ode_solver import SolverName


def _create_synthetic_eval_environment(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, Path]:
    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = data_dir / "taxi_points.parquet"

    model_dir = tmp_path / "models" / "production"
    model_dir.mkdir(parents=True, exist_ok=True)
    normalizer_path = model_dir / "normalizer.json"
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model.safetensors"

    metrics_path = tmp_path / "reports" / "metrics.json"
    figures_dir = tmp_path / "reports" / "figures"
    params_path = tmp_path / "params.yaml"

    # 1. Normalizer JSON
    normalizer_data = {
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "mean": [585000.0, 4511000.0],
        "std": [4200.0, 6200.0],
    }
    normalizer_path.write_text(json.dumps(normalizer_data))

    # 2. PyTorch Model & safetensors
    model_config: dict[str, Any] = {
        "data_dim": 2,
        "condition_dim": 2,
        "hour_emb_dim": 16,
        "time_emb_dim": 32,
        "spatial_fourier_features": 8,
        "spatial_fourier_scale": 2.0,
        "hidden_dim": 32,
        "num_residual_blocks": 1,
    }
    model = ConditionalVectorFieldMLP(**model_config)
    state_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if isinstance(v, torch.Tensor)
    }
    save_file(state_dict, str(model_path))

    # Model SHA256
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # 3. Metadata JSON
    metadata = {
        "model_type": "conditional_rectified_flow",
        "model_config": model_config,
        "model_sha256": model_sha,
        "wandb_run_url": "https://wandb.ai/mock/run",
    }
    metadata_path.write_text(json.dumps(metadata))

    # 4. Parquet Data with Test Split
    rng = np.random.default_rng(42)
    n_rows = 100
    x_norm = rng.standard_normal(n_rows).astype(np.float64)
    y_norm = rng.standard_normal(n_rows).astype(np.float64)
    lon = -73.98 + rng.standard_normal(n_rows) * 0.01
    lat = 40.75 + rng.standard_normal(n_rows) * 0.01
    hours = np.array([18] * 50 + [0] * 50, dtype=np.int64)
    h3_r9 = np.array(["892a1008903ffff"] * n_rows, dtype=str)
    splits = np.array(["test"] * n_rows, dtype=str)

    table = pa.Table.from_arrays(
        [
            pa.array(x_norm),
            pa.array(y_norm),
            pa.array(lon),
            pa.array(lat),
            pa.array(hours),
            pa.array(h3_r9),
            pa.array(splits),
        ],
        names=["x_norm", "y_norm", "lon", "lat", "dropoff_hour", "h3_r9", "split"],
    )
    pq.write_table(table, parquet_path)

    # 5. Params YAML
    params_content = """
data:
  seed: 42

eval:
  eval_hours: [18]
  h3_resolution: 9
  sliced_wasserstein_projections: 16

sample:
  n_eval_samples_per_hour: 20
  default_solver: midpoint
  default_steps: 8
"""
    params_path.write_text(params_content)

    return params_path, parquet_path, model_dir, metrics_path, figures_dir


def test_parse_eval_config() -> None:
    params = {
        "eval": {
            "eval_hours": [0, 12, 18],
            "h3_resolution": 9,
            "sliced_wasserstein_projections": 128,
        },
        "sample": {
            "n_eval_samples_per_hour": 1000,
            "default_solver": "rk4",
            "default_steps": 32,
        },
        "data": {"seed": 123},
    }

    cfg = parse_eval_config(params)
    assert isinstance(cfg, EvalConfig)
    assert cfg.eval_hours == [0, 12, 18]
    assert cfg.h3_resolution == 9
    assert cfg.swd_projections == 128
    assert cfg.n_eval_samples_per_hour == 1000
    assert cfg.solver == SolverName.RK4
    assert cfg.steps == 32
    assert cfg.seed == 123


def test_parse_eval_config_invalid_hours() -> None:
    invalid_params = {"eval": {"eval_hours": [0, 24]}}
    with pytest.raises(ValueError, match=r"eval\.eval_hours entries must be in \[0, 23\]"):
        parse_eval_config(invalid_params)


def test_evaluation_normalizer(tmp_path: Path) -> None:
    norm_path = tmp_path / "normalizer.json"
    norm_data = {
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "mean": [500000.0, 4000000.0],
        "std": [1000.0, 1000.0],
    }
    norm_path.write_text(json.dumps(norm_data))

    norm = EvaluationNormalizer.load(norm_path)
    assert np.array_equal(norm.mean, np.array([500000.0, 4000000.0]))

    # Test transformation
    norm_pts = np.array([[0.0, 0.0], [1.0, -1.0]], dtype=np.float64)
    proj_pts = norm.normalized_to_projected(norm_pts)
    assert np.array_equal(proj_pts, np.array([[500000.0, 4000000.0], [501000.0, 3999000.0]]))

    lonlat = norm.normalized_to_lonlat(norm_pts)
    assert lonlat.shape == (2, 2)
    assert np.all(np.isfinite(lonlat))


def test_load_model_sha_mismatch(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"dummy_weights")
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_config": {"data_dim": 2},
                "model_sha256": "wrong_sha",
            }
        )
    )

    with pytest.raises(ValueError, match="Model SHA mismatch"):
        _load_model(model_dir, torch.device("cpu"))


def test_mean_metric() -> None:
    per_hour = {
        0: {"swd": 0.1, "jsd": 0.2},
        18: {"swd": 0.3, "jsd": 0.4},
    }
    val = _mean_metric(per_hour, "swd")
    assert val is not None and math.isclose(val, 0.2)
    assert _mean_metric(per_hour, "non_existent") is None


def test_run_evaluation_end_to_end(tmp_path: Path) -> None:
    params_file, data_path, model_dir, metrics_path, figures_dir = (
        _create_synthetic_eval_environment(tmp_path)
    )

    run_evaluation(
        params_file=params_file,
        data_path=data_path,
        model_dir=model_dir,
        metrics_path=metrics_path,
        figures_dir=figures_dir,
    )

    assert metrics_path.exists()
    assert figures_dir.exists()
    assert (figures_dir / "generated_vs_actual_hour_18.png").exists()

    metrics_payload = json.loads(metrics_path.read_text())
    expected_keys = [
        "test_swd_mean",
        "test_h3_jsd_mean",
        "top20_h3_recall_mean",
        "baselines",
        "eval_hours",
        "per_hour",
        "model_sha256",
        "n_eval_samples_per_hour",
        "solver",
        "steps",
        "h3_resolution",
        "sliced_wasserstein_projections",
    ]
    for key in expected_keys:
        assert key in metrics_payload

    baselines = metrics_payload["baselines"]
    assert "gaussian" in baselines and "kde" in baselines
    assert "test_swd_mean" in baselines["gaussian"]
    assert "test_swd_mean" in baselines["kde"]
