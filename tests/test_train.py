from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file

from flowtaxi.ml.dataset import TaxiDropoffDataset, make_taxi_dataloader
from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.train import (
    DataLimits,
    ModelConfig,
    TrainConfig,
    _log_sample_plot,
    _optional_positive_int,
    _validation_loss,
    _write_history_csv,
    build_model,
    git_commit_sha,
    parse_data_limits,
    parse_model_config,
    parse_train_config,
    run_training,
    seed_everything,
    sha256_file,
)


def _create_synthetic_parquet_and_params(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = data_dir / "taxi_points.parquet"

    model_dir = tmp_path / "models" / "production"
    model_dir.mkdir(parents=True, exist_ok=True)
    normalizer_path = model_dir / "normalizer.json"
    normalizer_path.write_text(json.dumps({"mean": [0.0, 0.0], "std": [1.0, 1.0]}))

    history_path = tmp_path / "reports" / "training_history.csv"
    params_path = tmp_path / "params.yaml"

    rng = np.random.default_rng(42)
    n_rows = 120
    x_norm = rng.standard_normal(n_rows).astype(np.float32)
    y_norm = rng.standard_normal(n_rows).astype(np.float32)
    hours = rng.integers(0, 24, size=n_rows).astype(np.int64)
    splits = np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20)

    table = pa.Table.from_arrays(
        [
            pa.array(x_norm),
            pa.array(y_norm),
            pa.array(hours),
            pa.array(splits),
        ],
        names=["x_norm", "y_norm", "dropoff_hour", "split"],
    )
    pq.write_table(table, parquet_path)

    params_content = """
data:
  seed: 42
  max_train_points: 100
  max_val_points: 50

model:
  data_dim: 2
  condition:
    condition_dim: 2
    hour_emb_dim: 16
  time_emb_dim: 32
  spatial_fourier_features: 8
  spatial_fourier_scale: 2.0
  hidden_dim: 32
  num_residual_blocks: 1

train:
  epochs: 1
  batch_size: 16
  lr: 0.001
  weight_decay: 0.0001
  grad_clip_norm: 1.0
  ema_decay: 0.99
  val_every: 1
  num_workers: 0
  compile: false
  hour_balanced_batches: true
"""
    params_path.write_text(params_content)

    return params_path, parquet_path, model_dir, history_path


def test_config_parsers() -> None:
    raw_params = {
        "model": {
            "data_dim": 2,
            "condition": {"condition_dim": 2, "hour_emb_dim": 16},
            "time_emb_dim": 32,
            "spatial_fourier_features": 8,
            "spatial_fourier_scale": 2.0,
            "hidden_dim": 32,
            "num_residual_blocks": 1,
        },
        "train": {
            "epochs": 10,
            "batch_size": 32,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "grad_clip_norm": 1.0,
            "ema_decay": 0.99,
            "val_every": 2,
            "num_workers": 0,
            "compile": False,
            "hour_balanced_batches": True,
        },
        "data": {
            "seed": 42,
            "max_train_points": 100,
            "max_val_points": 50,
        },
    }

    m_cfg = parse_model_config(raw_params)
    assert isinstance(m_cfg, ModelConfig)
    assert m_cfg.data_dim == 2
    assert m_cfg.hidden_dim == 32

    t_cfg = parse_train_config(raw_params)
    assert isinstance(t_cfg, TrainConfig)
    assert t_cfg.epochs == 10
    assert t_cfg.lr == 0.001

    d_limits = parse_data_limits(raw_params)
    assert isinstance(d_limits, DataLimits)
    assert d_limits.seed == 42
    assert d_limits.max_train_points == 100


def test_train_config_invalid_parameters() -> None:
    base = {
        "train": {
            "epochs": 10,
            "batch_size": 32,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "grad_clip_norm": 1.0,
            "ema_decay": 0.99,
            "val_every": 1,
            "num_workers": 0,
        }
    }

    invalid_epochs = dict(base)
    invalid_epochs["train"] = dict(base["train"], epochs=0)
    with pytest.raises(ValueError, match=r"train\.epochs must be positive"):
        parse_train_config(invalid_epochs)

    invalid_lr = dict(base)
    invalid_lr["train"] = dict(base["train"], lr=0.0)
    with pytest.raises(ValueError, match=r"train\.lr must be positive"):
        parse_train_config(invalid_lr)


def test_optional_positive_int() -> None:
    assert _optional_positive_int(None) is None
    assert _optional_positive_int(10) == 10
    assert _optional_positive_int("20") == 20

    with pytest.raises(ValueError, match="Expected a positive integer or null"):
        _optional_positive_int(-5)

    with pytest.raises(ValueError, match="Expected a positive integer or null"):
        _optional_positive_int("invalid")


def test_utilities(tmp_path: Path) -> None:
    seed_everything(42)

    sample_file = tmp_path / "test.txt"
    sample_file.write_text("flowtaxi")
    digest = sha256_file(sample_file)
    assert len(digest) == 64

    # Test git SHA
    sha = git_commit_sha()
    assert sha is None or isinstance(sha, str)

    # Test CSV writer
    csv_path = tmp_path / "history.csv"
    rows: list[dict[str, int | float | None]] = [
        {"step": 1, "epoch": 1, "train_loss": 0.5, "val_loss": 0.4}
    ]
    _write_history_csv(csv_path, rows)
    assert csv_path.exists()


def test_build_model() -> None:
    m_cfg = ModelConfig(
        data_dim=2,
        condition_dim=2,
        hour_emb_dim=16,
        time_emb_dim=32,
        spatial_fourier_features=8,
        spatial_fourier_scale=2.0,
        hidden_dim=32,
        num_residual_blocks=1,
    )
    model = build_model(m_cfg)
    assert isinstance(model, ConditionalVectorFieldMLP)


def test_validation_loss_and_sample_plot() -> None:
    x = np.random.randn(20, 2).astype(np.float32)
    hours = np.random.randint(0, 24, size=20).astype(np.int64)
    val_ds = TaxiDropoffDataset(x=x, hours=hours)
    val_loader = make_taxi_dataloader(val_ds, batch_size=4, shuffle=False)

    model = ConditionalVectorFieldMLP(
        data_dim=2,
        condition_dim=2,
        hour_emb_dim=16,
        time_emb_dim=32,
        hidden_dim=32,
        num_residual_blocks=1,
    )

    device = torch.device("cpu")
    val_loss = _validation_loss(model, val_loader, device=device, seed=42)
    assert isinstance(val_loss, float)
    assert val_loss >= 0.0

    class MockRun:
        def __init__(self) -> None:
            self.logged: list[tuple[dict[str, object], int]] = []

        def log(self, payload: dict[str, object], step: int) -> None:
            self.logged.append((payload, step))

    mock_run = MockRun()
    _log_sample_plot(
        mock_run,
        model,
        val_ds,
        device=device,
        epoch=1,
        global_step=1,
        seed=42,
    )
    assert len(mock_run.logged) == 1


def test_run_training_dry_run(tmp_path: Path) -> None:
    params_file, data_path, model_dir, history_path = _create_synthetic_parquet_and_params(tmp_path)

    run_training(
        params_file=params_file,
        data_path=data_path,
        model_dir=model_dir,
        history_path=history_path,
        disable_wandb=True,
    )

    model_safetensors = model_dir / "model.safetensors"
    metadata_json = model_dir / "metadata.json"

    assert model_safetensors.exists()
    assert metadata_json.exists()
    assert history_path.exists()

    # Load safetensors and metadata
    weights = load_file(str(model_safetensors))
    assert len(weights) > 0

    metadata = json.loads(metadata_json.read_text())
    assert metadata["model_type"] == "conditional_rectified_flow"
    assert "model_sha256" in metadata
