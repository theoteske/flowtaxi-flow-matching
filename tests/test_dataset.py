from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from flowtaxi.ml.dataset import (
    HourBalancedBatchSampler,
    TaxiDropoffDataset,
    make_taxi_dataloader,
)


def _create_synthetic_parquet(path: Path, n_rows: int = 100) -> None:
    rng = np.random.default_rng(42)
    x_norm = rng.standard_normal(n_rows).astype(np.float32)
    y_norm = rng.standard_normal(n_rows).astype(np.float32)
    hours = rng.integers(0, 24, size=n_rows).astype(np.int64)
    splits = rng.choice(["train", "val", "test"], size=n_rows, p=[0.7, 0.15, 0.15])

    table = pa.Table.from_arrays(
        [
            pa.array(x_norm),
            pa.array(y_norm),
            pa.array(hours),
            pa.array(splits),
        ],
        names=["x_norm", "y_norm", "dropoff_hour", "split"],
    )
    pq.write_table(table, path)


def test_taxi_dropoff_dataset_init_and_properties() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    hours = np.array([0, 12, 23], dtype=np.int64)

    ds = TaxiDropoffDataset(x=x, hours=hours)
    assert len(ds) == 3
    assert np.array_equal(ds.x, x)
    assert np.array_equal(ds.hours, hours)
    assert ds.counts_by_hour() == {0: 1, 12: 1, 23: 1}

    item0 = ds[0]
    assert torch.equal(item0["x"], torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert torch.equal(item0["dropoff_hour"], torch.tensor(0, dtype=torch.long))


def test_taxi_dropoff_dataset_invalid_inputs() -> None:
    valid_x = np.ones((5, 2), dtype=np.float32)
    valid_hours = np.zeros(5, dtype=np.int64)

    with pytest.raises(ValueError, match="Expected x shape \\(n, 2\\)"):
        TaxiDropoffDataset(x=np.ones((5, 3), dtype=np.float32), hours=valid_hours)

    with pytest.raises(ValueError, match="Expected hours shape \\(n,\\)"):
        TaxiDropoffDataset(x=valid_x, hours=np.zeros((5, 1), dtype=np.int64))

    with pytest.raises(ValueError, match="must contain the same number of rows"):
        TaxiDropoffDataset(x=valid_x, hours=np.zeros(3, dtype=np.int64))

    with pytest.raises(ValueError, match="Dataset is empty"):
        TaxiDropoffDataset(
            x=np.empty((0, 2), dtype=np.float32),
            hours=np.empty(0, dtype=np.int64),
        )

    with pytest.raises(ValueError, match="x contains non-finite values"):
        invalid_x = valid_x.copy()
        invalid_x[0, 0] = np.nan
        TaxiDropoffDataset(x=invalid_x, hours=valid_hours)

    with pytest.raises(ValueError, match="dropoff_hour values must be in \\[0, 23\\]"):
        invalid_hours = valid_hours.copy()
        invalid_hours[0] = 24
        TaxiDropoffDataset(x=valid_x, hours=invalid_hours)


def test_taxi_dropoff_dataset_from_parquet(tmp_path: Path) -> None:
    parquet_path = tmp_path / "taxi_points.parquet"
    _create_synthetic_parquet(parquet_path, n_rows=100)

    ds_train = TaxiDropoffDataset.from_parquet(parquet_path, split="train")
    assert len(ds_train) > 0

    # Max points sub-sampling
    ds_sub = TaxiDropoffDataset.from_parquet(parquet_path, split="train", max_points=10, seed=42)
    assert len(ds_sub) <= 10

    # Invalid split
    with pytest.raises(ValueError, match="split must be one of"):
        TaxiDropoffDataset.from_parquet(parquet_path, split="invalid")

    # Invalid max_points
    with pytest.raises(ValueError, match="max_points must be positive"):
        TaxiDropoffDataset.from_parquet(parquet_path, split="train", max_points=0)


def test_hour_balanced_batch_sampler() -> None:
    hours = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3], dtype=np.int64)
    sampler = HourBalancedBatchSampler(hours, batch_size=4, seed=42)

    batches = list(sampler)
    assert len(batches) == len(sampler)
    for b in batches:
        assert len(b) == 4

    sampler.set_epoch(1)
    batches_epoch1 = list(sampler)
    assert len(batches_epoch1) == len(batches)

    # Invalid inputs
    with pytest.raises(ValueError, match="hours must be a 1D array"):
        HourBalancedBatchSampler(np.zeros((5, 2), dtype=np.int64), batch_size=4)

    with pytest.raises(ValueError, match="hours must be non-empty"):
        HourBalancedBatchSampler(np.empty(0, dtype=np.int64), batch_size=4)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        HourBalancedBatchSampler(hours, batch_size=0)

    with pytest.raises(ValueError, match="epoch must be non-negative"):
        sampler.set_epoch(-1)


def test_make_taxi_dataloader() -> None:
    x = np.random.randn(20, 2).astype(np.float32)
    hours = np.random.randint(0, 24, size=20).astype(np.int64)
    ds = TaxiDropoffDataset(x=x, hours=hours)

    # Standard loader
    loader_std = make_taxi_dataloader(ds, batch_size=4, shuffle=True, seed=42)
    batch = next(iter(loader_std))
    assert batch["x"].shape == (4, 2)
    assert batch["dropoff_hour"].shape == (4,)

    # Hour balanced loader
    loader_bal = make_taxi_dataloader(ds, batch_size=4, shuffle=False, hour_balanced=True, seed=42)
    batch_bal = next(iter(loader_bal))
    assert batch_bal["x"].shape == (4, 2)
    assert batch_bal["dropoff_hour"].shape == (4,)

    # Invalid inputs
    with pytest.raises(ValueError, match="batch_size must be positive"):
        make_taxi_dataloader(ds, batch_size=0, shuffle=False)

    with pytest.raises(ValueError, match="num_workers must be non-negative"):
        make_taxi_dataloader(ds, batch_size=4, shuffle=False, num_workers=-1)
