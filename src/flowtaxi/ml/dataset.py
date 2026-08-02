from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset, Sampler

Float32Array: TypeAlias = NDArray[np.float32]
Int64Array: TypeAlias = NDArray[np.int64]
TaxiSample: TypeAlias = dict[str, torch.Tensor]


class TaxiDropoffDataset(Dataset[TaxiSample]):
    """In-memory dataset for normalized taxi drop-off coordinates."""

    def __init__(self, *, x: Float32Array, hours: Int64Array) -> None:
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"Expected x shape (n, 2), got {tuple(x.shape)}")
        if hours.ndim != 1:
            raise ValueError(f"Expected hours shape (n,), got {tuple(hours.shape)}")
        if x.shape[0] != hours.shape[0]:
            raise ValueError("x and hours must contain the same number of rows.")
        if x.shape[0] == 0:
            raise ValueError("Dataset is empty.")
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains non-finite values.")
        if np.any((hours < 0) | (hours > 23)):
            raise ValueError("dropoff_hour values must be in [0, 23].")

        x_contig = np.ascontiguousarray(x, dtype=np.float32)
        hours_contig = np.ascontiguousarray(hours, dtype=np.int64)

        x_contig.setflags(write=False)
        hours_contig.setflags(write=False)

        self._x: Float32Array = x_contig
        self._hours: Int64Array = hours_contig

    @classmethod
    def from_parquet(
        cls,
        path: Path,
        *,
        split: str,
        max_points: int | None = None,
        seed: int = 42,
    ) -> TaxiDropoffDataset:
        """Load a processed split from ``data/processed/taxi_points.parquet``."""
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of {'train', 'val', 'test'}.")
        if max_points is not None and max_points <= 0:
            raise ValueError("max_points must be positive when provided.")

        columns = ["x_norm", "y_norm", "dropoff_hour", "split"]
        table = pq.read_table(path, columns=columns)

        missing = set(columns) - set(table.column_names)
        if missing:
            raise ValueError(f"Processed parquet is missing columns: {sorted(missing)}")

        split_values = np.asarray(table.column("split").to_pylist(), dtype=str)
        mask = split_values == split

        if not bool(np.any(mask)):
            raise ValueError(f"No rows found for split={split!r} in {path}.")

        x_norm = np.column_stack(
            [
                np.asarray(table.column("x_norm").to_numpy(zero_copy_only=False), dtype=np.float32),
                np.asarray(table.column("y_norm").to_numpy(zero_copy_only=False), dtype=np.float32),
            ]
        )
        hours = np.asarray(
            table.column("dropoff_hour").to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )

        x_selected = cast(Float32Array, x_norm[mask].astype(np.float32, copy=False))
        hours_selected = cast(Int64Array, hours[mask].astype(np.int64, copy=False))

        if max_points is not None and x_selected.shape[0] > max_points:
            rng = np.random.default_rng(seed)
            indices = rng.choice(x_selected.shape[0], size=max_points, replace=False)
            indices.sort()
            x_selected = x_selected[indices]
            hours_selected = hours_selected[indices]

        return cls(x=x_selected, hours=hours_selected)

    @property
    def x(self) -> Float32Array:
        return self._x

    @property
    def hours(self) -> Int64Array:
        return self._hours

    def counts_by_hour(self) -> dict[int, int]:
        unique, counts = np.unique(self._hours, return_counts=True)
        return {int(hour): int(count) for hour, count in zip(unique, counts, strict=True)}

    def __len__(self) -> int:
        return int(self._x.shape[0])

    def __getitem__(self, index: int) -> TaxiSample:
        idx = int(index)
        return {
            "x": torch.as_tensor(self._x[idx], dtype=torch.float32),
            "dropoff_hour": torch.tensor(int(self._hours[idx]), dtype=torch.long),
        }


class HourBalancedBatchSampler(Sampler[list[int]]):
    """Batch sampler that approximately balances hours within each batch.

    Sampling is with replacement. This is intentional: some hours may have far
    fewer rows than others, and balanced training should not exhaust minority
    hours early in an epoch.
    """

    def __init__(
        self,
        hours: Int64Array,
        *,
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if hours.ndim != 1:
            raise ValueError("hours must be a 1D array.")
        if hours.shape[0] == 0:
            raise ValueError("hours must be non-empty.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self._hours = np.asarray(hours, dtype=np.int64)
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

        self._indices_by_hour: dict[int, Int64Array] = {}
        for hour in sorted(int(value) for value in np.unique(self._hours)):
            indices = np.flatnonzero(self._hours == hour).astype(np.int64)
            if indices.size > 0:
                self._indices_by_hour[hour] = cast(Int64Array, indices)

        if not self._indices_by_hour:
            raise ValueError("No non-empty hour buckets found.")

        self._present_hours = np.asarray(sorted(self._indices_by_hour), dtype=np.int64)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self._epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)

        for _ in range(len(self)):
            hour_order = rng.permutation(self._present_hours)
            hours_for_batch = np.resize(hour_order, self.batch_size)

            selected: list[int] = []
            for hour_value in hours_for_batch:
                pool = self._indices_by_hour[int(hour_value)]
                pool_idx = int(rng.integers(0, len(pool)))
                selected.append(int(pool[pool_idx]))

            selected_array = np.asarray(selected, dtype=np.int64)
            rng.shuffle(selected_array)
            yield [int(index) for index in selected_array.tolist()]

        self._epoch += 1

    def __len__(self) -> int:
        if self.drop_last:
            return int(len(self._hours) // self.batch_size)
        return math.ceil(len(self._hours) / self.batch_size)


def make_taxi_dataloader(
    dataset: TaxiDropoffDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    seed: int | None = None,
    hour_balanced: bool = False,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader[TaxiSample]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")

    if hour_balanced:
        batch_sampler = HourBalancedBatchSampler(
            dataset.hours,
            batch_size=batch_size,
            seed=42 if seed is None else seed,
            drop_last=drop_last,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=generator,
    )
