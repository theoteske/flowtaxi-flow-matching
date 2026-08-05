from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike
from pyproj import Transformer

from flowtaxi.serving.coordinates import (
    FloatArray,
    LonLatBounds,
    as_coordinate_array,
    as_lonlat_array,
)


@dataclass(frozen=True)
class CoordinateNormalizer:
    """Train-set coordinate normalizer plus projected/geographic CRS conversion."""

    mean: FloatArray
    std: FloatArray
    projected_crs: str
    geographic_crs: str
    bounds_lonlat: dict[str, float]

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        std = np.asarray(self.std, dtype=np.float64).reshape(-1)

        if mean.shape != (2,):
            raise ValueError(f"mean must have shape (2,), got {mean.shape}.")

        if std.shape != (2,):
            raise ValueError(f"std must have shape (2,), got {std.shape}.")

        if not bool(np.all(np.isfinite(mean))):
            raise ValueError("mean must contain finite values.")

        if not bool(np.all(np.isfinite(std))):
            raise ValueError("std must contain finite values.")

        if not bool(np.all(std > 0.0)):
            raise ValueError("std values must be strictly positive.")

        if not self.projected_crs:
            raise ValueError("projected_crs must be non-empty.")

        if not self.geographic_crs:
            raise ValueError("geographic_crs must be non-empty.")

        mean_copy = mean.copy()
        std_copy = std.copy()
        mean_copy.setflags(write=False)
        std_copy.setflags(write=False)

        bounds = LonLatBounds.from_mapping(self.bounds_lonlat).to_dict()

        object.__setattr__(self, "mean", cast(FloatArray, mean_copy))
        object.__setattr__(self, "std", cast(FloatArray, std_copy))
        object.__setattr__(self, "bounds_lonlat", bounds)

    @classmethod
    def load(cls, path: Path) -> CoordinateNormalizer:
        if not path.is_file():
            raise FileNotFoundError(f"Normalizer artifact not found: {path}")

        payload_raw = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(payload_raw, dict):
            raise ValueError("normalizer.json must contain a JSON object.")

        payload = cast(dict[str, Any], payload_raw)

        required_keys = {"mean", "std", "projected_crs", "bounds_lonlat"}
        missing = sorted(required_keys.difference(payload))
        if missing:
            raise ValueError(f"normalizer.json is missing required keys: {missing}")

        projected_crs = payload["projected_crs"]
        if not isinstance(projected_crs, str) or not projected_crs:
            raise ValueError("normalizer.json projected_crs must be a non-empty string.")

        geographic_crs = payload.get("geographic_crs", "EPSG:4326")
        if not isinstance(geographic_crs, str) or not geographic_crs:
            raise ValueError("normalizer.json geographic_crs must be a non-empty string.")

        bounds_raw = payload["bounds_lonlat"]
        if not isinstance(bounds_raw, dict):
            raise ValueError("normalizer.json bounds_lonlat must be an object.")

        bounds = LonLatBounds.from_mapping(cast(dict[str, float], bounds_raw)).to_dict()

        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            projected_crs=projected_crs,
            geographic_crs=geographic_crs,
            bounds_lonlat=bounds,
        )

    @cached_property
    def _projected_to_geographic(self) -> Transformer:
        return Transformer.from_crs(
            self.projected_crs,
            self.geographic_crs,
            always_xy=True,
        )

    @cached_property
    def _geographic_to_projected(self) -> Transformer:
        return Transformer.from_crs(
            self.geographic_crs,
            self.projected_crs,
            always_xy=True,
        )

    def normalized_to_projected(self, points: ArrayLike) -> FloatArray:
        array = as_coordinate_array(points)
        return array * self.std + self.mean

    def projected_to_normalized(self, points: ArrayLike) -> FloatArray:
        array = as_coordinate_array(points)
        return (array - self.mean) / self.std

    def projected_to_lonlat(self, points: ArrayLike) -> FloatArray:
        projected = as_coordinate_array(points)
        original_shape = projected.shape
        flat = projected.reshape(-1, 2)

        lon, lat = self._projected_to_geographic.transform(flat[:, 0], flat[:, 1])
        lonlat = np.stack([lon, lat], axis=-1).reshape(original_shape)

        if not bool(np.all(np.isfinite(lonlat))):
            raise ValueError("Projected-to-lonlat conversion produced non-finite values.")

        return cast(FloatArray, lonlat)

    def lonlat_to_projected(self, points: ArrayLike) -> FloatArray:
        lonlat = as_lonlat_array(points)
        original_shape = lonlat.shape
        flat = lonlat.reshape(-1, 2)

        x_proj, y_proj = self._geographic_to_projected.transform(flat[:, 0], flat[:, 1])
        projected = np.stack([x_proj, y_proj], axis=-1).reshape(original_shape)

        if not bool(np.all(np.isfinite(projected))):
            raise ValueError("Lonlat-to-projected conversion produced non-finite values.")

        return cast(FloatArray, projected)

    def normalized_to_lonlat(self, points: ArrayLike) -> FloatArray:
        return self.projected_to_lonlat(self.normalized_to_projected(points))

    def lonlat_to_normalized(self, points: ArrayLike) -> FloatArray:
        return self.projected_to_normalized(self.lonlat_to_projected(points))
