from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]

_REQUIRED_BOUNDS_KEYS = frozenset({"min_lon", "max_lon", "min_lat", "max_lat"})


@dataclass(frozen=True)
class LonLatBounds:
    """Axis-aligned WGS84 longitude/latitude bounds."""

    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float

    def __post_init__(self) -> None:
        values = (self.min_lon, self.max_lon, self.min_lat, self.max_lat)

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Longitude/latitude bounds must be finite.")

        if not (-180.0 <= self.min_lon <= 180.0 and -180.0 <= self.max_lon <= 180.0):
            raise ValueError("Longitude bounds must lie in [-180, 180].")

        if not (-90.0 <= self.min_lat <= 90.0 and -90.0 <= self.max_lat <= 90.0):
            raise ValueError("Latitude bounds must lie in [-90, 90].")

        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be less than max_lon.")

        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be less than max_lat.")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, float]) -> LonLatBounds:
        missing = sorted(_REQUIRED_BOUNDS_KEYS.difference(payload.keys()))
        if missing:
            raise ValueError(f"Missing lon/lat bounds keys: {missing}")

        return cls(
            min_lon=float(payload["min_lon"]),
            max_lon=float(payload["max_lon"]),
            min_lat=float(payload["min_lat"]),
            max_lat=float(payload["max_lat"]),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "min_lon": self.min_lon,
            "max_lon": self.max_lon,
            "min_lat": self.min_lat,
            "max_lat": self.max_lat,
        }

    def contains(self, points: ArrayLike) -> BoolArray:
        array = as_lonlat_array(points)
        lon = array[..., 0]
        lat = array[..., 1]

        mask = (
            (lon >= self.min_lon)
            & (lon <= self.max_lon)
            & (lat >= self.min_lat)
            & (lat <= self.max_lat)
        )

        return cast(BoolArray, np.asarray(mask, dtype=np.bool_))


def as_coordinate_array(points: ArrayLike, *, name: str = "points") -> FloatArray:
    """Return a finite float64 array whose final dimension is coordinate size 2."""

    array = np.asarray(points, dtype=np.float64)

    if array.ndim < 1 or array.shape[-1] != 2:
        raise ValueError(f"{name} must have final dimension 2, got shape {array.shape}.")

    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} contains non-finite coordinates.")

    return array


def as_lonlat_array(points: ArrayLike, *, name: str = "points") -> FloatArray:
    """Validate and return WGS84 lon/lat coordinate arrays."""

    return as_coordinate_array(points, name=name)


def round_lonlat(points: ArrayLike, *, decimals: int = 6) -> FloatArray:
    """Round lon/lat coordinates for compact JSON responses."""

    if decimals < 0:
        raise ValueError("decimals must be non-negative.")

    return np.round(as_lonlat_array(points), decimals=decimals)


def filter_lonlat_to_bounds(points: ArrayLike, bounds: LonLatBounds) -> FloatArray:
    """Filter a 2D lon/lat point array to points inside ``bounds``."""

    array = as_lonlat_array(points)

    if array.ndim != 2:
        raise ValueError(f"Expected a 2D point array, got shape {array.shape}.")

    return array[bounds.contains(array)]
