from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DataSchemaError(ValueError):
    """Raised when a FlowTaxi data artifact does not satisfy the expected schema."""


class MissingCoordinateColumnsError(DataSchemaError):
    """Raised when coordinate-level TLC columns are absent from the raw trip file."""


class SplitName(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


VALID_SPLITS: tuple[str, ...] = tuple(split.value for split in SplitName)

REQUIRED_COORDINATE_COLUMNS: tuple[str, str] = (
    "dropoff_longitude",
    "dropoff_latitude",
)

DROPOFF_TIMESTAMP_CANDIDATES: tuple[str, ...] = (
    "tpep_dropoff_datetime",
    "dropoff_datetime",
)

PICKUP_TIMESTAMP_CANDIDATES: tuple[str, ...] = (
    "tpep_pickup_datetime",
    "pickup_datetime",
)

TRIP_DISTANCE_CANDIDATES: tuple[str, ...] = ("trip_distance",)

DROPOFF_ZONE_ID_CANDIDATES: tuple[str, ...] = (
    "dolocationid",
    "dropoff_locationid",
    "dropoff_location_id",
    "do_location_id",
)

ZONE_LOCATION_ID_CANDIDATES: tuple[str, ...] = (
    "locationid",
    "location_id",
    "zone_id",
)

PROCESSED_COLUMNS: tuple[str, ...] = (
    "x_norm",
    "y_norm",
    "x_proj",
    "y_proj",
    "lon",
    "lat",
    "dropoff_hour",
    "zone_id",
    "h3_r9",
    "split",
)

REFERENCE_COLUMNS: tuple[str, ...] = (
    "lon",
    "lat",
    "dropoff_hour",
    "zone_id",
    "h3_r9",
)


class BBoxLonLat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be strictly smaller than max_lon.")
        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be strictly smaller than max_lat.")
        return self


class DataPipelineParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = "tlc_yellow_gps"
    year: int = Field(ge=2009, le=2100)
    month: int = Field(ge=1, le=12)
    trip_url: str
    zones_url: str

    borough: str = "Manhattan"
    weekdays_only: bool = True
    demo_default_hour: int = Field(default=18, ge=0, le=23)
    allow_zone_sampling_fallback: bool = False

    bbox_lonlat: BBoxLonLat
    projected_crs: str = "EPSG:32618"

    max_train_points: int = Field(gt=0)
    max_val_points: int = Field(gt=0)
    max_test_points: int = Field(gt=0)
    reference_points_per_hour: int = Field(gt=0)

    seed: int = Field(ge=0, le=2_147_483_647)

    @field_validator("source", "trip_url", "zones_url", "borough", "projected_crs")
    @classmethod
    def validate_nonempty_string(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("String value must be nonempty.")
        return value

    @model_validator(mode="after")
    def validate_point_limits(self) -> Self:
        total = self.max_train_points + self.max_val_points + self.max_test_points
        if total <= 0:
            raise ValueError("At least one processed point must be requested.")
        return self


class NormalizerArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projected_crs: str
    geographic_crs: str = "EPSG:4326"
    mean: tuple[float, float]
    std: tuple[float, float]
    bounds_lonlat: BBoxLonLat

    @field_validator("projected_crs", "geographic_crs")
    @classmethod
    def validate_crs(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("CRS string must be nonempty.")
        return value

    @field_validator("std")
    @classmethod
    def validate_positive_std(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(component <= 0.0 for component in value):
            raise ValueError("Normalizer std components must be strictly positive.")
        return value


def import_optional_dependency(module_name: str, *, extra: str = "train") -> Any:
    """Import an optional dependency with a helpful installation error."""

    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Optional dependency {module_name!r} is required for this command. "
            f"Install the project with `uv sync --extra {extra}` or `uv sync --all-extras`."
        ) from exc


def normalize_column_name(column: str) -> str:
    return column.strip().lower()


def normalize_column_names(columns: Iterable[str]) -> list[str]:
    return [normalize_column_name(column) for column in columns]


def find_first_present(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    normalized_columns = {normalize_column_name(column) for column in columns}

    for candidate in candidates:
        normalized_candidate = normalize_column_name(candidate)
        if normalized_candidate in normalized_columns:
            return normalized_candidate

    return None


def missing_coordinate_columns(columns: Iterable[str]) -> list[str]:
    normalized_columns = {normalize_column_name(column) for column in columns}
    return [
        column
        for column in REQUIRED_COORDINATE_COLUMNS
        if normalize_column_name(column) not in normalized_columns
    ]


def assert_coordinate_columns(
    columns: Iterable[str],
    *,
    allow_zone_sampling_fallback: bool = False,
) -> None:
    missing = missing_coordinate_columns(columns)

    if missing and not allow_zone_sampling_fallback:
        raise MissingCoordinateColumnsError(
            "Raw TLC trip file is missing coordinate-level drop-off columns "
            f"{missing}. FlowTaxi's primary result must use coordinate-level TLC data. "
            "Use historical coordinate-era TLC files, or explicitly enable the "
            "zone-sampling fallback only for robustness experiments."
        )


def ordered_processed_columns() -> list[str]:
    return list(PROCESSED_COLUMNS)


def ordered_reference_columns() -> list[str]:
    return list(REFERENCE_COLUMNS)


def validate_processed_columns(columns: Iterable[str]) -> None:
    actual = tuple(str(column) for column in columns)
    if actual != PROCESSED_COLUMNS:
        raise DataSchemaError(
            "Processed taxi parquet columns do not match expected schema. "
            f"Expected {PROCESSED_COLUMNS}, got {actual}."
        )


def validate_reference_columns(columns: Iterable[str]) -> None:
    actual = tuple(str(column) for column in columns)
    if actual != REFERENCE_COLUMNS:
        raise DataSchemaError(
            "Reference points parquet columns do not match expected schema. "
            f"Expected {REFERENCE_COLUMNS}, got {actual}."
        )


def load_data_params(params_file: Path) -> DataPipelineParams:
    if not params_file.exists():
        raise FileNotFoundError(f"Params file does not exist: {params_file}")

    omegaconf = import_optional_dependency("omegaconf", extra="train")
    config: Any = omegaconf.OmegaConf.load(params_file)
    data_section: Any = config.get("data")

    if data_section is None:
        raise DataSchemaError(f"Params file {params_file} does not contain a `data` section.")

    data_payload: Any = omegaconf.OmegaConf.to_container(data_section, resolve=True)

    if not isinstance(data_payload, Mapping):
        raise DataSchemaError("`data` section in params.yaml must be a mapping.")

    return DataPipelineParams.model_validate(data_payload)
