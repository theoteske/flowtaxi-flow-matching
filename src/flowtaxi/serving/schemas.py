from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

LonLatPoint: TypeAlias = tuple[float, float]
Trajectory: TypeAlias = list[list[LonLatPoint]]

MAX_RETURNED_POINTS = 100_000

_API_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    allow_inf_nan=False,
)


class DatasetName(StrEnum):
    NYC_TAXI_MANHATTAN_WEEKDAY = "nyc_taxi_manhattan_weekday"


class SolverName(StrEnum):
    EULER = "euler"
    MIDPOINT = "midpoint"
    RK4 = "rk4"


class GenerateRequest(BaseModel):
    model_config = _API_MODEL_CONFIG

    dataset: DatasetName = DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY
    target_hour: int = Field(default=18, ge=0, le=23)

    solver: SolverName = SolverName.MIDPOINT
    n_samples: int = Field(default=800, ge=50, le=2_000)
    steps: int = Field(default=32, ge=8, le=256)
    trajectory_stride: int = Field(default=2, ge=1, le=16)

    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_response_size(self) -> GenerateRequest:
        returned_frames = math.ceil(self.steps / self.trajectory_stride) + 1
        returned_points = returned_frames * self.n_samples

        if returned_points > MAX_RETURNED_POINTS:
            raise ValueError(
                "Requested trajectory is too large. "
                "Reduce n_samples, reduce steps, or increase trajectory_stride."
            )

        return self


class InferenceMetadata(BaseModel):
    model_config = _API_MODEL_CONFIG

    inference_time_ms: float = Field(ge=0.0)
    steps_computed: int = Field(ge=1)
    frames_returned: int = Field(ge=1)
    n_samples: int = Field(ge=1)
    target_hour: int = Field(ge=0, le=23)
    solver: SolverName
    device: str = Field(min_length=1)
    model_sha256: str | None = None
    wandb_run_url: str | None = None


class GenerateResponse(BaseModel):
    model_config = _API_MODEL_CONFIG

    dataset: DatasetName
    coordinate_frame: Literal["lonlat"]
    trajectory: Trajectory
    metadata: InferenceMetadata

    @model_validator(mode="after")
    def validate_trajectory_shape(self) -> GenerateResponse:
        if len(self.trajectory) != self.metadata.frames_returned:
            raise ValueError(
                "metadata.frames_returned does not match the number of trajectory frames."
            )

        for frame_index, frame in enumerate(self.trajectory):
            if len(frame) != self.metadata.n_samples:
                raise ValueError(
                    "metadata.n_samples does not match trajectory frame size "
                    f"at frame {frame_index}."
                )

        return self


class ReferenceResponse(BaseModel):
    model_config = _API_MODEL_CONFIG

    dataset: DatasetName
    coordinate_frame: Literal["lonlat"]
    target_hour: int = Field(ge=0, le=23)
    points: list[LonLatPoint]
    n_points: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_n_points(self) -> ReferenceResponse:
        if self.n_points != len(self.points):
            raise ValueError("n_points must equal len(points).")

        return self


class HealthResponse(BaseModel):
    model_config = _API_MODEL_CONFIG

    status: Literal["ok"]
    device: str = Field(min_length=1)


class ReadyResponse(BaseModel):
    model_config = _API_MODEL_CONFIG

    status: Literal["ready"]
    device: str = Field(min_length=1)
    model_sha256: str | None = None


class MetadataResponse(BaseModel):
    model_config = _API_MODEL_CONFIG

    datasets: list[dict[str, Any]] = Field(min_length=1)
    solvers: list[str] = Field(min_length=1)
    limits: dict[str, Any]
    defaults: dict[str, Any]
    model: dict[str, Any]
