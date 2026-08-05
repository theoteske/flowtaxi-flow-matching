from typing import Any

import pytest
from pydantic import ValidationError

from flowtaxi.serving.schemas import (
    MAX_RETURNED_POINTS,
    DatasetName,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InferenceMetadata,
    MetadataResponse,
    ReadyResponse,
    ReferenceResponse,
    SolverName,
)

# -----------------------------------------------------------------------------
# 1. DatasetName & SolverName Enums
# -----------------------------------------------------------------------------


def test_dataset_name_enum() -> None:
    assert DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY.value == "nyc_taxi_manhattan_weekday"
    assert str(DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY) == "nyc_taxi_manhattan_weekday"


def test_solver_name_enum() -> None:
    assert SolverName.EULER.value == "euler"
    assert SolverName.MIDPOINT.value == "midpoint"
    assert SolverName.RK4.value == "rk4"


# -----------------------------------------------------------------------------
# 2. GenerateRequest Validation Tests
# -----------------------------------------------------------------------------


def test_generate_request_defaults() -> None:
    req = GenerateRequest()
    assert req.dataset == DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY
    assert req.target_hour == 18
    assert req.solver == SolverName.MIDPOINT
    assert req.n_samples == 800
    assert req.steps == 48
    assert req.trajectory_stride == 2
    assert req.seed is None


def test_generate_request_valid_custom() -> None:
    req = GenerateRequest(
        dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
        target_hour=8,
        solver=SolverName.EULER,
        n_samples=500,
        steps=32,
        trajectory_stride=4,
        seed=12345,
    )
    assert req.target_hour == 8
    assert req.solver == SolverName.EULER
    assert req.n_samples == 500
    assert req.steps == 32
    assert req.trajectory_stride == 4
    assert req.seed == 12345


@pytest.mark.parametrize("target_hour", [-1, 24, 100])
def test_generate_request_invalid_target_hour(target_hour: int) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(target_hour=target_hour)


@pytest.mark.parametrize("n_samples", [0, 49, 2001])
def test_generate_request_invalid_n_samples(n_samples: int) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(n_samples=n_samples)


@pytest.mark.parametrize("steps", [0, 7, 257])
def test_generate_request_invalid_steps(steps: int) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(steps=steps)


@pytest.mark.parametrize("trajectory_stride", [0, 17])
def test_generate_request_invalid_trajectory_stride(trajectory_stride: int) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(trajectory_stride=trajectory_stride)


@pytest.mark.parametrize("seed", [-1, 2_147_483_648])
def test_generate_request_invalid_seed(seed: int) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(seed=seed)


def test_generate_request_extra_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GenerateRequest.model_validate({"extra_param": 123})


def test_generate_request_trajectory_size_limit_exceeded() -> None:
    # 2000 samples, 256 steps, stride 1 -> (256/1 + 1) * 2000 = 257 * 2000 = 514,000 > 100,000
    with pytest.raises(ValidationError, match="Requested trajectory is too large"):
        GenerateRequest(n_samples=2000, steps=256, trajectory_stride=1)


def test_generate_request_trajectory_size_limit_exact_or_under() -> None:
    # MAX_RETURNED_POINTS = 100,000
    # 1000 samples, 100 steps, stride 2 -> ceil(100/2)+1 = 51 frames -> 51,000 points <= 100,000
    req = GenerateRequest(n_samples=1000, steps=100, trajectory_stride=2)
    assert req.n_samples == 1000


# -----------------------------------------------------------------------------
# 3. InferenceMetadata Validation Tests
# -----------------------------------------------------------------------------


def test_inference_metadata_valid() -> None:
    meta = InferenceMetadata(
        inference_time_ms=12.5,
        steps_computed=48,
        frames_returned=25,
        n_samples=800,
        target_hour=18,
        solver=SolverName.MIDPOINT,
        device="cpu",
        model_sha256="abc123def456",
        wandb_run_url="https://wandb.ai/example/run",
    )
    assert meta.inference_time_ms == 12.5
    assert meta.device == "cpu"


def test_inference_metadata_extra_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        InferenceMetadata.model_validate(
            {
                "inference_time_ms": 10.0,
                "steps_computed": 10,
                "frames_returned": 5,
                "n_samples": 100,
                "target_hour": 12,
                "solver": "euler",
                "device": "cpu",
                "extra_field": "disallowed",
            }
        )


@pytest.mark.parametrize("invalid_ms", [-1.0, -0.01])
def test_inference_metadata_invalid_time(invalid_ms: float) -> None:
    with pytest.raises(ValidationError):
        InferenceMetadata(
            inference_time_ms=invalid_ms,
            steps_computed=10,
            frames_returned=5,
            n_samples=100,
            target_hour=12,
            solver=SolverName.EULER,
            device="cpu",
        )


# -----------------------------------------------------------------------------
# 4. GenerateResponse Validation Tests
# -----------------------------------------------------------------------------


def test_generate_response_valid() -> None:
    meta = InferenceMetadata(
        inference_time_ms=15.0,
        steps_computed=48,
        frames_returned=2,
        n_samples=3,
        target_hour=18,
        solver=SolverName.MIDPOINT,
        device="cpu",
    )
    # 2 frames, each frame has 3 LonLat points (tuple[float, float])
    trajectory: list[list[tuple[float, float]]] = [
        [(-73.98, 40.75), (-73.97, 40.76), (-73.96, 40.77)],
        [(-73.98, 40.75), (-73.97, 40.76), (-73.96, 40.77)],
    ]
    resp = GenerateResponse(
        dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
        coordinate_frame="lonlat",
        trajectory=trajectory,
        metadata=meta,
    )
    assert resp.coordinate_frame == "lonlat"
    assert len(resp.trajectory) == 2


def test_generate_response_frame_count_mismatch() -> None:
    meta = InferenceMetadata(
        inference_time_ms=15.0,
        steps_computed=48,
        frames_returned=3,  # claims 3 frames
        n_samples=2,
        target_hour=18,
        solver=SolverName.MIDPOINT,
        device="cpu",
    )
    trajectory: list[list[tuple[float, float]]] = [
        [(-73.98, 40.75), (-73.97, 40.76)],
        [(-73.98, 40.75), (-73.97, 40.76)],
    ]  # but only 2 frames provided
    with pytest.raises(ValidationError, match="frames_returned does not match"):
        GenerateResponse(
            dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
            coordinate_frame="lonlat",
            trajectory=trajectory,
            metadata=meta,
        )


def test_generate_response_sample_count_mismatch() -> None:
    meta = InferenceMetadata(
        inference_time_ms=15.0,
        steps_computed=48,
        frames_returned=2,
        n_samples=3,  # claims 3 samples per frame
        target_hour=18,
        solver=SolverName.MIDPOINT,
        device="cpu",
    )
    trajectory: list[list[tuple[float, float]]] = [
        [(-73.98, 40.75), (-73.97, 40.76), (-73.96, 40.77)],
        [(-73.98, 40.75)],  # frame 1 has only 1 sample
    ]
    with pytest.raises(ValidationError, match="n_samples does not match trajectory frame size"):
        GenerateResponse(
            dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
            coordinate_frame="lonlat",
            trajectory=trajectory,
            metadata=meta,
        )


def test_generate_response_extra_forbidden() -> None:
    meta = InferenceMetadata(
        inference_time_ms=15.0,
        steps_computed=48,
        frames_returned=1,
        n_samples=1,
        target_hour=18,
        solver=SolverName.MIDPOINT,
        device="cpu",
    )
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GenerateResponse.model_validate(
            {
                "dataset": "nyc_taxi_manhattan_weekday",
                "coordinate_frame": "lonlat",
                "trajectory": [[[-73.98, 40.75]]],
                "metadata": meta.model_dump(),
                "extra": "value",
            }
        )


# -----------------------------------------------------------------------------
# 5. ReferenceResponse Validation Tests
# -----------------------------------------------------------------------------


def test_reference_response_valid() -> None:
    pts: list[tuple[float, float]] = [(-73.98, 40.75), (-73.97, 40.76)]
    resp = ReferenceResponse(
        dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
        coordinate_frame="lonlat",
        target_hour=18,
        points=pts,
        n_points=2,
    )
    assert resp.n_points == 2


def test_reference_response_n_points_mismatch() -> None:
    pts: list[tuple[float, float]] = [(-73.98, 40.75), (-73.97, 40.76)]
    with pytest.raises(ValidationError, match=r"n_points must equal len\(points\)"):
        ReferenceResponse(
            dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
            coordinate_frame="lonlat",
            target_hour=18,
            points=pts,
            n_points=5,
        )


def test_reference_response_extra_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ReferenceResponse.model_validate(
            {
                "dataset": "nyc_taxi_manhattan_weekday",
                "coordinate_frame": "lonlat",
                "target_hour": 18,
                "points": [[-73.98, 40.75]],
                "n_points": 1,
                "extra_key": "val",
            }
        )


# -----------------------------------------------------------------------------
# 6. HealthResponse & ReadyResponse Validation Tests
# -----------------------------------------------------------------------------


def test_health_response_valid() -> None:
    resp = HealthResponse(status="ok", device="cpu")
    assert resp.status == "ok"
    assert resp.device == "cpu"


def test_health_response_extra_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HealthResponse.model_validate({"status": "ok", "device": "cpu", "foo": "bar"})


def test_ready_response_valid() -> None:
    resp = ReadyResponse(status="ready", device="cpu", model_sha256="1234567890abcdef")
    assert resp.status == "ready"
    assert resp.model_sha256 == "1234567890abcdef"


def test_ready_response_extra_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ReadyResponse.model_validate(
            {"status": "ready", "device": "cpu", "model_sha256": "abc", "unexpected": True}
        )


# -----------------------------------------------------------------------------
# 7. MetadataResponse Validation Tests
# -----------------------------------------------------------------------------


def test_metadata_response_valid() -> None:
    meta_dict: dict[str, Any] = {
        "datasets": [{"name": "nyc_taxi_manhattan_weekday"}],
        "solvers": ["euler", "midpoint", "rk4"],
        "limits": {"max_samples": 2000, "max_returned_points": MAX_RETURNED_POINTS},
        "defaults": {"n_samples": 800, "steps": 48},
        "model": {"arch": "FlowMatchingMLP"},
    }
    resp = MetadataResponse.model_validate(meta_dict)
    assert len(resp.datasets) == 1
    assert len(resp.solvers) == 3


def test_metadata_response_extra_forbidden() -> None:
    meta_dict: dict[str, Any] = {
        "datasets": [{"name": "nyc_taxi_manhattan_weekday"}],
        "solvers": ["euler"],
        "limits": {},
        "defaults": {},
        "model": {},
        "extra_info": "bad",
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MetadataResponse.model_validate(meta_dict)
