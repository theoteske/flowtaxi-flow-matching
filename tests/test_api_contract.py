from __future__ import annotations

import math
from typing import Any

from fastapi.testclient import TestClient


def _valid_generate_payload() -> dict[str, Any]:
    return {
        "dataset": "nyc_taxi_manhattan_weekday",
        "target_hour": 18,
        "solver": "midpoint",
        "n_samples": 50,
        "steps": 8,
        "trajectory_stride": 4,
        "seed": 123,
    }


def test_health_returns_ok(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["device"], str)


def test_ready_returns_model_sha(api_client: TestClient) -> None:
    response = api_client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["device"] == "cpu"
    assert isinstance(body["model_sha256"], str)
    assert len(body["model_sha256"]) == 64


def test_metadata_contract(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/metadata")

    assert response.status_code == 200
    body = response.json()

    assert body["datasets"]
    assert body["datasets"][0]["id"] == "nyc_taxi_manhattan_weekday"
    assert set(body["solvers"]) == {"euler", "midpoint", "rk4"}
    assert body["limits"]["max_samples"] == 2_000
    assert body["limits"]["max_steps"] == 256
    assert body["limits"]["max_returned_points"] == 100_000
    assert body["defaults"]["target_hour"] == 18
    assert body["defaults"]["solver"] == "midpoint"
    assert body["model"]["model_sha256"]


def test_generate_returns_full_lonlat_trajectory(api_client: TestClient) -> None:
    payload = _valid_generate_payload()

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 200
    body = response.json()

    expected_frames = math.ceil(payload["steps"] / payload["trajectory_stride"]) + 1

    assert body["dataset"] == "nyc_taxi_manhattan_weekday"
    assert body["coordinate_frame"] == "lonlat"

    trajectory = body["trajectory"]
    assert len(trajectory) == expected_frames
    assert len(trajectory[0]) == payload["n_samples"]
    assert len(trajectory[0][0]) == 2

    first_lon, first_lat = trajectory[-1][0]
    assert math.isfinite(float(first_lon))
    assert math.isfinite(float(first_lat))
    assert -180.0 <= float(first_lon) <= 180.0
    assert -90.0 <= float(first_lat) <= 90.0

    metadata = body["metadata"]
    assert metadata["steps_computed"] == payload["steps"]
    assert metadata["frames_returned"] == expected_frames
    assert metadata["n_samples"] == payload["n_samples"]
    assert metadata["target_hour"] == payload["target_hour"]
    assert metadata["solver"] == payload["solver"]
    assert metadata["model_sha256"]


def test_reference_returns_lonlat_points(api_client: TestClient) -> None:
    response = api_client.get(
        "/api/v1/reference",
        params={
            "target_hour": 18,
            "n_points": 50,
            "seed": 123,
        },
    )

    assert response.status_code == 200
    body = response.json()

    assert body["dataset"] == "nyc_taxi_manhattan_weekday"
    assert body["coordinate_frame"] == "lonlat"
    assert body["target_hour"] == 18
    assert body["n_points"] == 50
    assert len(body["points"]) == 50
    assert len(body["points"][0]) == 2

    lon, lat = body["points"][0]
    assert math.isfinite(float(lon))
    assert math.isfinite(float(lat))


def test_generate_rejects_invalid_n_samples(api_client: TestClient) -> None:
    payload = _valid_generate_payload()
    payload["n_samples"] = 49

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 422


def test_generate_rejects_invalid_steps(api_client: TestClient) -> None:
    payload = _valid_generate_payload()
    payload["steps"] = 7

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 422


def test_generate_rejects_invalid_target_hour(api_client: TestClient) -> None:
    payload = _valid_generate_payload()
    payload["target_hour"] = 24

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 422


def test_generate_rejects_huge_response_size(api_client: TestClient) -> None:
    payload = {
        "dataset": "nyc_taxi_manhattan_weekday",
        "target_hour": 18,
        "solver": "midpoint",
        "n_samples": 2_000,
        "steps": 256,
        "trajectory_stride": 1,
        "seed": 123,
    }

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 422


def test_generate_rejects_extra_fields(api_client: TestClient) -> None:
    payload = _valid_generate_payload()
    payload["unexpected"] = "forbidden"

    response = api_client.post("/api/v1/generate", json=payload)

    assert response.status_code == 422


def test_reference_rejects_invalid_query(api_client: TestClient) -> None:
    response = api_client.get(
        "/api/v1/reference",
        params={
            "target_hour": 24,
            "n_points": 50,
        },
    )

    assert response.status_code == 422
