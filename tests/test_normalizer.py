import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flowtaxi.serving.coordinates import (
    LonLatBounds,
    as_coordinate_array,
    filter_lonlat_to_bounds,
    round_lonlat,
)
from flowtaxi.serving.normalizer import CoordinateNormalizer

# -----------------------------------------------------------------------------
# Synthetic Test Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def valid_bounds_mapping() -> dict[str, float]:
    return {
        "min_lon": -74.05,
        "max_lon": -73.70,
        "min_lat": 40.55,
        "max_lat": 40.90,
    }


@pytest.fixture
def valid_normalizer_payload(valid_bounds_mapping: dict[str, float]) -> dict[str, Any]:
    return {
        "mean": [585000.0, 4511000.0],
        "std": [4200.0, 6200.0],
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "bounds_lonlat": valid_bounds_mapping,
    }


@pytest.fixture
def synthetic_normalizer(valid_normalizer_payload: dict[str, Any]) -> CoordinateNormalizer:
    return CoordinateNormalizer(
        mean=np.array(valid_normalizer_payload["mean"], dtype=np.float64),
        std=np.array(valid_normalizer_payload["std"], dtype=np.float64),
        projected_crs=valid_normalizer_payload["projected_crs"],
        geographic_crs=valid_normalizer_payload["geographic_crs"],
        bounds_lonlat=valid_normalizer_payload["bounds_lonlat"],
    )


# -----------------------------------------------------------------------------
# 1. LonLatBounds Unit Tests
# -----------------------------------------------------------------------------


def test_lon_lat_bounds_valid(valid_bounds_mapping: dict[str, float]) -> None:
    bounds = LonLatBounds.from_mapping(valid_bounds_mapping)
    assert bounds.min_lon == -74.05
    assert bounds.max_lon == -73.70
    assert bounds.min_lat == 40.55
    assert bounds.max_lat == 40.90
    assert bounds.to_dict() == valid_bounds_mapping


@pytest.mark.parametrize(
    "invalid_kwargs, err_msg",
    [
        ({"min_lon": float("nan")}, "must be finite"),
        ({"min_lon": -200.0}, "must lie in \\[-180, 180\\]"),
        ({"max_lon": 200.0}, "must lie in \\[-180, 180\\]"),
        ({"min_lat": -100.0}, "must lie in \\[-90, 90\\]"),
        ({"max_lat": 100.0}, "must lie in \\[-90, 90\\]"),
        ({"min_lon": -73.0, "max_lon": -74.0}, "min_lon must be less than max_lon"),
        ({"min_lat": 41.0, "max_lat": 40.0}, "min_lat must be less than max_lat"),
    ],
)
def test_lon_lat_bounds_invalid(invalid_kwargs: dict[str, float], err_msg: str) -> None:
    base = {"min_lon": -74.05, "max_lon": -73.70, "min_lat": 40.55, "max_lat": 40.90}
    base.update(invalid_kwargs)
    with pytest.raises(ValueError, match=err_msg):
        LonLatBounds(**base)


def test_lon_lat_bounds_from_mapping_missing_keys() -> None:
    incomplete = {"min_lon": -74.05, "max_lon": -73.70}
    with pytest.raises(ValueError, match="Missing lon/lat bounds keys"):
        LonLatBounds.from_mapping(incomplete)


def test_lon_lat_bounds_contains(valid_bounds_mapping: dict[str, float]) -> None:
    bounds = LonLatBounds.from_mapping(valid_bounds_mapping)
    points = np.array(
        [
            [-73.98, 40.75],  # Inside
            [-75.00, 40.75],  # Outside lon
            [-73.98, 42.00],  # Outside lat
        ]
    )
    mask = bounds.contains(points)
    assert np.array_equal(mask, np.array([True, False, False]))


# -----------------------------------------------------------------------------
# 2. Coordinate Utilities Helper Tests
# -----------------------------------------------------------------------------


def test_as_coordinate_array_valid() -> None:
    arr = as_coordinate_array([[-73.98, 40.75], [-73.97, 40.76]])
    assert arr.shape == (2, 2)
    assert arr.dtype == np.float64


def test_as_coordinate_array_invalid_shape() -> None:
    with pytest.raises(ValueError, match="must have final dimension 2"):
        as_coordinate_array([1.0, 2.0, 3.0])


def test_as_coordinate_array_non_finite() -> None:
    with pytest.raises(ValueError, match="contains non-finite coordinates"):
        as_coordinate_array([[-73.98, float("nan")]])


def test_round_lonlat() -> None:
    pts = np.array([[-73.987654321, 40.754321098]])
    rounded = round_lonlat(pts, decimals=4)
    assert np.allclose(rounded, [[-73.9877, 40.7543]])


def test_round_lonlat_invalid_decimals() -> None:
    with pytest.raises(ValueError, match="decimals must be non-negative"):
        round_lonlat([[-73.98, 40.75]], decimals=-1)


def test_filter_lonlat_to_bounds(valid_bounds_mapping: dict[str, float]) -> None:
    bounds = LonLatBounds.from_mapping(valid_bounds_mapping)
    pts = np.array(
        [
            [-73.98, 40.75],  # Inside
            [-70.00, 40.75],  # Outside
            [-73.97, 40.76],  # Inside
        ]
    )
    filtered = filter_lonlat_to_bounds(pts, bounds)
    assert filtered.shape == (2, 2)
    assert np.allclose(filtered, [[-73.98, 40.75], [-73.97, 40.76]])


def test_filter_lonlat_to_bounds_invalid_dim(valid_bounds_mapping: dict[str, float]) -> None:
    bounds = LonLatBounds.from_mapping(valid_bounds_mapping)
    pts = np.array([[[-73.98, 40.75]]])  # 3D
    with pytest.raises(ValueError, match="Expected a 2D point array"):
        filter_lonlat_to_bounds(pts, bounds)


# -----------------------------------------------------------------------------
# 3. CoordinateNormalizer Validation & Init Tests
# -----------------------------------------------------------------------------


def test_normalizer_post_init_valid(synthetic_normalizer: CoordinateNormalizer) -> None:
    assert synthetic_normalizer.mean.shape == (2,)
    assert synthetic_normalizer.std.shape == (2,)
    assert synthetic_normalizer.projected_crs == "EPSG:32618"
    assert synthetic_normalizer.geographic_crs == "EPSG:4326"


@pytest.mark.parametrize(
    "override, err_msg",
    [
        ({"mean": [1.0]}, "mean must have shape \\(2,\\)"),
        ({"std": [1.0, 2.0, 3.0]}, "std must have shape \\(2,\\)"),
        ({"mean": [float("nan"), 0.0]}, "mean must contain finite values"),
        ({"std": [1.0, float("inf")]}, "std must contain finite values"),
        ({"std": [1.0, 0.0]}, "std values must be strictly positive"),
        ({"std": [-1.0, 2.0]}, "std values must be strictly positive"),
        ({"projected_crs": ""}, "projected_crs must be non-empty"),
        ({"geographic_crs": ""}, "geographic_crs must be non-empty"),
    ],
)
def test_normalizer_post_init_invalid(
    valid_normalizer_payload: dict[str, Any], override: dict[str, Any], err_msg: str
) -> None:
    payload = valid_normalizer_payload.copy()
    payload.update(override)
    with pytest.raises(ValueError, match=err_msg):
        CoordinateNormalizer(
            mean=np.array(payload["mean"], dtype=np.float64),
            std=np.array(payload["std"], dtype=np.float64),
            projected_crs=payload["projected_crs"],
            geographic_crs=payload["geographic_crs"],
            bounds_lonlat=payload["bounds_lonlat"],
        )


# -----------------------------------------------------------------------------
# 4. CoordinateNormalizer Loading Tests
# -----------------------------------------------------------------------------


def test_normalizer_load_success(tmp_path: Path, valid_normalizer_payload: dict[str, Any]) -> None:
    file_path = tmp_path / "normalizer.json"
    file_path.write_text(json.dumps(valid_normalizer_payload), encoding="utf-8")

    norm = CoordinateNormalizer.load(file_path)
    assert np.allclose(norm.mean, [585000.0, 4511000.0])
    assert np.allclose(norm.std, [4200.0, 6200.0])
    assert norm.projected_crs == "EPSG:32618"


def test_normalizer_load_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="Normalizer artifact not found"):
        CoordinateNormalizer.load(missing_path)


def test_normalizer_load_non_dict_json(tmp_path: Path) -> None:
    file_path = tmp_path / "array.json"
    file_path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        CoordinateNormalizer.load(file_path)


def test_normalizer_load_missing_keys(tmp_path: Path) -> None:
    file_path = tmp_path / "incomplete.json"
    file_path.write_text(json.dumps({"mean": [0.0, 0.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        CoordinateNormalizer.load(file_path)


def test_normalizer_load_invalid_types(
    tmp_path: Path, valid_normalizer_payload: dict[str, Any]
) -> None:
    # Invalid projected_crs
    p1 = valid_normalizer_payload.copy()
    p1["projected_crs"] = ""
    f1 = tmp_path / "p1.json"
    f1.write_text(json.dumps(p1))
    with pytest.raises(ValueError, match="projected_crs must be a non-empty string"):
        CoordinateNormalizer.load(f1)

    # Invalid geographic_crs
    p2 = valid_normalizer_payload.copy()
    p2["geographic_crs"] = 123
    f2 = tmp_path / "p2.json"
    f2.write_text(json.dumps(p2))
    with pytest.raises(ValueError, match="geographic_crs must be a non-empty string"):
        CoordinateNormalizer.load(f2)

    # Invalid bounds_lonlat
    p3 = valid_normalizer_payload.copy()
    p3["bounds_lonlat"] = "invalid"
    f3 = tmp_path / "p3.json"
    f3.write_text(json.dumps(p3))
    with pytest.raises(ValueError, match="bounds_lonlat must be an object"):
        CoordinateNormalizer.load(f3)


# -----------------------------------------------------------------------------
# 5. Coordinate Transformations & Round-trip Consistency Tests
# -----------------------------------------------------------------------------


def test_normalized_to_projected_and_back(synthetic_normalizer: CoordinateNormalizer) -> None:
    # 0.0 normalized coordinate maps exactly to mean
    norm_pts = np.array([[0.0, 0.0], [1.0, -1.0]])
    proj_pts = synthetic_normalizer.normalized_to_projected(norm_pts)

    expected_proj = np.array(
        [
            [585000.0, 4511000.0],
            [585000.0 + 4200.0, 4511000.0 - 6200.0],
        ]
    )
    assert np.allclose(proj_pts, expected_proj)

    # Round trip
    back_to_norm = synthetic_normalizer.projected_to_normalized(proj_pts)
    assert np.allclose(back_to_norm, norm_pts)


def test_normalized_to_lonlat_roundtrip(synthetic_normalizer: CoordinateNormalizer) -> None:
    # Synthetic normalized coordinates
    norm_pts = np.array([[0.0, 0.0], [0.5, -0.5], [-0.2, 0.3]])

    # Forward transform to lonlat
    lonlat_pts = synthetic_normalizer.normalized_to_lonlat(norm_pts)
    assert lonlat_pts.shape == norm_pts.shape

    # Coordinates in Manhattan should be near lon ~ -73.9, lat ~ 40.7
    assert np.all(lonlat_pts[:, 0] > -75.0) and np.all(lonlat_pts[:, 0] < -73.0)
    assert np.all(lonlat_pts[:, 1] > 40.0) and np.all(lonlat_pts[:, 1] < 42.0)

    # Inverse transform back to normalized
    recovered_norm = synthetic_normalizer.lonlat_to_normalized(lonlat_pts)
    assert np.allclose(recovered_norm, norm_pts, atol=1e-5)


def test_trajectory_3d_shape_transformation(
    synthetic_normalizer: CoordinateNormalizer,
) -> None:
    # 3D Trajectory shape: (frames=4, samples=10, coords=2)
    traj_3d = np.random.default_rng(42).normal(size=(4, 10, 2))

    lonlat_3d = synthetic_normalizer.normalized_to_lonlat(traj_3d)
    assert lonlat_3d.shape == (4, 10, 2)

    recovered_traj = synthetic_normalizer.lonlat_to_normalized(lonlat_3d)
    assert np.allclose(recovered_traj, traj_3d, atol=1e-5)
