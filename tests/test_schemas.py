from pathlib import Path

import pytest
from pydantic import ValidationError

from flowtaxi.data.schema import (
    BBoxLonLat,
    DataPipelineParams,
    DataSchemaError,
    MissingCoordinateColumnsError,
    NormalizerArtifact,
    assert_coordinate_columns,
    import_optional_dependency,
    load_data_params,
    ordered_processed_columns,
    ordered_reference_columns,
    validate_processed_columns,
    validate_reference_columns,
)


@pytest.fixture
def valid_bbox_dict() -> dict[str, float]:
    return {
        "min_lon": -74.05,
        "max_lon": -73.70,
        "min_lat": 40.55,
        "max_lat": 40.90,
    }


@pytest.fixture
def valid_params_dict(valid_bbox_dict: dict[str, float]) -> dict[str, object]:
    return {
        "source": "tlc_yellow_gps",
        "year": 2015,
        "month": 1,
        "trip_url": "https://example.com/trip.parquet",
        "zones_url": "https://example.com/zones.zip",
        "borough": "Manhattan",
        "weekdays_only": True,
        "demo_default_hour": 18,
        "allow_zone_sampling_fallback": False,
        "bbox_lonlat": valid_bbox_dict,
        "projected_crs": "EPSG:32618",
        "max_train_points": 500000,
        "max_val_points": 50000,
        "max_test_points": 50000,
        "reference_points_per_hour": 2000,
        "seed": 42,
    }


@pytest.fixture
def valid_normalizer_dict(valid_bbox_dict: dict[str, float]) -> dict[str, object]:
    return {
        "projected_crs": "EPSG:32618",
        "geographic_crs": "EPSG:4326",
        "mean": (585000.0, 4511000.0),
        "std": (4200.0, 6200.0),
        "bounds_lonlat": valid_bbox_dict,
    }


# -----------------------------------------------------------------------------
# 1. BBoxLonLat Validation Tests
# -----------------------------------------------------------------------------


def test_bbox_lonlat_valid(valid_bbox_dict: dict[str, float]) -> None:
    bbox = BBoxLonLat.model_validate(valid_bbox_dict)
    assert bbox.min_lon == -74.05
    assert bbox.max_lon == -73.70


def test_bbox_lonlat_invalid_lon_order(valid_bbox_dict: dict[str, float]) -> None:
    valid_bbox_dict["min_lon"] = -73.00
    valid_bbox_dict["max_lon"] = -74.00
    with pytest.raises(ValidationError, match="min_lon must be strictly smaller than max_lon"):
        BBoxLonLat.model_validate(valid_bbox_dict)


def test_bbox_lonlat_invalid_lat_order(valid_bbox_dict: dict[str, float]) -> None:
    valid_bbox_dict["min_lat"] = 41.00
    valid_bbox_dict["max_lat"] = 40.00
    with pytest.raises(ValidationError, match="min_lat must be strictly smaller than max_lat"):
        BBoxLonLat.model_validate(valid_bbox_dict)


def test_bbox_lonlat_equal_bounds(valid_bbox_dict: dict[str, float]) -> None:
    valid_bbox_dict["min_lon"] = -74.00
    valid_bbox_dict["max_lon"] = -74.00
    with pytest.raises(ValidationError, match="min_lon must be strictly smaller than max_lon"):
        BBoxLonLat.model_validate(valid_bbox_dict)


# -----------------------------------------------------------------------------
# 2. NormalizerArtifact Validation Tests
# -----------------------------------------------------------------------------


def test_normalizer_artifact_valid(valid_normalizer_dict: dict[str, object]) -> None:
    norm = NormalizerArtifact.model_validate(valid_normalizer_dict)
    assert norm.projected_crs == "EPSG:32618"
    assert norm.std == (4200.0, 6200.0)


@pytest.mark.parametrize("zero_or_negative_std", [(0.0, 6200.0), (4200.0, -100.0), (0.0, 0.0)])
def test_normalizer_artifact_non_positive_std(
    valid_normalizer_dict: dict[str, object], zero_or_negative_std: tuple[float, float]
) -> None:
    valid_normalizer_dict["std"] = zero_or_negative_std
    with pytest.raises(
        ValidationError, match="Normalizer std components must be strictly positive"
    ):
        NormalizerArtifact.model_validate(valid_normalizer_dict)


def test_normalizer_artifact_empty_crs(valid_normalizer_dict: dict[str, object]) -> None:
    valid_normalizer_dict["projected_crs"] = "   "
    with pytest.raises(ValidationError, match="CRS string must be nonempty"):
        NormalizerArtifact.model_validate(valid_normalizer_dict)


def test_normalizer_artifact_extra_fields(valid_normalizer_dict: dict[str, object]) -> None:
    valid_normalizer_dict["extra_field"] = "forbidden"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NormalizerArtifact.model_validate(valid_normalizer_dict)


# -----------------------------------------------------------------------------
# 3. DataPipelineParams Validation Tests
# -----------------------------------------------------------------------------


def test_data_pipeline_params_valid(valid_params_dict: dict[str, object]) -> None:
    params = DataPipelineParams.model_validate(valid_params_dict)
    assert params.borough == "Manhattan"
    assert params.demo_default_hour == 18


def test_data_pipeline_params_empty_string(valid_params_dict: dict[str, object]) -> None:
    valid_params_dict["source"] = ""
    with pytest.raises(ValidationError, match="String value must be nonempty"):
        DataPipelineParams.model_validate(valid_params_dict)


def test_data_pipeline_params_invalid_demo_hour(valid_params_dict: dict[str, object]) -> None:
    valid_params_dict["demo_default_hour"] = 25
    with pytest.raises(ValidationError):
        DataPipelineParams.model_validate(valid_params_dict)


def test_data_pipeline_params_extra_forbidden(valid_params_dict: dict[str, object]) -> None:
    valid_params_dict["unknown_param"] = 123
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DataPipelineParams.model_validate(valid_params_dict)


# -----------------------------------------------------------------------------
# 4. assert_coordinate_columns Exception Tests
# -----------------------------------------------------------------------------


def test_assert_coordinate_columns_valid() -> None:
    columns = ["dropoff_longitude", "dropoff_latitude", "passenger_count"]
    # Should not raise
    assert_coordinate_columns(columns, allow_zone_sampling_fallback=False)


def test_assert_coordinate_columns_missing_all_raises() -> None:
    columns = ["pickup_longitude", "pickup_latitude", "dolocationid"]
    with pytest.raises(MissingCoordinateColumnsError) as exc_info:
        assert_coordinate_columns(columns, allow_zone_sampling_fallback=False)

    err_msg = str(exc_info.value)
    assert "dropoff_longitude" in err_msg
    assert "dropoff_latitude" in err_msg
    assert "FlowTaxi's primary result must use coordinate-level TLC data" in err_msg


def test_assert_coordinate_columns_missing_single_raises() -> None:
    columns = ["dropoff_longitude", "passenger_count"]
    with pytest.raises(MissingCoordinateColumnsError) as exc_info:
        assert_coordinate_columns(columns, allow_zone_sampling_fallback=False)

    assert "dropoff_latitude" in str(exc_info.value)


def test_assert_coordinate_columns_fallback_allowed() -> None:
    columns = ["dolocationid", "pulocationid"]
    # Should not raise when fallback is explicitly enabled
    assert_coordinate_columns(columns, allow_zone_sampling_fallback=True)


# -----------------------------------------------------------------------------
# 5. Processed and Reference Column Validation Tests
# -----------------------------------------------------------------------------


def test_validate_processed_columns_success() -> None:
    expected = ordered_processed_columns()
    # Should not raise
    validate_processed_columns(expected)


def test_validate_processed_columns_failure() -> None:
    invalid_columns = ["x_norm", "y_norm", "lon", "lat"]
    with pytest.raises(DataSchemaError, match="Processed taxi parquet columns do not match"):
        validate_processed_columns(invalid_columns)


def test_validate_reference_columns_success() -> None:
    expected = ordered_reference_columns()
    # Should not raise
    validate_reference_columns(expected)


def test_validate_reference_columns_failure() -> None:
    invalid_columns = ["lon", "lat"]
    with pytest.raises(DataSchemaError, match="Reference points parquet columns do not match"):
        validate_reference_columns(invalid_columns)


# -----------------------------------------------------------------------------
# 6. load_data_params Edge-case Error Messaging Tests
# -----------------------------------------------------------------------------


def test_load_data_params_file_not_found(tmp_path: Path) -> None:
    non_existent = tmp_path / "missing_params.yaml"
    with pytest.raises(FileNotFoundError, match="Params file does not exist"):
        load_data_params(non_existent)


def test_load_data_params_missing_data_section(tmp_path: Path) -> None:
    params_file = tmp_path / "no_data.yaml"
    params_file.write_text("model:\n  hidden_dim: 256\n")
    with pytest.raises(DataSchemaError, match=r"does not contain a `data` section"):
        load_data_params(params_file)


def test_load_data_params_non_mapping_data_section(tmp_path: Path) -> None:
    params_file = tmp_path / "sequence_data.yaml"
    params_file.write_text("data:\n  - item1\n  - item2\n")
    with pytest.raises(DataSchemaError, match=r"`data` section in params\.yaml must be a mapping"):
        load_data_params(params_file)


def test_load_data_params_invalid_schema_in_file(tmp_path: Path) -> None:
    params_file = tmp_path / "invalid_schema.yaml"
    params_file.write_text("""data:
  source: tlc_yellow_gps
  year: 1800
  month: 1
  trip_url: "http://example.com"
  zones_url: "http://example.com"
  bbox_lonlat:
    min_lon: -74.05
    max_lon: -73.70
    min_lat: 40.55
    max_lat: 40.90
  max_train_points: 100
  max_val_points: 100
  max_test_points: 100
  reference_points_per_hour: 10
  seed: 42
""")
    with pytest.raises(ValidationError):
        load_data_params(params_file)


def test_load_data_params_valid_file(tmp_path: Path) -> None:
    params_file = tmp_path / "valid_params.yaml"
    params_file.write_text("""data:
  source: tlc_yellow_gps
  year: 2015
  month: 1
  trip_url: "https://example.com/trip.parquet"
  zones_url: "https://example.com/zones.zip"
  borough: Manhattan
  weekdays_only: true
  demo_default_hour: 18
  allow_zone_sampling_fallback: false
  bbox_lonlat:
    min_lon: -74.05
    max_lon: -73.70
    min_lat: 40.55
    max_lat: 40.90
  projected_crs: EPSG:32618
  max_train_points: 500000
  max_val_points: 50000
  max_test_points: 50000
  reference_points_per_hour: 2000
  seed: 42
""")
    params = load_data_params(params_file)
    assert isinstance(params, DataPipelineParams)
    assert params.year == 2015
    assert params.bbox_lonlat.min_lon == -74.05


# -----------------------------------------------------------------------------
# 7. Helper Utilities Tests
# -----------------------------------------------------------------------------


def test_import_optional_dependency_success() -> None:
    mod = import_optional_dependency("math", extra="train")
    assert hasattr(mod, "pi")


def test_import_optional_dependency_missing() -> None:
    with pytest.raises(
        RuntimeError, match=r"Optional dependency 'non_existent_module' is required"
    ):
        import_optional_dependency("non_existent_module", extra="train")


def test_normalize_column_names_and_find_first_present() -> None:
    from flowtaxi.data.schema import find_first_present, normalize_column_names

    cols = ["  Dropoff_Longitude  ", "LATITUDE"]
    assert normalize_column_names(cols) == ["dropoff_longitude", "latitude"]

    assert find_first_present(cols, ["latitude", "lon"]) == "latitude"
    assert find_first_present(cols, ["non_existent"]) is None
