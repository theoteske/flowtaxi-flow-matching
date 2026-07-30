from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flowtaxi.data.preprocess_taxi import (
    _assign_temporal_split,
    _build_reference_frame,
    _fit_and_apply_normalizer,
)
from flowtaxi.data.schema import (
    BBoxLonLat,
    DataPipelineParams,
    DataSchemaError,
    SplitName,
    ordered_reference_columns,
)


@pytest.fixture
def mock_params() -> DataPipelineParams:
    return DataPipelineParams(
        source="tlc_yellow_gps",
        year=2015,
        month=1,
        trip_url="http://example.com/trip.parquet",
        zones_url="http://example.com/zones.zip",
        borough="Manhattan",
        weekdays_only=True,
        demo_default_hour=18,
        allow_zone_sampling_fallback=False,
        bbox_lonlat=BBoxLonLat(
            min_lon=-74.05,
            max_lon=-73.70,
            min_lat=40.55,
            max_lat=40.90,
        ),
        projected_crs="EPSG:32618",
        max_train_points=1000,
        max_val_points=200,
        max_test_points=200,
        reference_points_per_hour=5,
        seed=42,
    )


# -----------------------------------------------------------------------------
# 1. Temporal Split Tests
# -----------------------------------------------------------------------------


def test_assign_temporal_split_success() -> None:
    dates = [date(2015, 1, day) for day in range(1, 11)]  # 10 distinct dates
    df = pd.DataFrame(
        {
            "dropoff_date": dates * 10,
            "dropoff_hour": [12] * 100,
        }
    )

    split_df, date_ranges = _assign_temporal_split(df)

    assert "split" in split_df.columns
    assert set(split_df["split"].unique()) == {
        SplitName.TRAIN.value,
        SplitName.VAL.value,
        SplitName.TEST.value,
    }

    train_dates = set(split_df[split_df["split"] == SplitName.TRAIN.value]["dropoff_date"])
    val_dates = set(split_df[split_df["split"] == SplitName.VAL.value]["dropoff_date"])
    test_dates = set(split_df[split_df["split"] == SplitName.TEST.value]["dropoff_date"])

    # Disjoint check
    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)

    # Ordering check: max(train) < min(val) and max(val) < min(test)
    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)

    assert "train" in date_ranges
    assert "val" in date_ranges
    assert "test" in date_ranges


def test_assign_temporal_split_insufficient_dates() -> None:
    dates = [date(2015, 1, 1), date(2015, 1, 2)]
    df = pd.DataFrame({"dropoff_date": dates, "dropoff_hour": [10, 11]})

    with pytest.raises(DataSchemaError, match=r"at least 3 distinct drop-off dates"):
        _assign_temporal_split(df)


# -----------------------------------------------------------------------------
# 2. Fit and Apply Normalizer Tests (Train-Only Fitting)
# -----------------------------------------------------------------------------


def test_fit_and_apply_normalizer_train_only(mock_params: DataPipelineParams) -> None:
    # Construct train points with known mean=(100.0, 200.0) and std=(10.0, 20.0)
    train_x = [90.0, 110.0, 100.0, 100.0]
    train_y = [180.0, 220.0, 200.0, 200.0]

    val_x = [500.0, 600.0]  # Different values
    val_y = [1000.0, 1100.0]

    test_x = [700.0]
    test_y = [1200.0]

    df = pd.DataFrame(
        {
            "x_proj": train_x + val_x + test_x,
            "y_proj": train_y + val_y + test_y,
            "split": [SplitName.TRAIN.value] * 4
            + [SplitName.VAL.value] * 2
            + [SplitName.TEST.value] * 1,
        }
    )

    norm_df, artifact = _fit_and_apply_normalizer(df, mock_params)

    # Check that normalizer artifact mean/std strictly match train stats
    expected_train_mean_x = float(np.mean(train_x))
    expected_train_mean_y = float(np.mean(train_y))
    expected_train_std_x = float(np.std(train_x, ddof=0))
    expected_train_std_y = float(np.std(train_y, ddof=0))

    assert pytest.approx(artifact.mean[0]) == expected_train_mean_x
    assert pytest.approx(artifact.mean[1]) == expected_train_mean_y
    assert pytest.approx(artifact.std[0]) == expected_train_std_x
    assert pytest.approx(artifact.std[1]) == expected_train_std_y

    # Check normalized values for val points use train mean/std
    val_row_0 = norm_df[norm_df["split"] == SplitName.VAL.value].iloc[0]
    expected_val_x_norm = (500.0 - expected_train_mean_x) / expected_train_std_x
    expected_val_y_norm = (1000.0 - expected_train_mean_y) / expected_train_std_y

    assert pytest.approx(val_row_0["x_norm"]) == expected_val_x_norm
    assert pytest.approx(val_row_0["y_norm"]) == expected_val_y_norm


def test_fit_and_apply_normalizer_small_std_raises(
    mock_params: DataPipelineParams,
) -> None:
    df = pd.DataFrame(
        {
            "x_proj": [100.0, 100.0, 100.0],
            "y_proj": [200.0, 200.0, 200.0],
            "split": [SplitName.TRAIN.value] * 3,
        }
    )

    with pytest.raises(DataSchemaError, match=r"standard deviation is too small"):
        _fit_and_apply_normalizer(df, mock_params)


# -----------------------------------------------------------------------------
# 3. Build Reference Frame Tests (Held-out Test Only)
# -----------------------------------------------------------------------------


def test_build_reference_frame_test_only(mock_params: DataPipelineParams) -> None:
    records: list[dict[str, Any]] = []

    # Add train and val rows that should be ignored
    for hour in range(24):
        for _ in range(10):
            records.append(
                {
                    "lon": -73.98,
                    "lat": 40.75,
                    "dropoff_hour": hour,
                    "zone_id": 140,
                    "h3_r9": "892a100893bffff",
                    "split": SplitName.TRAIN.value,
                }
            )

    # Add test rows (10 per hour)
    for hour in range(24):
        for idx in range(10):
            records.append(
                {
                    "lon": -73.98 + idx * 0.001,
                    "lat": 40.75 + idx * 0.001,
                    "dropoff_hour": hour,
                    "zone_id": 140,
                    "h3_r9": "892a100893bffff",
                    "split": SplitName.TEST.value,
                }
            )

    processed_df = pd.DataFrame(records)

    ref_df = _build_reference_frame(processed_df, mock_params)

    # Must contain exact reference columns
    assert list(ref_df.columns) == ordered_reference_columns()
    assert "split" not in ref_df.columns

    # Must not exceed reference_points_per_hour (5) per hour
    counts_per_hour = ref_df["dropoff_hour"].value_counts()
    for count in counts_per_hour:
        assert count <= mock_params.reference_points_per_hour

    assert len(ref_df) == 24 * mock_params.reference_points_per_hour


def test_build_reference_frame_empty_test_raises(
    mock_params: DataPipelineParams,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [-73.98],
            "lat": [40.75],
            "dropoff_hour": [18],
            "zone_id": [140],
            "h3_r9": ["892a100893bffff"],
            "split": [SplitName.TRAIN.value],
        }
    )

    with pytest.raises(DataSchemaError, match=r"test split is empty"):
        _build_reference_frame(df, mock_params)
