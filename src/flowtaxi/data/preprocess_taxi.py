from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from rich.console import Console

from flowtaxi.data.schema import (
    DROPOFF_TIMESTAMP_CANDIDATES,
    DROPOFF_ZONE_ID_CANDIDATES,
    PICKUP_TIMESTAMP_CANDIDATES,
    TRIP_DISTANCE_CANDIDATES,
    VALID_SPLITS,
    ZONE_LOCATION_ID_CANDIDATES,
    DataPipelineParams,
    DataSchemaError,
    NormalizerArtifact,
    SplitName,
    assert_coordinate_columns,
    find_first_present,
    import_optional_dependency,
    load_data_params,
    missing_coordinate_columns,
    normalize_column_name,
    ordered_processed_columns,
    ordered_reference_columns,
    validate_processed_columns,
    validate_reference_columns,
)

console = Console()

GEOGRAPHIC_CRS = "EPSG:4326"
DEFAULT_ZONES_CRS = "EPSG:2263"
H3_RESOLUTION = 9
MIN_DURATION_MINUTES = 1.0
MAX_DURATION_MINUTES = 180.0


def _require_first_present(
    columns: set[str],
    candidates: Sequence[str],
    purpose: str,
) -> str:
    column = find_first_present(columns, candidates)

    if column is None:
        raise DataSchemaError(
            f"Could not find a {purpose} column. Tried candidates: {tuple(candidates)}."
        )

    return column


def _lowercase_lazy_frame_columns(lazy_frame: Any) -> Any:
    schema = lazy_frame.collect_schema()
    original_names = list(schema.names())
    normalized_names = [normalize_column_name(name) for name in original_names]

    if len(set(normalized_names)) != len(normalized_names):
        raise DataSchemaError(
            "Lowercasing raw parquet columns would create duplicate names. "
            f"Original columns: {original_names}"
        )

    rename_map = {
        old_name: new_name
        for old_name, new_name in zip(original_names, normalized_names, strict=True)
        if old_name != new_name
    }

    return lazy_frame.rename(rename_map)


def _scan_lowercase_parquet(raw_path: Path) -> Any:
    polars = import_optional_dependency("polars", extra="train")
    return _lowercase_lazy_frame_columns(polars.scan_parquet(str(raw_path)))


def _raw_normalized_columns(raw_path: Path) -> set[str]:
    lazy_frame = _scan_lowercase_parquet(raw_path)
    return set(lazy_frame.collect_schema().names())


def _datetime_expression(polars: Any, schema: Any, column: str) -> Any:
    dtype = schema[column]
    string_dtype = getattr(polars, "String", None)
    utf8_dtype = getattr(polars, "Utf8", None)

    if dtype in (string_dtype, utf8_dtype):
        return polars.col(column).str.strptime(polars.Datetime, strict=False)

    return polars.col(column).cast(polars.Datetime, strict=False)


def _combine_filters(filters: Sequence[Any]) -> Any:
    if not filters:
        raise ValueError("At least one filter expression is required.")

    expression = filters[0]
    for next_filter in filters[1:]:
        expression = expression & next_filter

    return expression


def _read_coordinate_candidates(raw_path: Path, params: DataPipelineParams) -> Any:
    polars = import_optional_dependency("polars", extra="train")

    lazy_frame = _scan_lowercase_parquet(raw_path)
    schema = lazy_frame.collect_schema()
    columns = set(schema.names())

    dropoff_ts_col = _require_first_present(
        columns,
        DROPOFF_TIMESTAMP_CANDIDATES,
        "drop-off timestamp",
    )
    pickup_ts_col = _require_first_present(
        columns,
        PICKUP_TIMESTAMP_CANDIDATES,
        "pickup timestamp",
    )
    trip_distance_col = _require_first_present(
        columns,
        TRIP_DISTANCE_CANDIDATES,
        "trip distance",
    )

    lazy_frame = lazy_frame.select(
        [
            polars.col("dropoff_longitude").cast(polars.Float64, strict=False).alias("lon"),
            polars.col("dropoff_latitude").cast(polars.Float64, strict=False).alias("lat"),
            _datetime_expression(polars, schema, dropoff_ts_col).alias("dropoff_datetime"),
            _datetime_expression(polars, schema, pickup_ts_col).alias("pickup_datetime"),
            polars.col(trip_distance_col).cast(polars.Float64, strict=False).alias("trip_distance"),
        ]
    )

    lazy_frame = lazy_frame.with_columns(
        (
            (polars.col("dropoff_datetime") - polars.col("pickup_datetime")).dt.total_seconds()
            / 60.0
        ).alias("duration_minutes")
    )

    bbox = params.bbox_lonlat
    filters = [
        polars.col("lon").is_not_null(),
        polars.col("lat").is_not_null(),
        polars.col("lon").is_finite(),
        polars.col("lat").is_finite(),
        polars.col("lon").is_between(bbox.min_lon, bbox.max_lon, closed="both"),
        polars.col("lat").is_between(bbox.min_lat, bbox.max_lat, closed="both"),
        polars.col("trip_distance").is_not_null(),
        polars.col("trip_distance") > 0.0,
        polars.col("dropoff_datetime").is_not_null(),
        polars.col("pickup_datetime").is_not_null(),
        polars.col("duration_minutes").is_between(
            MIN_DURATION_MINUTES,
            MAX_DURATION_MINUTES,
            closed="both",
        ),
    ]

    if params.weekdays_only:
        filters.append(polars.col("dropoff_datetime").dt.weekday() <= 5)

    return (
        lazy_frame.filter(_combine_filters(filters))
        .with_columns(
            [
                polars.col("dropoff_datetime").dt.date().alias("dropoff_date"),
                polars.col("dropoff_datetime").dt.hour().cast(polars.Int16).alias("dropoff_hour"),
            ]
        )
        .select(["lon", "lat", "dropoff_date", "dropoff_hour"])
        .collect()
    )


def _read_zone_fallback_candidates(raw_path: Path, params: DataPipelineParams) -> Any:
    polars = import_optional_dependency("polars", extra="train")

    lazy_frame = _scan_lowercase_parquet(raw_path)
    schema = lazy_frame.collect_schema()
    columns = set(schema.names())

    zone_id_col = _require_first_present(
        columns,
        DROPOFF_ZONE_ID_CANDIDATES,
        "drop-off zone id",
    )
    dropoff_ts_col = _require_first_present(
        columns,
        DROPOFF_TIMESTAMP_CANDIDATES,
        "drop-off timestamp",
    )
    pickup_ts_col = _require_first_present(
        columns,
        PICKUP_TIMESTAMP_CANDIDATES,
        "pickup timestamp",
    )
    trip_distance_col = _require_first_present(
        columns,
        TRIP_DISTANCE_CANDIDATES,
        "trip distance",
    )

    lazy_frame = lazy_frame.select(
        [
            polars.col(zone_id_col).cast(polars.Int64, strict=False).alias("zone_id"),
            _datetime_expression(polars, schema, dropoff_ts_col).alias("dropoff_datetime"),
            _datetime_expression(polars, schema, pickup_ts_col).alias("pickup_datetime"),
            polars.col(trip_distance_col).cast(polars.Float64, strict=False).alias("trip_distance"),
        ]
    )

    lazy_frame = lazy_frame.with_columns(
        (
            (polars.col("dropoff_datetime") - polars.col("pickup_datetime")).dt.total_seconds()
            / 60.0
        ).alias("duration_minutes")
    )

    filters = [
        polars.col("zone_id").is_not_null(),
        polars.col("trip_distance").is_not_null(),
        polars.col("trip_distance") > 0.0,
        polars.col("dropoff_datetime").is_not_null(),
        polars.col("pickup_datetime").is_not_null(),
        polars.col("duration_minutes").is_between(
            MIN_DURATION_MINUTES,
            MAX_DURATION_MINUTES,
            closed="both",
        ),
    ]

    if params.weekdays_only:
        filters.append(polars.col("dropoff_datetime").dt.weekday() <= 5)

    return (
        lazy_frame.filter(_combine_filters(filters))
        .with_columns(
            [
                polars.col("dropoff_datetime").dt.date().alias("dropoff_date"),
                polars.col("dropoff_datetime").dt.hour().cast(polars.Int16).alias("dropoff_hour"),
            ]
        )
        .select(["zone_id", "dropoff_date", "dropoff_hour"])
        .collect()
    )


def _load_manhattan_zones(zones_zip: Path, borough: str) -> Any:
    geopandas = import_optional_dependency("geopandas", extra="train")

    zip_uri = f"zip://{zones_zip.resolve()}!taxi_zones"
    try:
        zones = geopandas.read_file(zip_uri)
    except Exception:
        zones = geopandas.read_file(f"zip://{zones_zip.resolve()}")

    normalized_columns = [normalize_column_name(str(column)) for column in zones.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise DataSchemaError("Lowercasing taxi zone columns would create duplicates.")

    zones.columns = normalized_columns

    zone_id_col = find_first_present(zones.columns, ZONE_LOCATION_ID_CANDIDATES)
    if zone_id_col is None:
        raise DataSchemaError("Taxi zones shapefile does not contain a TLC LocationID column.")

    if zone_id_col != "zone_id":
        zones = zones.rename(columns={zone_id_col: "zone_id"})

    if "borough" not in zones.columns:
        raise DataSchemaError("Taxi zones shapefile does not contain a borough column.")

    zones = zones[zones["borough"].astype(str).str.lower() == borough.lower()].copy()

    if zones.empty:
        raise DataSchemaError(f"No taxi zones found for borough={borough!r}.")

    zones["zone_id"] = zones["zone_id"].astype("int64")

    if zones.crs is None:
        zones = zones.set_crs(DEFAULT_ZONES_CRS, allow_override=True)

    return zones.loc[:, ["zone_id", "borough", "geometry"]].copy()


def _spatial_join_to_zones(candidate_frame: Any, zones: Any) -> Any:
    geopandas = import_optional_dependency("geopandas", extra="train")

    points_df = candidate_frame.to_pandas()
    if points_df.empty:
        raise DataSchemaError("No candidate coordinate rows remain after quality filters.")

    points = geopandas.GeoDataFrame(
        points_df,
        geometry=geopandas.points_from_xy(points_df["lon"], points_df["lat"]),
        crs=GEOGRAPHIC_CRS,
    )

    zones_wgs84 = zones.to_crs(GEOGRAPHIC_CRS)
    joined = geopandas.sjoin(
        points,
        zones_wgs84.loc[:, ["zone_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    if joined.empty:
        raise DataSchemaError("No drop-off points joined to Manhattan taxi zones.")

    drop_columns = [column for column in ("index_right", "geometry") if column in joined.columns]
    joined = joined.drop(columns=drop_columns)
    joined["zone_id"] = joined["zone_id"].astype("int64")

    return joined.loc[
        :,
        ["lon", "lat", "dropoff_date", "dropoff_hour", "zone_id"],
    ].copy()


def _filter_to_manhattan_zone_ids(candidate_frame: Any, zones: Any) -> Any:
    candidate_df = candidate_frame.to_pandas()
    if candidate_df.empty:
        raise DataSchemaError("No zone-id rows remain after quality filters.")

    valid_zone_ids = {int(zone_id) for zone_id in zones["zone_id"].tolist()}

    candidate_df["zone_id"] = candidate_df["zone_id"].astype("int64")
    candidate_df = candidate_df[candidate_df["zone_id"].isin(valid_zone_ids)].copy()

    if candidate_df.empty:
        raise DataSchemaError("No fallback zone-id rows belong to Manhattan zones.")

    return candidate_df.loc[
        :,
        ["zone_id", "dropoff_date", "dropoff_hour"],
    ].copy()


def _date_range_payload(dates: Sequence[Any]) -> dict[str, Any]:
    return {
        "start": str(dates[0]),
        "end": str(dates[-1]),
        "n_dates": len(dates),
    }


def _assign_temporal_split(frame: Any) -> tuple[Any, dict[str, Any]]:
    frame = frame.dropna(subset=["dropoff_date"]).copy()

    unique_dates = sorted(frame["dropoff_date"].unique().tolist())
    n_dates = len(unique_dates)

    if n_dates < 3:
        raise DataSchemaError("Temporal split requires at least 3 distinct drop-off dates.")

    train_end = math.floor(n_dates * 0.70)
    if train_end >= n_dates - 1:
        train_end = n_dates - 2
    train_end = max(train_end, 1)

    val_end = math.floor(n_dates * 0.85)
    val_end = max(val_end, train_end + 1)
    if val_end >= n_dates:
        val_end = n_dates - 1

    train_dates = unique_dates[:train_end]
    val_dates = unique_dates[train_end:val_end]
    test_dates = unique_dates[val_end:]

    split_by_date: dict[Any, str] = {}
    split_by_date.update(dict.fromkeys(train_dates, SplitName.TRAIN.value))
    split_by_date.update(dict.fromkeys(val_dates, SplitName.VAL.value))
    split_by_date.update(dict.fromkeys(test_dates, SplitName.TEST.value))

    frame["split"] = frame["dropoff_date"].map(split_by_date)

    if frame["split"].isna().any():
        raise DataSchemaError("Temporal split assignment produced null split values.")

    date_ranges = {
        SplitName.TRAIN.value: _date_range_payload(train_dates),
        SplitName.VAL.value: _date_range_payload(val_dates),
        SplitName.TEST.value: _date_range_payload(test_dates),
    }

    return frame, date_ranges


def _limit_split_counts(frame: Any, params: DataPipelineParams) -> Any:
    pandas = import_optional_dependency("pandas", extra="train")

    max_by_split = {
        SplitName.TRAIN.value: params.max_train_points,
        SplitName.VAL.value: params.max_val_points,
        SplitName.TEST.value: params.max_test_points,
    }

    pieces: list[Any] = []

    for offset, (split, max_points) in enumerate(max_by_split.items()):
        split_frame = frame[frame["split"] == split].copy()

        if split_frame.empty:
            raise DataSchemaError(f"Split {split!r} is empty after preprocessing.")

        if len(split_frame) > max_points:
            split_frame = split_frame.sample(
                n=max_points,
                random_state=params.seed + offset,
            )

        pieces.append(split_frame)

    limited = pandas.concat(pieces, ignore_index=True)
    return limited.sort_values(["dropoff_date", "dropoff_hour"]).reset_index(drop=True)


def _sample_points_inside_zones(frame: Any, zones: Any, seed: int) -> Any:
    geometry_module = import_optional_dependency("shapely.geometry", extra="train")
    point_type = geometry_module.Point

    zones_wgs84 = zones.to_crs(GEOGRAPHIC_CRS)
    geometry_by_zone_id = {
        int(row.zone_id): row.geometry for row in zones_wgs84.itertuples(index=False)
    }

    rng = np.random.default_rng(seed)
    longitudes: list[float] = []
    latitudes: list[float] = []

    for zone_id_value in frame["zone_id"].astype("int64").tolist():
        zone_id = int(zone_id_value)
        geometry = geometry_by_zone_id[zone_id]
        min_x, min_y, max_x, max_y = geometry.bounds

        sampled_point = None
        for _ in range(10_000):
            candidate = point_type(
                float(rng.uniform(min_x, max_x)),
                float(rng.uniform(min_y, max_y)),
            )

            if geometry.contains(candidate):
                sampled_point = candidate
                break

        if sampled_point is None:
            sampled_point = geometry.representative_point()

        longitudes.append(float(sampled_point.x))
        latitudes.append(float(sampled_point.y))

    output = frame.copy()
    output["lon"] = longitudes
    output["lat"] = latitudes

    return output.loc[
        :,
        ["lon", "lat", "dropoff_date", "dropoff_hour", "zone_id", "split"],
    ].copy()


def _add_projected_coordinates(frame: Any, projected_crs: str) -> Any:
    pyproj = import_optional_dependency("pyproj", extra="train")

    transformer = pyproj.Transformer.from_crs(
        GEOGRAPHIC_CRS,
        projected_crs,
        always_xy=True,
    )

    lon = frame["lon"].to_numpy(dtype=np.float64)
    lat = frame["lat"].to_numpy(dtype=np.float64)

    x_proj, y_proj = transformer.transform(lon, lat)

    output = frame.copy()
    output["x_proj"] = np.asarray(x_proj, dtype=np.float64)
    output["y_proj"] = np.asarray(y_proj, dtype=np.float64)

    return output


def _fit_and_apply_normalizer(
    frame: Any,
    params: DataPipelineParams,
) -> tuple[Any, NormalizerArtifact]:
    train_frame = frame[frame["split"] == SplitName.TRAIN.value]

    if len(train_frame) < 2:
        raise DataSchemaError("Need at least two train points to fit coordinate normalizer.")

    train_xy = train_frame.loc[:, ["x_proj", "y_proj"]].to_numpy(dtype=np.float64)

    mean = train_xy.mean(axis=0)
    std = train_xy.std(axis=0, ddof=0)

    if np.any(std <= 1.0e-8):
        raise DataSchemaError("Train-only projected coordinate standard deviation is too small.")

    all_xy = frame.loc[:, ["x_proj", "y_proj"]].to_numpy(dtype=np.float64)
    normalized = (all_xy - mean) / std

    output = frame.copy()
    output["x_norm"] = normalized[:, 0]
    output["y_norm"] = normalized[:, 1]

    normalizer = NormalizerArtifact(
        projected_crs=params.projected_crs,
        geographic_crs=GEOGRAPHIC_CRS,
        mean=(float(mean[0]), float(mean[1])),
        std=(float(std[0]), float(std[1])),
        bounds_lonlat=params.bbox_lonlat,
    )

    return output, normalizer


def _add_h3_cells(frame: Any, resolution: int = H3_RESOLUTION) -> Any:
    h3 = import_optional_dependency("h3", extra="train")

    converter = getattr(h3, "latlng_to_cell", None)
    if converter is None:
        converter = getattr(h3, "geo_to_h3", None)

    if converter is None:
        raise RuntimeError("Installed h3 package does not expose latlng_to_cell or geo_to_h3.")

    output = frame.copy()
    output["h3_r9"] = [
        str(converter(float(lat), float(lon), resolution))
        for lon, lat in zip(output["lon"].tolist(), output["lat"].tolist(), strict=True)
    ]

    return output


def _finalize_processed_frame(frame: Any) -> Any:
    output = frame.copy()

    for column in ("x_norm", "y_norm", "x_proj", "y_proj", "lon", "lat"):
        output[column] = output[column].astype("float64")

    output["dropoff_hour"] = output["dropoff_hour"].astype("int16")
    output["zone_id"] = output["zone_id"].astype("int64")
    output["h3_r9"] = output["h3_r9"].astype(str)
    output["split"] = output["split"].astype(str)

    output = output.loc[:, ordered_processed_columns()].copy()
    validate_processed_columns(output.columns)

    return output


def _build_reference_frame(processed_frame: Any, params: DataPipelineParams) -> Any:
    pandas = import_optional_dependency("pandas", extra="train")

    test_frame = processed_frame[processed_frame["split"] == SplitName.TEST.value].copy()

    if test_frame.empty:
        raise DataSchemaError("Cannot build UI reference artifact because test split is empty.")

    pieces: list[Any] = []

    for hour, hour_frame in test_frame.groupby("dropoff_hour", sort=True):
        hour_int = int(hour)

        if len(hour_frame) > params.reference_points_per_hour:
            hour_frame = hour_frame.sample(
                n=params.reference_points_per_hour,
                random_state=params.seed + hour_int,
            )

        pieces.append(hour_frame)

    reference = pandas.concat(pieces, ignore_index=True)
    reference = reference.loc[:, ordered_reference_columns()].copy()
    validate_reference_columns(reference.columns)

    return reference


def _value_counts(series: Any) -> dict[str, int]:
    counts = series.value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _stats_payload(
    *,
    params: DataPipelineParams,
    fallback_used: bool,
    coordinate_columns_present: bool,
    candidate_rows: int,
    manhattan_rows: int,
    processed_frame: Any,
    reference_frame: Any,
    normalizer: NormalizerArtifact,
    date_ranges: dict[str, Any],
) -> dict[str, Any]:
    split_counts = {split: int((processed_frame["split"] == split).sum()) for split in VALID_SPLITS}

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": params.source,
        "year": params.year,
        "month": params.month,
        "borough": params.borough,
        "weekdays_only": params.weekdays_only,
        "fallback_used": fallback_used,
        "coordinate_columns_present": coordinate_columns_present,
        "rows": {
            "after_quality_filters": candidate_rows,
            "after_manhattan_filter": manhattan_rows,
            "processed": len(processed_frame),
            "reference": len(reference_frame),
        },
        "split_counts": split_counts,
        "hour_counts": _value_counts(processed_frame["dropoff_hour"]),
        "reference_hour_counts": _value_counts(reference_frame["dropoff_hour"]),
        "date_ranges": date_ranges,
        "projected_crs": params.projected_crs,
        "geographic_crs": GEOGRAPHIC_CRS,
        "h3_resolution": H3_RESOLUTION,
        "normalizer": normalizer.model_dump(mode="json"),
        "processed_columns": ordered_processed_columns(),
        "reference_columns": ordered_reference_columns(),
    }


def _frame_len(frame: Any) -> int:
    height = getattr(frame, "height", None)
    if height is not None:
        return int(height)

    return len(frame)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run(
    params_file: Annotated[
        Path,
        typer.Option(
            "--params-file",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to params.yaml.",
        ),
    ] = Path("params.yaml"),
    raw_path: Annotated[
        Path,
        typer.Option(
            "--raw-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Raw TLC trip parquet path.",
        ),
    ] = Path("data/raw/tlc_tripdata.parquet"),
    zones_zip: Annotated[
        Path,
        typer.Option(
            "--zones-zip",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Taxi zones zip path.",
        ),
    ] = Path("data/external/taxi_zones.zip"),
    out_path: Annotated[
        Path,
        typer.Option("--out-path", dir_okay=False, help="Processed parquet output path."),
    ] = Path("data/processed/taxi_points.parquet"),
    normalizer_path: Annotated[
        Path,
        typer.Option(
            "--normalizer-path",
            dir_okay=False,
            help="Output normalizer.json path.",
        ),
    ] = Path("models/production/normalizer.json"),
    reference_path: Annotated[
        Path,
        typer.Option(
            "--reference-path",
            dir_okay=False,
            help="Output held-out reference points parquet path.",
        ),
    ] = Path("models/production/reference_points.parquet"),
    stats_path: Annotated[
        Path,
        typer.Option(
            "--stats-path",
            dir_okay=False,
            help="Output data stats JSON path.",
        ),
    ] = Path("reports/data_stats.json"),
    allow_zone_sampling_fallback: Annotated[
        bool,
        typer.Option(
            "--allow-zone-sampling-fallback",
            help=(
                "Allow synthetic sampling inside TLC drop-off zones if raw coordinate "
                "columns are missing. Do not use for the main portfolio result."
            ),
        ),
    ] = False,
) -> None:
    params = load_data_params(params_file)

    console.print("[bold]FlowTaxi taxi preprocessing[/bold]")

    raw_columns = _raw_normalized_columns(raw_path)
    effective_fallback = allow_zone_sampling_fallback or params.allow_zone_sampling_fallback

    assert_coordinate_columns(
        raw_columns,
        allow_zone_sampling_fallback=effective_fallback,
    )

    coordinate_columns_present = not missing_coordinate_columns(raw_columns)
    fallback_used = not coordinate_columns_present

    zones = _load_manhattan_zones(zones_zip, params.borough)

    if coordinate_columns_present:
        candidate_frame = _read_coordinate_candidates(raw_path, params)
        candidate_rows = _frame_len(candidate_frame)
        console.print(f"Rows after coordinate quality filters: {candidate_rows:,}")

        manhattan_frame = _spatial_join_to_zones(candidate_frame, zones)

    else:
        console.print(
            "[yellow]Coordinate columns are missing; using zone-sampling fallback.[/yellow]"
        )
        candidate_frame = _read_zone_fallback_candidates(raw_path, params)
        candidate_rows = _frame_len(candidate_frame)
        console.print(f"Rows after zone-id quality filters: {candidate_rows:,}")

        manhattan_frame = _filter_to_manhattan_zone_ids(candidate_frame, zones)

    manhattan_rows = len(manhattan_frame)
    console.print(f"Rows after Manhattan filtering: {manhattan_rows:,}")

    split_frame, date_ranges = _assign_temporal_split(manhattan_frame)
    limited_frame = _limit_split_counts(split_frame, params)

    if fallback_used:
        limited_frame = _sample_points_inside_zones(limited_frame, zones, params.seed)

    projected_frame = _add_projected_coordinates(limited_frame, params.projected_crs)
    normalized_frame, normalizer = _fit_and_apply_normalizer(projected_frame, params)
    h3_frame = _add_h3_cells(normalized_frame)
    processed_frame = _finalize_processed_frame(h3_frame)
    reference_frame = _build_reference_frame(processed_frame, params)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalizer_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)

    processed_frame.to_parquet(out_path, index=False)
    normalizer_path.write_text(normalizer.model_dump_json(indent=2) + "\n")
    reference_frame.to_parquet(reference_path, index=False)

    stats = _stats_payload(
        params=params,
        fallback_used=fallback_used,
        coordinate_columns_present=coordinate_columns_present,
        candidate_rows=candidate_rows,
        manhattan_rows=manhattan_rows,
        processed_frame=processed_frame,
        reference_frame=reference_frame,
        normalizer=normalizer,
        date_ranges=date_ranges,
    )
    _write_json(stats_path, stats)

    console.print("[green]Preprocessing complete.[/green]")
    console.print(f"Processed points: {out_path}")
    console.print(f"Normalizer:       {normalizer_path}")
    console.print(f"Reference points: {reference_path}")
    console.print(f"Data stats:       {stats_path}")


def main() -> None:
    typer.run(run)


if __name__ == "__main__":
    main()
