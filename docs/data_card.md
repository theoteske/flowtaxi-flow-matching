# FlowTaxi Data Card — NYC TLC Yellow Taxi Drop-Off Demand

## 1. Dataset Overview

| Field | Value |
| :--- | :--- |
| **Dataset Name** | NYC TLC Yellow Taxi Trip Records (Coordinate Era) |
| **Source Provider** | New York City Taxi and Limousine Commission (TLC) |
| **Primary Data URL** | `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2010-01.parquet` |
| **Geospatial Boundaries URL**| `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip` |
| **Temporal Coverage** | January 1, 2010 – January 31, 2010 (Weekday Records) |
| **Target Region** | Manhattan Borough, New York City |
| **Geographic CRS** | `EPSG:4326` (WGS 84 Longitude / Latitude) |
| **Projected CRS** | `EPSG:32618` (UTM Zone 18N) |
| **DVC Data Versioning** | Tracked via `dvc.yaml` (`data/processed/taxi_points.parquet`) |

---

## 2. Rationale for Dataset Selection

FlowTaxi specifically uses **January 2010 TLC yellow taxi records** rather than modern trip files.

Historical 2010 records contain raw coordinate GPS columns (`dropoff_longitude`, `dropoff_latitude`). Modern TLC trip records (2016–present) report coarse location IDs (`DOLocationID`) instead of precise GPS points. Utilizing genuine coordinate-level data enables FlowTaxi to learn fine-grained spatial probability densities over continuous Manhattan geometry rather than uniform sampling within coarse polygon boundaries.

---

## 3. Data Pipeline & Preprocessing

The preprocessing pipeline (`src/flowtaxi/data/preprocess_taxi.py`) executes the following operations:

1. **Schema Validation**: Asserts that raw GPS coordinate columns (`dropoff_longitude`, `dropoff_latitude`) exist. Fails loudly if missing unless an explicit fallback flag is set.
2. **Quality & Coordinate Range Filtering**:
   - Longitude bounds: $[-74.05, -73.70]$
   - Latitude bounds: $[40.55, 40.90]$
   - Excludes non-finite coordinates or trips originating outside NYC bounds.
3. **Temporal Filtering**: Filters for weekday drop-offs (`weekdays_only=true`) and extracts the clock hour $h \in \{0, \dots, 23\}$.
4. **Manhattan Geospatial Spatial Join**: Performs a point-in-polygon spatial join against the official NYC TLC Taxi Zone shapefile to retain only points physically within the Manhattan borough boundary.
5. **UTM Projection**: Converts geographic WGS84 coordinates $(\text{lon}, \text{lat})$ to UTM Zone 18N projected meters $(x_{\text{proj}}, y_{\text{proj}})$ via `pyproj`.
6. **Train-Only Normalizer Fitting**: Fits standard score normalizer statistics ($\mu, \sigma$) using **training set records only** to prevent data leakage.
7. **Spatial Indexing**: Assigns H3 spatial hex index (resolution 9) for distributional evaluation metrics.

### Dataset Volume Statistics

| Processing Stage | Record Count |
| :--- | :---: |
| **Raw Input Records** | 14,863,688 |
| **After Quality & Bounding Box Filters** | 9,773,463 |
| **After Manhattan Polygon Filter** | 8,887,597 |
| **Sampled Processed Dataset** | **600,000** |

---

## 4. Dataset Splitting Strategy

To ensure zero temporal data leakage, records are split by drop-off date:

| Split | Date Range | Date Count | Sample Count | Percentage |
| :--- | :--- | :---: | :---: | :---: |
| **Train** | Jan 1, 2010 – Jan 21, 2010 | 15 days | 500,000 | 70% |
| **Validation** | Jan 22, 2010 – Jan 26, 2010 | 3 days | 50,000 | 15% |
| **Test** | Jan 27, 2010 – Feb 1, 2010 | 4 days | 50,000 | 15% |

---

## 5. Coordinate Normalizer Parameters

Computed strictly on the 500,000 training points:

$$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}_{\text{proj}} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$

| Axis | Mean ($\boldsymbol{\mu}$) [meters] | Standard Deviation ($\boldsymbol{\sigma}$) [meters] |
| :--- | :---: | :---: |
| **$X_{\text{proj}}$ (Eastings)** | `586,082.89` | `1,393.56` |
| **$Y_{\text{proj}}$ (Northings)** | `4,512,159.30` | `2,575.60` |

---

## 6. Known Limitations & Intended Scope

1. **Historical Data Era**: Data reflects 2010 urban taxi patterns prior to the widespread adoption of ride-hailing services (Uber, Lyft, Via).
2. **Exclusion of Ride-Hail & Other Modes**: Contains yellow medallion taxi drop-offs only; excludes green taxis, micro-mobility, subways, and private passenger vehicles.
3. **Density vs. Volume**: The dataset models conditional spatial drop-off probability density; it does not measure total city-wide passenger volume fluctuations across seasons.
4. **GPS Noise**: Public raw GPS coordinates contain inherent hardware measurement noise and urban canyon satellite multipath distortion.

---

## 7. Portfolio Usage Disclaimer

> **This model estimates the spatial distribution of Manhattan yellow taxi drop-offs conditional on weekday hour. It is not a complete model of all urban mobility demand and should not be used for operational dispatch decisions without additional validation.**
