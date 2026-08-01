# FlowTaxi — Conditional Flow Matching for NYC Taxi Demand

Build **FlowTaxi** as a recruiter-facing, production-grade ML engineering project:

> **FlowTaxi** trains a conditional continuous-time flow matching model that transports Gaussian noise into Manhattan yellow taxi drop-off locations, conditioned on weekday clock hour.
> Recruiters use a polished Streamlit app to choose a target hour, generate a full neural ODE trajectory once, and move a client-side \(t \in [0,1]\) slider to watch particles flow into realistic NYC taxi demand hotspots.
> Technical reviewers see real public data ingestion, geospatial preprocessing, PyTorch training, distributional evaluation, FastAPI serving, strict Pydantic validation, DVC versioning, W&B tracking, Docker, tests, CI/CD, and Cloud Run deployment.

This project is much stronger than a toy 2D generative demo because it demonstrates:

- coordinate-level public data engineering,
- geospatial validation,
- conditional generative modeling,
- production inference serving,
- reproducible ML pipelines,
- real deployment,
- recruiter-friendly UX.

---

## 1. Final Product Specification

The shipped app should include:

- **Target weekday hour selector**: choose hour `0–23`.
- **Flow-time slider**: choose generative ODE time \(t \in [0,1]\).
- **Generated vs actual toggle**: compare generated samples against held-out test drop-offs.
- **Solver controls**: Euler, midpoint, RK4.
- **Quality preset**:
  - Fast: midpoint, 48 steps.
  - High quality: RK4, 64 steps.
- **Performance panel**:
  - latency,
  - samples,
  - steps,
  - solver,
  - model SHA.
- **Technical expander**:
  - architecture,
  - DVC,
  - W&B,
  - model card,
  - data card.
- **Live links**:
  - Streamlit demo,
  - FastAPI docs,
  - W&B report,
  - GitHub repo.

Important UX rule:

> The backend generates the full trajectory once.
> The \(t\)-slider only selects a returned frame client-side and must not repeatedly call the backend.

---

## 2. Final Repository Structure

Use a clean monorepo with a real Python package under `src/`, separate API/UI services, MLOps directories, tests, and deployment assets.

```text
flowtaxi-flow-matching/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── deploy.yml
├── apps/
│   ├── __init__.py
│   └── streamlit_app/
│       ├── __init__.py
│       └── app.py
├── configs/
│   └── wandb_sweep.yaml
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── external/
│   │   └── .gitkeep
│   ├── interim/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
├── docker/
│   ├── api.Dockerfile
│   └── streamlit.Dockerfile
├── docs/
│   ├── architecture.md
│   ├── data_card.md
│   ├── model_card.md
│   └── assets/
│       └── demo.gif
├── models/
│   └── production/
│       ├── .gitkeep
│       ├── model.safetensors          # DVC-tracked, not Git-tracked
│       ├── metadata.json              # DVC-tracked, not Git-tracked
│       ├── normalizer.json            # DVC-tracked, not Git-tracked
│       └── reference_points.parquet   # DVC-tracked, not Git-tracked
├── reports/
│   ├── figures/
│   ├── data_stats.json
│   ├── metrics.json
│   └── training_history.csv
├── scripts/
│   ├── benchmark_api.py
│   └── make_demo_gif.py
├── services/
│   ├── __init__.py
│   └── api/
│       ├── __init__.py
│       ├── main.py
│       └── routes.py
├── src/
│   └── flowtaxi/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── logging.py
│       │   └── seed.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py
│       │   ├── preprocess_taxi.py
│       │   └── schema.py
│       ├── ml/
│       │   ├── __init__.py
│       │   ├── conditioning.py
│       │   ├── dataset.py
│       │   ├── ema.py
│       │   ├── evaluate.py
│       │   ├── metrics.py
│       │   ├── network.py
│       │   ├── ode_solver.py
│       │   ├── sampling.py
│       │   ├── train.py
│       │   └── vector_field.py
│       └── serving/
│           ├── __init__.py
│           ├── coordinates.py
│           ├── model_registry.py
│           ├── normalizer.py
│           └── schemas.py
├── tests/
│   ├── fixtures/
│   ├── conftest.py
│   ├── test_api_contract.py
│   ├── test_conditioning.py
│   ├── test_network.py
│   ├── test_normalizer.py
│   ├── test_ode_solver.py
│   └── test_schemas.py
├── .dockerignore
├── .dvcignore
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── docker-compose.yml
├── dvc.yaml
├── Makefile
├── params.yaml
├── pyproject.toml
├── README.md
└── uv.lock
```

Critical architecture rule:

> `src/flowtaxi/ml/` must contain **zero FastAPI imports** and **zero Streamlit imports**.
> The ML layer should be pure PyTorch, NumPy, and evaluation utilities. Serving wraps the ML layer.

---

## 3. Project Bootstrap

Use `uv` for fast Python dependency management.

```bash
mkdir flowtaxi-flow-matching
cd flowtaxi-flow-matching

git init

uv init --package --python 3.11
uv python install 3.11
uv venv --python 3.11

source .venv/bin/activate
```

Create the skeleton:

```bash
mkdir -p \
  .github/workflows \
  apps/streamlit_app \
  configs \
  data/raw data/external data/interim data/processed \
  docker \
  docs/assets \
  models/production \
  reports/figures \
  scripts \
  services/api \
  src/flowtaxi/{core,data,ml,serving} \
  tests/fixtures

touch \
  apps/__init__.py \
  apps/streamlit_app/__init__.py \
  services/__init__.py \
  services/api/__init__.py \
  src/flowtaxi/__init__.py \
  src/flowtaxi/core/__init__.py \
  src/flowtaxi/data/__init__.py \
  src/flowtaxi/ml/__init__.py \
  src/flowtaxi/serving/__init__.py \
  data/raw/.gitkeep \
  data/external/.gitkeep \
  data/interim/.gitkeep \
  data/processed/.gitkeep \
  models/production/.gitkeep
```

---

## 4. Dependency Management

Create `pyproject.toml`.

The base package stays lightweight. Heavy dependencies are isolated into extras so the Streamlit image does not install geospatial training libraries, and the API image only installs serving dependencies.

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "flowtaxi"
version = "0.1.0"
description = "Production-grade conditional flow matching model for NYC taxi drop-off generation."
readme = "README.md"
requires-python = ">=3.11,<3.12"
dependencies = [
    "numpy>=1.26",
    "pydantic>=2.7",
    "safetensors>=0.4",
    "typer>=0.12",
    "rich>=13.7",
]

[project.optional-dependencies]
api = [
    "torch>=2.4",
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "pydantic-settings>=2.3",
    "orjson>=3.10",
    "prometheus-fastapi-instrumentator>=7.0",
    "pyproj>=3.6",
    "pyarrow>=16",
]

frontend = [
    "streamlit>=1.38",
    "plotly>=5.23",
    "pandas>=2.2",
    "httpx>=0.27",
]

train = [
    "torch>=2.4",
    "wandb>=0.17",
    "dvc[gcs]>=3.50",
    "polars>=1.5",
    "pyarrow>=16",
    "geopandas>=1.0",
    "shapely>=2.0",
    "pyproj>=3.6",
    "pyogrio>=0.9",
    "pandera>=0.20",
    "scikit-learn>=1.5",
    "scipy>=1.14",
    "h3>=4.1",
    "matplotlib>=3.9",
    "tqdm>=4.66",
    "omegaconf>=2.3",
    "httpx>=0.27",
]

ops = [
    "dvc[gcs]>=3.50",
]

dev = [
    "pytest>=8.2",
    "pytest-cov>=5.0",
    "hypothesis>=6.100",
    "ruff>=0.6",
    "mypy>=1.10",
    "pre-commit>=3.7",
    "respx>=0.21",
    "httpx>=0.27",
    "asgi-lifespan>=2.1",
    "pip-audit>=2.7",
    "types-requests",
]

[project.scripts]
flowtaxi-download = "flowtaxi.data.download:main"
flowtaxi-preprocess = "flowtaxi.data.preprocess_taxi:main"
flowtaxi-train = "flowtaxi.ml.train:main"
flowtaxi-evaluate = "flowtaxi.ml.evaluate:main"

[tool.hatch.build.targets.wheel]
packages = ["src/flowtaxi"]

[tool.ruff]
line-length = 100
target-version = "py311"
src = ["src", "services", "apps", "tests", "scripts"]

[tool.ruff.lint]
select = [
    "E", "F", "I", "B", "UP", "C4", "SIM", "RUF", "ARG", "PTH"
]
ignore = ["E501"]

[tool.mypy]
python_version = "3.11"
strict = true
mypy_path = ["src"]
exclude = ["apps/streamlit_app"]

[[tool.mypy.overrides]]
module = [
    "geopandas.*",
    "shapely.*",
    "pyogrio.*",
    "pyproj.*",
    "plotly.*",
    "streamlit.*",
    "wandb.*",
    "h3.*",
    "scipy.*",
    "pyarrow.*",
]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --cov=src --cov=services --cov-report=term-missing"
```

Install all local development dependencies:

```bash
uv sync --all-extras
uv lock
```

---

## 5. Environment Variables

Create `.env.example`.

```bash
FLOWTAXI_APP_ENV=local
FLOWTAXI_API_PORT=8080
FLOWTAXI_MODEL_DIR=models/production
FLOWTAXI_ALLOWED_ORIGINS=["http://localhost:8501"]
FLOWTAXI_TORCH_NUM_THREADS=2

FLOWTAXI_API_URL=http://localhost:8080

WANDB_PROJECT=flowtaxi-flow-matching
WANDB_ENTITY=your-wandb-username
WANDB_MODE=online
```

Then:

```bash
cp .env.example .env
```

Never commit `.env`.

---

## 6. Git Hygiene and Pre-commit

Create `.gitignore`.

```gitignore
.env
.venv/
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/

# DVC-managed artifacts
/data/raw/*
!/data/raw/.gitkeep
/data/external/*
!/data/external/.gitkeep
/data/interim/*
!/data/interim/.gitkeep
/data/processed/*
!/data/processed/.gitkeep
/models/production/*
!/models/production/.gitkeep

# Local reports
reports/**/*.html

# Notebooks should be cleaned before commit
.ipynb_checkpoints/
```

Create `.pre-commit-config.yaml`.

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.6.0
    hooks:
      - id: check-added-large-files
        args: ["--maxkb=5120"]
      - id: check-yaml
      - id: check-toml
      - id: end-of-file-fixer
      - id: trailing-whitespace
      - id: detect-private-key

  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9
    hooks:
      - id: ruff
        args: ["--fix"]
      - id: ruff-format

  - repo: https://github.com/gitleaks/gitleaks
    rev: v8.18.4
    hooks:
      - id: gitleaks

  - repo: https://github.com/iterative/dvc
    rev: 3.53.0
    hooks:
      - id: dvc-pre-commit
        stages: [pre-commit]
      - id: dvc-pre-push
        stages: [pre-push]
      - id: dvc-post-checkout
        stages: [post-checkout]

  - repo: local
    hooks:
      - id: mypy
        name: mypy
        entry: uv run mypy src services tests
        language: system
        pass_filenames: false
```

Install hooks:

```bash
uv run pre-commit install
uv run pre-commit install --hook-type pre-push
uv run pre-commit install --hook-type post-checkout

uv run pre-commit run --all-files
```

This gives you a strong engineering signal: no secrets, no large files, consistent formatting, linting, type checking, and DVC safety checks.

---

## 7. Makefile

Create `Makefile`.

```makefile
SHELL := /bin/bash

.PHONY: setup lint type test quality dvc-repro dvc-push train evaluate api ui benchmark docker-up docker-down

setup:
	uv sync --all-extras
	uv run pre-commit install
	uv run pre-commit install --hook-type pre-push
	uv run pre-commit install --hook-type post-checkout

format:
	uv run ruff check --fix src services apps tests scripts
	uv run ruff format src services apps tests scripts

lint:
	uv run ruff check src services apps tests scripts
	uv run ruff format --check src services apps tests scripts

type:
	uv run mypy src services tests

test:
	uv run pytest

quality: lint type test

dvc-repro:
	uv run dvc repro

dvc-push:
	uv run dvc push

train:
	uv run flowtaxi-train --params-file params.yaml

evaluate:
	uv run flowtaxi-evaluate --params-file params.yaml

api:
	uv run uvicorn services.api.main:app --host 0.0.0.0 --port 8080 --reload

ui:
	uv run streamlit run apps/streamlit_app/app.py

benchmark:
	uv run python scripts/benchmark_api.py --api-url $${FLOWTAXI_API_URL:-http://localhost:8080}

docker-up:
	docker compose up --build

docker-down:
	docker compose down
```

---

## 8. Dataset Choice

Use historical coordinate-level NYC TLC yellow taxi data, not modern zone-ID-only data.

Recommended primary source:

```text
https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2010-01.parquet
```

Also use the taxi zone shapefile:

```text
https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
```

Why 2010?

- Coordinate-era TLC records contain actual drop-off longitude/latitude.
- Modern TLC files generally contain `DOLocationID`, not raw GPS coordinates.
- Uniformly sampling points inside polygons would weaken the claim that the model learned real spatial demand.

Important preprocessing rule:

> The pipeline should assert that the raw trip file contains real coordinate columns such as `dropoff_longitude` and `dropoff_latitude`.
> If not, fail loudly unless an explicit `--allow-zone-sampling-fallback` flag is enabled.

The fallback can exist for robustness, but the portfolio project should use coordinate-level data as the main result.

---

## 9. `params.yaml`

Create `params.yaml`.

```yaml
data:
  source: tlc_yellow_gps
  year: 2010
  month: 1
  trip_url: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2010-01.parquet
  zones_url: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip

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

model:
  data_dim: 2
  condition:
    enabled: true
    type: hour
    condition_dim: 2
    hour_emb_dim: 32

  time_emb_dim: 128
  spatial_fourier_features: 16
  spatial_fourier_scale: 4.0
  hidden_dim: 256
  num_residual_blocks: 4

train:
  epochs: 200
  batch_size: 4096
  lr: 0.0003
  weight_decay: 0.0001
  grad_clip_norm: 1.0
  ema_decay: 0.999
  val_every: 5
  num_workers: 2
  compile: false
  hour_balanced_batches: true

sample:
  default_solver: midpoint
  default_steps: 48
  high_quality_solver: rk4
  high_quality_steps: 64
  n_eval_samples_per_hour: 10000

eval:
  h3_resolution: 9
  sliced_wasserstein_projections: 256
  eval_hours: [0, 8, 12, 18, 23]
```

Default demo hour `18` gives a strong rush-hour visualization while still demonstrating conditional modeling for all weekday hours.

---

## 10. DVC Data and Model Versioning

Initialize DVC:

```bash
uv run dvc init
uv run dvc config core.autostage true
```

For local development:

```bash
mkdir -p ../flowtaxi-dvc-store
uv run dvc remote add -d localremote ../flowtaxi-dvc-store
```

For the production portfolio version, use GCS:

```bash
gcloud storage buckets create gs://YOUR_PROJECT_ID-flowtaxi-dvc --location=US

uv run dvc remote add -d gcsremote gs://YOUR_PROJECT_ID-flowtaxi-dvc
```

Commit the DVC setup:

```bash
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

---

## 11. DVC Pipeline

Create `dvc.yaml`.

```yaml
stages:
  download:
    cmd: >
      uv run flowtaxi-download
      --params-file params.yaml
      --raw-dir data/raw
      --external-dir data/external
    params:
      - data.year
      - data.month
      - data.trip_url
      - data.zones_url
    outs:
      - data/raw/tlc_tripdata.parquet
      - data/external/taxi_zones.zip

  preprocess:
    cmd: >
      uv run flowtaxi-preprocess
      --params-file params.yaml
      --raw-path data/raw/tlc_tripdata.parquet
      --zones-zip data/external/taxi_zones.zip
      --out-path data/processed/taxi_points.parquet
      --normalizer-path models/production/normalizer.json
      --reference-path models/production/reference_points.parquet
      --stats-path reports/data_stats.json
    deps:
      - data/raw/tlc_tripdata.parquet
      - data/external/taxi_zones.zip
      - src/flowtaxi/data/preprocess_taxi.py
      - src/flowtaxi/data/schema.py
    params:
      - data
    outs:
      - data/processed/taxi_points.parquet
      - models/production/normalizer.json
      - models/production/reference_points.parquet
    metrics:
      - reports/data_stats.json:
          cache: false

  train:
    cmd: >
      uv run flowtaxi-train
      --params-file params.yaml
      --data-path data/processed/taxi_points.parquet
      --model-dir models/production
      --history-path reports/training_history.csv
    deps:
      - data/processed/taxi_points.parquet
      - models/production/normalizer.json
      - src/flowtaxi/ml
    params:
      - model
      - train
    outs:
      - models/production/model.safetensors
      - models/production/metadata.json
    plots:
      - reports/training_history.csv:
          x: step
          y:
            - train_loss
            - val_loss

  evaluate:
    cmd: >
      uv run flowtaxi-evaluate
      --params-file params.yaml
      --data-path data/processed/taxi_points.parquet
      --model-dir models/production
      --metrics-path reports/metrics.json
      --figures-dir reports/figures
    deps:
      - data/processed/taxi_points.parquet
      - models/production/model.safetensors
      - models/production/metadata.json
      - models/production/normalizer.json
      - src/flowtaxi/ml/evaluate.py
      - src/flowtaxi/ml/metrics.py
    params:
      - sample
      - eval
    metrics:
      - reports/metrics.json:
          cache: false
    outs:
      - reports/figures
```

Run the full pipeline:

```bash
uv run dvc repro
uv run dvc metrics show
uv run dvc push

git add dvc.yaml dvc.lock params.yaml reports/data_stats.json reports/metrics.json
git commit -m "Add reproducible FlowTaxi DVC pipeline"
```

---

## 12. Data Preprocessing Pipeline

`src/flowtaxi/data/preprocess_taxi.py` should perform the following steps.

### Required preprocessing steps

1. Download or read the TLC trip file.
2. Normalize column names to lowercase.
3. Assert coordinate columns exist:
   - `dropoff_longitude`
   - `dropoff_latitude`
4. Apply quality filters:
   - valid longitude/latitude,
   - inside coarse NYC bounding box,
   - positive trip distance,
   - plausible trip duration,
   - weekday only if configured.
5. Parse drop-off timestamp.
6. Create:
   - `dropoff_date`,
   - `dropoff_hour`.
7. Load the taxi zone shapefile.
8. Spatially join drop-off points to taxi zones.
9. Keep Manhattan zones only.
10. Split temporally by sorted drop-off dates:
    - first 70% train,
    - next 15% validation,
    - final 15% test.
11. Project coordinates to `EPSG:32618`.
12. Compute train-only mean and standard deviation.
13. Normalize projected coordinates.
14. Compute H3 cells for hotspot evaluation.
15. Save processed data.
16. Save `normalizer.json`.
17. Save a small held-out test reference artifact for the UI.

### Processed schema

```text
data/processed/taxi_points.parquet
```

| Column | Meaning |
|---|---|
| `x_norm` | normalized projected x |
| `y_norm` | normalized projected y |
| `x_proj` | projected x in EPSG:32618 |
| `y_proj` | projected y in EPSG:32618 |
| `lon` | WGS84 longitude |
| `lat` | WGS84 latitude |
| `dropoff_hour` | integer hour, `0–23` |
| `zone_id` | TLC taxi zone ID |
| `h3_r9` | H3 cell at resolution 9 |
| `split` | `train`, `val`, or `test` |

### Normalizer artifact

```json
{
  "projected_crs": "EPSG:32618",
  "geographic_crs": "EPSG:4326",
  "mean": [585000.0, 4511000.0],
  "std": [4200.0, 6200.0],
  "bounds_lonlat": {
    "min_lon": -74.05,
    "max_lon": -73.70,
    "min_lat": 40.55,
    "max_lat": 40.90
  }
}
```

### Reference artifact

```text
models/production/reference_points.parquet
```

This should contain at most `reference_points_per_hour` held-out test points per hour:

| Column | Meaning |
|---|---|
| `lon` | WGS84 longitude |
| `lat` | WGS84 latitude |
| `dropoff_hour` | integer hour |
| `zone_id` | TLC zone |
| `h3_r9` | H3 cell |

The UI uses this artifact for generated-vs-actual overlays.

---

## 13. Conditional Flow Matching Objective

The model learns a vector field conditioned on weekday hour.

Let:

- \(x_1 \in \mathbb{R}^2\) be a normalized taxi drop-off coordinate,
- \(c\) be the conditioning variable, here cyclic hour encoding,
- \(x_0 \sim \mathcal{N}(0,I)\),
- \(t \sim \mathrm{Uniform}(0,1)\).

Define the linear path:

\[
x_t = (1-t)x_0 + t x_1.
\]

The target velocity is:

\[
u_t = \frac{d x_t}{dt} = x_1 - x_0.
\]

Train the model \(v_\theta(x_t,t,c)\) with:

\[
\mathcal{L}(\theta)
=
\mathbb{E}_{x_0,x_1,t,c}
\left[
\left\|
v_\theta(x_t,t,c) - (x_1 - x_0)
\right\|_2^2
\right].
\]

At inference, fix a target hour \(c\), sample \(x_0 \sim \mathcal{N}(0,I)\), and solve:

\[
\frac{dx_t}{dt} = v_\theta(x_t,t,c)
\]

from \(t=0\) to \(t=1\).

---

## 14. Hour Conditioning

Create `src/flowtaxi/ml/conditioning.py`.

Use cyclic encoding so hour `23` and hour `0` are close.

```python
from __future__ import annotations

import math

import torch


def encode_hour(
    hour: int | torch.Tensor,
    *,
    n: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode hour-of-day as cyclic sin/cos features.

    Returns a tensor with shape (batch, 2).
    """
    h = torch.as_tensor(hour, device=device, dtype=dtype)

    if h.ndim == 0:
        if n is None:
            h = h.reshape(1)
        else:
            h = h.repeat(n)

    if h.ndim != 1:
        raise ValueError(f"Expected scalar or 1D hour tensor, got shape {tuple(h.shape)}")

    if torch.any((h < 0) | (h > 23)):
        raise ValueError("Hour values must be in [0, 23].")

    angle = 2.0 * math.pi * h / 24.0
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
```

---

## 15. Conditional Vector Field Network

Create `src/flowtaxi/ml/network.py`.

Use:

- sinusoidal time embeddings,
- cyclic hour conditioning,
- optional spatial Fourier features,
- residual MLP blocks,
- FiLM-style conditioning.

```python
from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError("Time embedding dimension must be at least 2.")

        self.dim = dim
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, dtype=torch.float32)
            / max(half_dim - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 2 or t.shape[1] != 1:
            raise ValueError(f"Expected t shape (batch, 1), got {tuple(t.shape)}")

        args = 1000.0 * t * self.freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

        return emb


class FourierFeatures(nn.Module):
    def __init__(self, data_dim: int, num_features: int, scale: float) -> None:
        super().__init__()
        self.num_features = num_features

        if num_features > 0:
            matrix = torch.randn(data_dim, num_features) * scale
            self.register_buffer("matrix", matrix, persistent=True)
        else:
            self.register_buffer("matrix", torch.empty(data_dim, 0), persistent=False)

    @property
    def out_dim(self) -> int:
        return 2 * self.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_features == 0:
            return x.new_empty((x.shape[0], 0))

        projected = 2.0 * math.pi * x @ self.matrix
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class FiLMResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(cond_dim, 2 * hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond_emb).chunk(2, dim=-1)
        y = self.norm(h)
        y = y * (1.0 + scale) + shift
        y = self.net(y)
        return h + y / math.sqrt(2.0)


class ConditionalVectorFieldMLP(nn.Module):
    def __init__(
        self,
        data_dim: int = 2,
        condition_dim: int = 2,
        hour_emb_dim: int = 32,
        time_emb_dim: int = 128,
        spatial_fourier_features: int = 16,
        spatial_fourier_scale: float = 4.0,
        hidden_dim: int = 256,
        num_residual_blocks: int = 4,
    ) -> None:
        super().__init__()

        self.data_dim = data_dim
        self.condition_dim = condition_dim

        self.time_embedding = SinusoidalTimeEmbedding(time_emb_dim)

        self.condition_embedding = nn.Sequential(
            nn.Linear(condition_dim, hour_emb_dim),
            nn.SiLU(),
            nn.Linear(hour_emb_dim, hour_emb_dim),
        )

        self.fourier = FourierFeatures(
            data_dim=data_dim,
            num_features=spatial_fourier_features,
            scale=spatial_fourier_scale,
        )

        input_dim = data_dim + self.fourier.out_dim + time_emb_dim + hour_emb_dim

        self.input = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )

        self.blocks = nn.ModuleList(
            [
                FiLMResidualBlock(hidden_dim=hidden_dim, cond_dim=hour_emb_dim)
                for _ in range(num_residual_blocks)
            ]
        )

        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.data_dim:
            raise ValueError(f"Expected x shape (batch, {self.data_dim}), got {tuple(x.shape)}")

        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"Expected condition shape (batch, {self.condition_dim}), "
                f"got {tuple(condition.shape)}"
            )

        if x.shape[0] != t.shape[0] or x.shape[0] != condition.shape[0]:
            raise ValueError("x, t, and condition must have the same batch size.")

        t_emb = self.time_embedding(t)
        cond_emb = self.condition_embedding(condition)
        x_fourier = self.fourier(x)

        h = self.input(torch.cat([x, x_fourier, t_emb, cond_emb], dim=-1))

        for block in self.blocks:
            h = block(h, cond_emb)

        return self.output(h)
```

---

## 16. Neural ODE Solver

Create `src/flowtaxi/ml/ode_solver.py`.

Support Euler, midpoint, and RK4.

```python
from __future__ import annotations

from enum import StrEnum

import torch
from torch import nn


class SolverName(StrEnum):
    EULER = "euler"
    MIDPOINT = "midpoint"
    RK4 = "rk4"


def _time_tensor(x: torch.Tensor, t_value: float) -> torch.Tensor:
    return torch.full(
        (x.shape[0], 1),
        fill_value=t_value,
        dtype=x.dtype,
        device=x.device,
    )


def _euler_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
) -> torch.Tensor:
    return x + dt * model(x, _time_tensor(x, t), condition)


def _midpoint_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
) -> torch.Tensor:
    k1 = model(x, _time_tensor(x, t), condition)
    x_mid = x + 0.5 * dt * k1
    k2 = model(x_mid, _time_tensor(x, t + 0.5 * dt), condition)
    return x + dt * k2


def _rk4_step(
    model: nn.Module,
    x: torch.Tensor,
    t: float,
    dt: float,
    condition: torch.Tensor,
) -> torch.Tensor:
    k1 = model(x, _time_tensor(x, t), condition)
    k2 = model(x + 0.5 * dt * k1, _time_tensor(x, t + 0.5 * dt), condition)
    k3 = model(x + 0.5 * dt * k2, _time_tensor(x, t + 0.5 * dt), condition)
    k4 = model(x + dt * k3, _time_tensor(x, t + dt), condition)

    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@torch.inference_mode()
def solve_flow_ode(
    model: nn.Module,
    *,
    n_samples: int,
    data_dim: int,
    condition: torch.Tensor,
    steps: int,
    solver: SolverName,
    device: torch.device,
    seed: int | None = None,
    trajectory_stride: int = 1,
) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if trajectory_stride <= 0:
        raise ValueError("trajectory_stride must be positive.")
    if condition.shape[0] != n_samples:
        raise ValueError("condition batch size must equal n_samples.")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    x = torch.randn(
        (n_samples, data_dim),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    condition = condition.to(device=device, dtype=x.dtype)

    dt = 1.0 / steps
    trajectory: list[torch.Tensor] = [x.detach().cpu()]

    for step in range(steps):
        t = step * dt

        if solver == SolverName.EULER:
            x = _euler_step(model, x, t, dt, condition)
        elif solver == SolverName.MIDPOINT:
            x = _midpoint_step(model, x, t, dt, condition)
        elif solver == SolverName.RK4:
            x = _rk4_step(model, x, t, dt, condition)
        else:
            raise ValueError(f"Unsupported solver: {solver}")

        current_step = step + 1
        if current_step % trajectory_stride == 0 or current_step == steps:
            trajectory.append(x.detach().cpu())

    return torch.stack(trajectory, dim=0)
```

Returned shape:

```text
(frames_returned, n_samples, 2)
```

---

## 17. Training Loop Requirements

`src/flowtaxi/ml/train.py` should include:

- deterministic seeding,
- temporal train/val split loading,
- hour-balanced batches,
- W&B logging,
- gradient norm logging,
- gradient clipping,
- EMA weights,
- validation loss,
- sample visualizations,
- `safetensors` export,
- metadata export.

Core training step:

```python
x_1 = batch["x"].to(device)
hours = batch["dropoff_hour"].to(device)

condition = encode_hour(hours, device=device)

x_0 = torch.randn_like(x_1)
t = torch.rand((x_1.shape[0], 1), device=device)

x_t = (1.0 - t) * x_0 + t * x_1
target_velocity = x_1 - x_0

predicted_velocity = model(x_t, t, condition)

loss = torch.nn.functional.mse_loss(predicted_velocity, target_velocity)
```

Use AdamW:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=params.train.lr,
    weight_decay=params.train.weight_decay,
)
```

Clip gradients:

```python
grad_norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=params.train.grad_clip_norm,
)
```

Log to W&B:

```python
wandb.log(
    {
        "train/loss": loss.item(),
        "train/grad_norm": float(grad_norm),
        "epoch": epoch,
        "step": global_step,
        "lr": optimizer.param_groups[0]["lr"],
    },
    step=global_step,
)
```

Save EMA weights using `safetensors`:

```python
from safetensors.torch import save_file

state_dict = {
    key: value.detach().cpu()
    for key, value in ema_model.state_dict().items()
}

save_file(state_dict, model_dir / "model.safetensors")
```

Do **not** serve a raw `.pt` pickle file in production. `safetensors` avoids arbitrary-code deserialization risks.

### Metadata artifact

Create `models/production/metadata.json`.

```json
{
  "model_type": "conditional_rectified_flow",
  "conditioned_on": ["weekday_hour"],
  "data_source": "NYC TLC Yellow Taxi 2010-01 coordinate-level records",
  "model_config": {
    "data_dim": 2,
    "condition_dim": 2,
    "hour_emb_dim": 32,
    "time_emb_dim": 128,
    "spatial_fourier_features": 16,
    "spatial_fourier_scale": 4.0,
    "hidden_dim": 256,
    "num_residual_blocks": 4
  },
  "normalizer_sha256": "...",
  "model_sha256": "...",
  "git_commit": "...",
  "params_sha256": "...",
  "wandb_run_url": "...",
  "training_finished_at": "2026-01-01T00:00:00Z"
}
```

---

## 18. W&B Experiment Tracking

Login locally:

```bash
uv run wandb login
```

Run training through DVC:

```bash
WANDB_PROJECT=flowtaxi-flow-matching uv run dvc repro train
```

Track:

- training loss,
- validation loss,
- gradient norms,
- learning rate,
- generated-vs-real plots by hour,
- final model metadata,
- sample trajectories,
- distributional metrics.

Create `configs/wandb_sweep.yaml`.

```yaml
method: bayes
metric:
  name: eval/test_swd_mean
  goal: minimize

parameters:
  train.lr:
    values: [0.001, 0.0003, 0.0001]
  model.hidden_dim:
    values: [128, 256, 512]
  model.num_residual_blocks:
    values: [3, 4, 6]
  train.batch_size:
    values: [2048, 4096]
  model.spatial_fourier_features:
    values: [0, 16, 32]
```

Run:

```bash
uv run wandb sweep configs/wandb_sweep.yaml
uv run wandb agent YOUR_ENTITY/flowtaxi-flow-matching/SWEEP_ID
```

Add the public W&B report link to the top of the README.

---

## 19. Evaluation Metrics

Do not publish only training loss. Add distributional evaluation against held-out test drop-offs.

For each evaluation hour, generate samples and compare against real test points from the same hour.

Recommended metrics:

| Metric | Purpose |
|---|---|
| Sliced Wasserstein Distance | Continuous spatial distribution similarity |
| H3 Jensen-Shannon divergence | Hotspot/cell-level distribution similarity |
| Top-k hotspot recall | Whether generated samples recover busiest demand cells |
| Generated-vs-actual maps | Visual sanity check |
| p50/p95 latency | Serving performance |

Example `reports/metrics.json`:

```json
{
  "test_swd_mean": 0.083,
  "test_h3_jsd_mean": 0.117,
  "top20_h3_recall_mean": 0.75,
  "eval_hours": [0, 8, 12, 18, 23],
  "model_sha256": "...",
  "n_eval_samples_per_hour": 10000
}
```

Include baselines in the README:

| Model | SWD ↓ | H3 JSD ↓ | Top-20 Hotspot Recall ↑ |
|---|---:|---:|---:|
| Gaussian baseline | TBD | TBD | TBD |
| KDE baseline | TBD | TBD | TBD |
| FlowTaxi | TBD | TBD | TBD |

Fill these with real values before publishing.

---

## 20. Serving Schemas

Create `src/flowtaxi/serving/schemas.py`.

```python
from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DatasetName(StrEnum):
    NYC_TAXI_MANHATTAN_WEEKDAY = "nyc_taxi_manhattan_weekday"


class SolverName(StrEnum):
    EULER = "euler"
    MIDPOINT = "midpoint"
    RK4 = "rk4"


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetName = DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY
    target_hour: int = Field(default=18, ge=0, le=23)

    solver: SolverName = SolverName.MIDPOINT
    n_samples: int = Field(default=800, ge=50, le=2_000)
    steps: int = Field(default=48, ge=8, le=256)
    trajectory_stride: int = Field(default=2, ge=1, le=16)

    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def validate_response_size(self) -> "GenerateRequest":
        returned_frames = math.ceil(self.steps / self.trajectory_stride) + 1
        returned_points = returned_frames * self.n_samples

        if returned_points > 100_000:
            raise ValueError(
                "Requested trajectory is too large. "
                "Reduce n_samples, reduce steps, or increase trajectory_stride."
            )

        return self


class InferenceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inference_time_ms: float
    steps_computed: int
    frames_returned: int
    n_samples: int
    target_hour: int
    solver: SolverName
    device: str
    model_sha256: str | None = None
    wandb_run_url: str | None = None


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetName
    coordinate_frame: Literal["lonlat"]
    trajectory: list[list[list[float]]]
    metadata: InferenceMetadata


class ReferenceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetName
    coordinate_frame: Literal["lonlat"]
    target_hour: int
    points: list[list[float]]
    n_points: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    device: str
    model_sha256: str | None = None


class MetadataResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datasets: list[dict]
    solvers: list[str]
    limits: dict
    defaults: dict
    model: dict
```

---

## 21. API Settings

Create `src/flowtaxi/core/config.py`.

```python
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FLOWTAXI_",
        env_file=".env",
        env_nested_delimiter="__",
    )

    app_env: Literal["local", "test", "prod"] = "local"
    model_dir: Path = Path("models/production")
    allowed_origins: list[str] = ["http://localhost:8501"]
    torch_num_threads: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## 22. Coordinate Normalizer

Create `src/flowtaxi/serving/normalizer.py`.

Responsibilities:

- load `normalizer.json`,
- convert normalized coordinates to projected coordinates,
- convert projected coordinates to lon/lat,
- expose map bounds.

Use `pyproj.Transformer` with `always_xy=True`.

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer


@dataclass(frozen=True)
class CoordinateNormalizer:
    mean: np.ndarray
    std: np.ndarray
    projected_crs: str
    geographic_crs: str
    bounds_lonlat: dict[str, float]

    @classmethod
    def load(cls, path: Path) -> "CoordinateNormalizer":
        payload: dict[str, Any] = json.loads(path.read_text())

        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            projected_crs=str(payload["projected_crs"]),
            geographic_crs=str(payload.get("geographic_crs", "EPSG:4326")),
            bounds_lonlat=dict(payload["bounds_lonlat"]),
        )

    def normalized_to_projected(self, points: np.ndarray) -> np.ndarray:
        return points * self.std + self.mean

    def normalized_to_lonlat(self, points: np.ndarray) -> np.ndarray:
        original_shape = points.shape
        flat = points.reshape(-1, 2)

        projected = self.normalized_to_projected(flat)

        transformer = Transformer.from_crs(
            self.projected_crs,
            self.geographic_crs,
            always_xy=True,
        )

        lon, lat = transformer.transform(projected[:, 0], projected[:, 1])
        lonlat = np.stack([lon, lat], axis=-1)

        return lonlat.reshape(original_shape)
```

---

## 23. Model Registry

Create `src/flowtaxi/serving/model_registry.py`.

Responsibilities:

- load `metadata.json`,
- instantiate the model from metadata,
- load `model.safetensors`,
- recompute and validate SHA256,
- load `normalizer.json`,
- load `reference_points.parquet`,
- move model to device,
- call `model.eval()`,
- expose an immutable bundle.

```python
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from torch import nn

from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.serving.normalizer import CoordinateNormalizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelBundle:
    model: nn.Module
    normalizer: CoordinateNormalizer
    metadata: dict[str, Any]
    reference_by_hour: dict[int, np.ndarray]
    device: torch.device

    @classmethod
    def load(cls, model_dir: Path, device: torch.device) -> "ModelBundle":
        metadata_path = model_dir / "metadata.json"
        model_path = model_dir / "model.safetensors"
        normalizer_path = model_dir / "normalizer.json"
        reference_path = model_dir / "reference_points.parquet"

        metadata: dict[str, Any] = json.loads(metadata_path.read_text())

        actual_model_sha = sha256_file(model_path)
        expected_model_sha = metadata.get("model_sha256")

        if expected_model_sha is not None and expected_model_sha != actual_model_sha:
            raise ValueError(
                f"Model SHA mismatch. Expected {expected_model_sha}, got {actual_model_sha}."
            )

        model_config = metadata["model_config"]
        model = ConditionalVectorFieldMLP(**model_config)

        state_dict = load_file(str(model_path), device=str(device))
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        normalizer = CoordinateNormalizer.load(normalizer_path)

        table = pq.read_table(reference_path, columns=["lon", "lat", "dropoff_hour"])
        ref = table.to_pydict()

        reference_by_hour: dict[int, list[list[float]]] = {}
        for lon, lat, hour in zip(ref["lon"], ref["lat"], ref["dropoff_hour"], strict=True):
            reference_by_hour.setdefault(int(hour), []).append([float(lon), float(lat)])

        reference_np = {
            hour: np.asarray(points, dtype=np.float64)
            for hour, points in reference_by_hour.items()
        }

        metadata["model_sha256"] = actual_model_sha

        return cls(
            model=model,
            normalizer=normalizer,
            metadata=metadata,
            reference_by_hour=reference_np,
            device=device,
        )

    def reference_points_for_hour(
        self,
        target_hour: int,
        n_points: int,
        seed: int | None,
    ) -> np.ndarray:
        if target_hour not in self.reference_by_hour:
            raise KeyError(f"No reference points available for hour {target_hour}.")

        points = self.reference_by_hour[target_hour]

        if len(points) <= n_points:
            return points

        rng = np.random.default_rng(seed)
        indices = rng.choice(len(points), size=n_points, replace=False)
        return points[indices]
```

Use FastAPI lifespan so this bundle loads once at startup, not once per request.

---

## 24. FastAPI App

Create `services/api/main.py`.

Use an app factory to make tests cleaner.

```python
from __future__ import annotations

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.middleware.gzip import GZipMiddleware

from flowtaxi.core.config import get_settings
from flowtaxi.serving.model_registry import ModelBundle
from services.api.routes import router


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(settings.torch_num_threads)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        app.state.model_bundle = ModelBundle.load(
            model_dir=settings.model_dir,
            device=device,
        )

        yield

        app.state.model_bundle = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    app = FastAPI(
        title="FlowTaxi API",
        description="FastAPI service for conditional flow matching inference.",
        version="0.1.0",
        lifespan=lifespan,
        default_response_class=ORJSONResponse,
    )

    app.add_middleware(GZipMiddleware, minimum_size=1_000)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(router)

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    return app


app = create_app()
```

Create `services/api/routes.py`.

Important serving correction:

> `/api/v1/generate` is CPU-bound. Use a normal sync route, not `async def`, so FastAPI runs it in a threadpool instead of blocking the event loop.

```python
from __future__ import annotations

import time
from typing import Annotated

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Query, Request

from flowtaxi.ml.conditioning import encode_hour
from flowtaxi.ml.ode_solver import SolverName as InternalSolverName
from flowtaxi.ml.ode_solver import solve_flow_ode
from flowtaxi.serving.schemas import (
    DatasetName,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InferenceMetadata,
    MetadataResponse,
    ReadyResponse,
    ReferenceResponse,
)

router = APIRouter()


def _get_bundle(request: Request):
    bundle = getattr(request.app.state, "model_bundle", None)

    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return bundle


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    bundle = getattr(request.app.state, "model_bundle", None)
    device = str(bundle.device) if bundle is not None else "unknown"
    return HealthResponse(status="ok", device=device)


@router.get("/ready", response_model=ReadyResponse)
def ready(request: Request) -> ReadyResponse:
    bundle = _get_bundle(request)
    return ReadyResponse(
        status="ready",
        device=str(bundle.device),
        model_sha256=bundle.metadata.get("model_sha256"),
    )


@router.get("/api/v1/metadata", response_model=MetadataResponse)
def metadata(request: Request) -> MetadataResponse:
    bundle = _get_bundle(request)

    return MetadataResponse(
        datasets=[
            {
                "id": DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY.value,
                "name": "NYC Taxi Manhattan Weekday Drop-offs",
                "description": (
                    "Generated particles match Manhattan yellow taxi drop-off "
                    "locations conditioned on weekday hour."
                ),
                "bounds": bundle.normalizer.bounds_lonlat,
            }
        ],
        solvers=["euler", "midpoint", "rk4"],
        limits={
            "max_samples": 2_000,
            "max_steps": 256,
            "max_returned_points": 100_000,
            "max_reference_points": 2_000,
        },
        defaults={
            "target_hour": 18,
            "solver": "midpoint",
            "steps": 48,
            "n_samples": 800,
            "trajectory_stride": 2,
        },
        model=bundle.metadata,
    )


@router.post("/api/v1/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
    bundle = _get_bundle(request)

    started = time.perf_counter()

    try:
        condition = encode_hour(
            payload.target_hour,
            n=payload.n_samples,
            device=bundle.device,
        )

        trajectory_norm = solve_flow_ode(
            bundle.model,
            n_samples=payload.n_samples,
            data_dim=2,
            condition=condition,
            steps=payload.steps,
            solver=InternalSolverName(payload.solver.value),
            device=bundle.device,
            seed=payload.seed,
            trajectory_stride=payload.trajectory_stride,
        )

        trajectory_lonlat = bundle.normalizer.normalized_to_lonlat(
            trajectory_norm.numpy()
        )

        trajectory_lonlat = np.round(trajectory_lonlat, decimals=6)

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(status_code=503, detail="Inference ran out of memory.") from exc

        raise HTTPException(status_code=500, detail="Inference failed.") from exc

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return GenerateResponse(
        dataset=payload.dataset,
        coordinate_frame="lonlat",
        trajectory=trajectory_lonlat.tolist(),
        metadata=InferenceMetadata(
            inference_time_ms=latency_ms,
            steps_computed=payload.steps,
            frames_returned=len(trajectory_lonlat),
            n_samples=payload.n_samples,
            target_hour=payload.target_hour,
            solver=payload.solver,
            device=str(bundle.device),
            model_sha256=bundle.metadata.get("model_sha256"),
            wandb_run_url=bundle.metadata.get("wandb_run_url"),
        ),
    )


@router.get("/api/v1/reference", response_model=ReferenceResponse)
def reference(
    request: Request,
    target_hour: Annotated[int, Query(ge=0, le=23)] = 18,
    n_points: Annotated[int, Query(ge=50, le=2_000)] = 1_000,
    seed: Annotated[int | None, Query(ge=0, le=2_147_483_647)] = None,
) -> ReferenceResponse:
    bundle = _get_bundle(request)

    try:
        points = bundle.reference_points_for_hour(
            target_hour=target_hour,
            n_points=n_points,
            seed=seed,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    points = np.round(points, decimals=6)

    return ReferenceResponse(
        dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
        coordinate_frame="lonlat",
        target_hour=target_hour,
        points=points.tolist(),
        n_points=len(points),
    )
```

Run locally:

```bash
make api
```

Open:

```text
http://localhost:8080/docs
```

Smoke test:

```bash
curl http://localhost:8080/health
curl http://localhost:8080/ready
```

Generate:

```bash
curl -X POST http://localhost:8080/api/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "nyc_taxi_manhattan_weekday",
    "target_hour": 18,
    "solver": "midpoint",
    "n_samples": 800,
    "steps": 48,
    "trajectory_stride": 2,
    "seed": 123
  }'
```

Reference points:

```bash
curl "http://localhost:8080/api/v1/reference?target_hour=18&n_points=1000&seed=123"
```

---

## 25. Streamlit Frontend

Create `apps/streamlit_app/app.py`.

The Streamlit app should:

- fetch metadata,
- let the user select target hour and solver,
- generate a trajectory once,
- cache the backend response,
- use the \(t\)-slider only to select a local frame,
- optionally overlay held-out actual test points.

```python
from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


API_URL = os.getenv("FLOWTAXI_API_URL", "http://localhost:8080")


st.set_page_config(
    page_title="FlowTaxi",
    page_icon="🚕",
    layout="wide",
)


@st.cache_data(ttl=300)
def fetch_metadata() -> dict[str, Any]:
    response = httpx.get(f"{API_URL}/api/v1/metadata", timeout=20.0)
    response.raise_for_status()
    return response.json()


@st.cache_data(show_spinner=True, ttl=300)
def generate_trajectory(payload: dict[str, Any]) -> dict[str, Any]:
    response = httpx.post(
        f"{API_URL}/api/v1/generate",
        json=payload,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(show_spinner=False, ttl=300)
def fetch_reference(target_hour: int, n_points: int, seed: int) -> dict[str, Any]:
    response = httpx.get(
        f"{API_URL}/api/v1/reference",
        params={
            "target_hour": target_hour,
            "n_points": n_points,
            "seed": seed,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


metadata = fetch_metadata()
defaults = metadata["defaults"]
limits = metadata["limits"]

st.title("🚕 FlowTaxi: Conditional Flow Matching for NYC Taxi Demand")
st.caption(
    "A continuous-time generative model transports Gaussian noise into "
    "Manhattan taxi drop-off locations conditioned on weekday hour."
)

with st.sidebar:
    st.header("Control Room")

    dataset = st.selectbox(
        "Target distribution",
        options=[d["id"] for d in metadata["datasets"]],
        format_func=lambda x: next(d["name"] for d in metadata["datasets"] if d["id"] == x),
    )

    target_hour = st.slider(
        "Target weekday hour",
        min_value=0,
        max_value=23,
        value=int(defaults["target_hour"]),
        step=1,
        format="%d:00",
    )

    quality = st.radio(
        "Quality preset",
        options=["Fast", "High quality", "Custom"],
        horizontal=False,
    )

    if quality == "Fast":
        solver = "midpoint"
        steps = 48
    elif quality == "High quality":
        solver = "rk4"
        steps = 64
    else:
        solver = st.selectbox(
            "ODE solver",
            options=metadata["solvers"],
            index=metadata["solvers"].index(defaults["solver"]),
        )
        steps = st.slider(
            "ODE steps",
            min_value=8,
            max_value=int(limits["max_steps"]),
            value=int(defaults["steps"]),
            step=8,
        )

    n_samples = st.slider(
        "Particles",
        min_value=100,
        max_value=int(limits["max_samples"]),
        value=int(defaults["n_samples"]),
        step=100,
    )

    trajectory_stride = st.slider(
        "Trajectory stride",
        min_value=1,
        max_value=16,
        value=int(defaults["trajectory_stride"]),
        step=1,
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=2_147_483_647,
        value=123,
    )

    generate_clicked = st.button("Generate New Flow", type="primary")

payload = {
    "dataset": dataset,
    "target_hour": int(target_hour),
    "solver": solver,
    "n_samples": int(n_samples),
    "steps": int(steps),
    "trajectory_stride": int(trajectory_stride),
    "seed": int(seed),
}

payload_changed = payload != st.session_state.get("last_payload")

if generate_clicked or payload_changed or "result" not in st.session_state:
    with st.spinner("Solving neural ODE..."):
        st.session_state["result"] = generate_trajectory(payload)
        st.session_state["last_payload"] = payload

result = st.session_state["result"]
trajectory = result["trajectory"]
meta = result["metadata"]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Latency", f"{meta['inference_time_ms']:.0f} ms")
col2.metric("Hour", f"{meta['target_hour']:02d}:00")
col3.metric("Particles", meta["n_samples"])
col4.metric("Steps", meta["steps_computed"])
col5.metric("Solver", meta["solver"].upper())

display_mode = st.radio(
    "Map layer",
    options=["Generated", "Actual held-out", "Both"],
    horizontal=True,
)

t_value = st.slider("Flow time $t$", 0.0, 1.0, 1.0, step=0.01)

frame_idx = min(round(t_value * (len(trajectory) - 1)), len(trajectory) - 1)
generated_frame = trajectory[frame_idx]

fig = go.Figure()

if display_mode in {"Generated", "Both"}:
    generated_df = pd.DataFrame(generated_frame, columns=["lon", "lat"])

    fig.add_trace(
        go.Scattermapbox(
            lon=generated_df["lon"],
            lat=generated_df["lat"],
            mode="markers",
            name=f"Generated t={t_value:.2f}",
            marker={"size": 6, "color": "#00E5FF", "opacity": 0.72},
        )
    )

if display_mode in {"Actual held-out", "Both"}:
    reference = fetch_reference(
        target_hour=int(target_hour),
        n_points=min(int(n_samples), int(limits["max_reference_points"])),
        seed=int(seed),
    )

    actual_df = pd.DataFrame(reference["points"], columns=["lon", "lat"])

    fig.add_trace(
        go.Scattermapbox(
            lon=actual_df["lon"],
            lat=actual_df["lat"],
            mode="markers",
            name="Held-out actual",
            marker={"size": 5, "color": "#FFB000", "opacity": 0.55},
        )
    )

fig.update_layout(
    height=720,
    mapbox={
        "style": "carto-darkmatter",
        "center": {"lat": 40.758, "lon": -73.9855},
        "zoom": 11,
    },
    margin={"r": 0, "t": 0, "l": 0, "b": 0},
    legend={"orientation": "h", "y": 0.02, "x": 0.02},
)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with st.expander("Technical Details"):
    st.markdown(
        f"""
### Architecture

`Streamlit UI -> FastAPI API -> PyTorch Conditional Vector Field -> Neural ODE Solver`

### MLOps

- W&B run/report: {meta.get("wandb_run_url") or "Add public W&B report URL"}
- Model SHA256: `{meta.get("model_sha256")}`
- Data/model artifacts are versioned with DVC.
- Model weights are served from `safetensors`, not pickle.

### Serving design

The backend returns the full trajectory once. The time slider only selects a local frame, so dragging the slider does not trigger repeated API calls.

### Core sampling equation

The backend solves:

$$
\\frac{{dx_t}}{{dt}} = v_\\theta(x_t, t, c)
$$

where \(c\) is the selected weekday hour.
"""
    )
```

Run locally:

```bash
make ui
```

Open:

```text
http://localhost:8501
```

---

## 26. Tests

Minimum test suite:

```text
tests/
├── conftest.py
├── test_api_contract.py
├── test_conditioning.py
├── test_network.py
├── test_normalizer.py
├── test_ode_solver.py
└── test_schemas.py
```

Important API testing rule:

> CI should not depend on real production model artifacts.

In `tests/conftest.py`, create a temporary tiny model bundle:

1. Instantiate a small `ConditionalVectorFieldMLP`.
2. Save weights with `safetensors`.
3. Write a toy `normalizer.json`.
4. Write a toy `metadata.json`.
5. Write a tiny `reference_points.parquet`.
6. Point `FLOWTAXI_MODEL_DIR` to the temp directory.
7. Clear `get_settings.cache_clear()`.
8. Create a FastAPI app with `create_app()` and `TestClient`.

Test cases to include:

- invalid `n_samples` is rejected,
- invalid `steps` is rejected,
- huge response size is rejected,
- invalid `target_hour` is rejected,
- `/health` returns ok,
- `/ready` returns model SHA,
- `/metadata` contains datasets, solvers, limits, defaults,
- `/api/v1/generate` returns shape `[frames][samples][2]`,
- `/api/v1/reference` returns lon/lat points,
- network output shape is correct,
- network outputs are finite,
- hour encoding is periodic,
- normalizer round-trip works,
- ODE solvers are correct on constant and simple linear vector fields.

Run:

```bash
make quality
```

---

## 27. Dockerization

Create `.dockerignore`.

```dockerignore
.git
.venv
__pycache__
*.pyc
.pytest_cache
.mypy_cache
.ruff_cache
.coverage
htmlcov
data
reports
docs
tests
.dvc/cache
```

Do not ignore `models/production`; the deploy workflow will run `dvc pull models/production` before building the API image.

### API Dockerfile

Create `docker/api.Dockerfile`.

Important fix:

> Copy `README.md` before `uv sync` because `pyproject.toml` references it.

```dockerfile
FROM python:3.11-slim AS builder

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --no-install-project

COPY src ./src
COPY services ./services
RUN uv sync --frozen --no-dev --extra api


FROM python:3.11-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser services ./services
COPY --chown=appuser:appuser models/production ./models/production

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV FLOWTAXI_MODEL_DIR=/app/models/production

USER appuser

EXPOSE 8080

CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

### Streamlit Dockerfile

Create `docker/streamlit.Dockerfile`.

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra frontend --no-install-project

RUN useradd --create-home --shell /bin/bash appuser

COPY --chown=appuser:appuser apps ./apps

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "apps/streamlit_app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Docker Compose

Create `docker-compose.yml`.

```yaml
services:
  api:
    build:
      context: .
      dockerfile: docker/api.Dockerfile
    ports:
      - "8080:8080"
    environment:
      FLOWTAXI_MODEL_DIR: /app/models/production
      FLOWTAXI_ALLOWED_ORIGINS: '["http://localhost:8501"]'
      FLOWTAXI_TORCH_NUM_THREADS: "2"
    healthcheck:
      test:
        [
          "CMD",
          "python",
          "-c",
          "import urllib.request; urllib.request.urlopen('http://localhost:8080/health').read()"
        ]
      interval: 10s
      timeout: 5s
      retries: 5

  frontend:
    build:
      context: .
      dockerfile: docker/streamlit.Dockerfile
    ports:
      - "8501:8501"
    environment:
      FLOWTAXI_API_URL: http://api:8080
    depends_on:
      api:
        condition: service_healthy
```

Run:

```bash
docker compose up --build
```

---

## 28. GitHub Actions CI

Create `.github/workflows/ci.yml`.

```yaml
name: ci

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  quality:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: astral-sh/setup-uv@v3

      - name: Install Python
        run: uv python install 3.11

      - name: Install dependencies
        run: uv sync --extra api --extra frontend --extra dev

      - name: Ruff lint
        run: uv run ruff check src services apps tests scripts

      - name: Ruff format
        run: uv run ruff format --check src services apps tests scripts

      - name: Type check
        run: uv run mypy src services tests

      - name: Run tests
        run: uv run pytest

      - name: Run pre-commit
        run: uv run pre-commit run --all-files

      - name: Security audit
        run: uv run pip-audit --progress-spinner off

      - name: Build API image
        run: docker build -f docker/api.Dockerfile -t flowtaxi-api:test .

      - name: Build Streamlit image
        run: docker build -f docker/streamlit.Dockerfile -t flowtaxi-ui:test .
```

Add GitHub branch protection:

- Require PR before merging.
- Require CI to pass.
- Require linear history.
- Disallow force pushes to `main`.

---

## 29. Cloud Run Deployment

Enable services:

```bash
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  iamcredentials.googleapis.com \
  cloudbuild.googleapis.com
```

Create Artifact Registry:

```bash
gcloud artifacts repositories create flowtaxi \
  --repository-format=docker \
  --location=us-central1 \
  --description="FlowTaxi Docker images"
```

Use Workload Identity Federation. Do not use service account JSON keys.

Required GitHub secrets:

```text
GCP_PROJECT_ID
GCP_WIF_PROVIDER
GCP_SERVICE_ACCOUNT
```

The deploy service account should have at least:

- Artifact Registry Writer,
- Cloud Run Admin,
- Service Account User,
- Storage Object Viewer for the DVC bucket.

Create `.github/workflows/deploy.yml`.

```yaml
name: deploy

on:
  push:
    branches: [main]

permissions:
  contents: read
  id-token: write

env:
  REGION: us-central1
  GAR_REPOSITORY: flowtaxi
  API_SERVICE: flowtaxi-api
  UI_SERVICE: flowtaxi-ui

jobs:
  deploy:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: astral-sh/setup-uv@v3

      - name: Install Python
        run: uv python install 3.11

      - name: Install DVC
        run: uv sync --extra ops

      - id: auth
        uses: google-github-actions/auth@v2
        with:
          workload_identity_provider: ${{ secrets.GCP_WIF_PROVIDER }}
          service_account: ${{ secrets.GCP_SERVICE_ACCOUNT }}

      - uses: google-github-actions/setup-gcloud@v2

      - name: Pull production model artifacts
        run: uv run dvc pull models/production

      - name: Configure Docker auth
        run: gcloud auth configure-docker ${{ env.REGION }}-docker.pkg.dev --quiet

      - name: Build and push API image
        run: |
          API_IMAGE="${{ env.REGION }}-docker.pkg.dev/${{ secrets.GCP_PROJECT_ID }}/${{ env.GAR_REPOSITORY }}/api:${{ github.sha }}"
          docker build -f docker/api.Dockerfile -t "$API_IMAGE" .
          docker push "$API_IMAGE"
          echo "API_IMAGE=$API_IMAGE" >> "$GITHUB_ENV"

      - name: Deploy API to Cloud Run
        run: |
          gcloud run deploy "${{ env.API_SERVICE }}" \
            --image "$API_IMAGE" \
            --region "${{ env.REGION }}" \
            --platform managed \
            --allow-unauthenticated \
            --memory 2Gi \
            --cpu 2 \
            --concurrency 4 \
            --max-instances 3 \
            --timeout 60 \
            --set-env-vars FLOWTAXI_APP_ENV=prod,FLOWTAXI_MODEL_DIR=/app/models/production,FLOWTAXI_TORCH_NUM_THREADS=2

      - name: Get API URL
        run: |
          API_URL=$(gcloud run services describe "${{ env.API_SERVICE }}" \
            --region "${{ env.REGION }}" \
            --format='value(status.url)')
          echo "FLOWTAXI_API_URL=$API_URL" >> "$GITHUB_ENV"

      - name: Smoke test API health
        run: |
          curl --fail "${{ env.FLOWTAXI_API_URL }}/health"
          curl --fail "${{ env.FLOWTAXI_API_URL }}/ready"

      - name: Smoke test API generation
        run: |
          curl --fail -X POST "${{ env.FLOWTAXI_API_URL }}/api/v1/generate" \
            -H "Content-Type: application/json" \
            -d '{
              "target_hour": 18,
              "solver": "euler",
              "n_samples": 50,
              "steps": 8,
              "trajectory_stride": 2,
              "seed": 123
            }'

      - name: Build and push UI image
        run: |
          UI_IMAGE="${{ env.REGION }}-docker.pkg.dev/${{ secrets.GCP_PROJECT_ID }}/${{ env.GAR_REPOSITORY }}/ui:${{ github.sha }}"
          docker build -f docker/streamlit.Dockerfile -t "$UI_IMAGE" .
          docker push "$UI_IMAGE"
          echo "UI_IMAGE=$UI_IMAGE" >> "$GITHUB_ENV"

      - name: Deploy UI to Cloud Run
        run: |
          gcloud run deploy "${{ env.UI_SERVICE }}" \
            --image "$UI_IMAGE" \
            --region "${{ env.REGION }}" \
            --platform managed \
            --allow-unauthenticated \
            --memory 1Gi \
            --cpu 1 \
            --concurrency 20 \
            --max-instances 2 \
            --timeout 60 \
            --set-env-vars FLOWTAXI_API_URL=${{ env.FLOWTAXI_API_URL }}
```

For recruiter demos, consider adding:

```bash
--min-instances 1
```

to the API service to reduce cold starts. Use this only if you are comfortable with the cost.

---

## 30. Benchmarking

Create `scripts/benchmark_api.py` to issue repeated `/api/v1/generate` calls and report:

- p50 latency,
- p95 latency,
- error rate,
- payload settings.

Example command:

```bash
uv run python scripts/benchmark_api.py \
  --api-url https://your-api-url.run.app \
  --target-hour 18 \
  --n-samples 800 \
  --steps 48 \
  --solver midpoint \
  --requests 50
```

Add a README table:

```markdown
| Environment | Samples | Steps | Solver | p50 Latency | p95 Latency |
|---|---:|---:|---|---:|---:|
| Local CPU | 800 | 48 | Midpoint | TBD | TBD |
| Cloud Run CPU | 800 | 48 | Midpoint | TBD | TBD |
| Cloud Run CPU | 800 | 64 | RK4 | TBD | TBD |
```

Fill in real values before sharing the project.

---

## 31. README Structure

Your README should be optimized for both recruiters and senior engineers.

Top section:

```markdown
# FlowTaxi: Conditional Flow Matching for NYC Taxi Demand

[Live Demo](https://your-ui-url.run.app) |
[API Docs](https://your-api-url.run.app/docs) |
[W&B Report](https://wandb.ai/your-user/flowtaxi-flow-matching) |
[Model Card](docs/model_card.md) |
[Data Card](docs/data_card.md)

![Demo](docs/assets/demo.gif)
```

Then include:

1. What FlowTaxi does.
2. Why coordinate-level TLC data was chosen.
3. Why flow matching.
4. Conditional model explanation.
5. Architecture diagram.
6. Data pipeline with DVC.
7. Training and W&B tracking.
8. Evaluation metrics.
9. Serving design.
10. UI design.
11. Docker Compose local run.
12. Cloud Run deployment.
13. Performance table.
14. Testing and CI/CD.
15. Limitations.

Architecture diagram:

```mermaid
flowchart LR
    TLC[TLC Coordinate-Level Taxi Data] --> Preprocess[Polars + GeoPandas Preprocessing]
    Preprocess --> DVC[DVC Versioned Data Artifacts]
    DVC --> Train[PyTorch Conditional Flow Matching]
    Train --> WB[W&B Experiments]
    Train --> Model[Safetensors Model + Metadata]
    Model --> API[FastAPI Lifespan Model Registry]
    API --> Solver[Neural ODE Solver]
    Solver --> UI[Streamlit Map UI]
    Ref[Held-Out Test Reference Points] --> UI
```

Clearly explain:

- DVC versions data/model artifacts and the pipeline.
- W&B tracks experiment runs, plots, and hyperparameter sweeps.
- `safetensors` is used instead of pickle.
- FastAPI lifespan loads the model once at startup.
- The Streamlit time slider does not call the backend repeatedly.

---

## 32. Data Card

Create `docs/data_card.md`.

Include:

- Dataset source: NYC TLC yellow taxi trip records.
- Month: January 2010.
- Coordinate-level historical records.
- Geographic scope: Manhattan drop-offs.
- Conditioning variable: weekday drop-off hour.
- Splitting strategy: temporal split by drop-off date.
- Known limitations:
  - historical 2010 yellow taxi data,
  - not current demand,
  - excludes ride-hail,
  - models spatial distribution only,
  - does not model total trip volume,
  - public data may contain historical measurement noise.

Key sentence:

> This model estimates the spatial distribution of Manhattan yellow taxi drop-offs conditional on weekday hour. It is not a complete model of all urban mobility demand and should not be used for operational dispatch decisions without additional validation.

---

## 33. Model Card

Create `docs/model_card.md`.

Include:

- Model type: conditional rectified flow / conditional flow matching.
- Input: Gaussian noise and weekday hour.
- Output: generated drop-off coordinates.
- Intended use: educational portfolio demo and ML engineering showcase.
- Non-goals:
  - not forecasting demand volume,
  - not predicting individual trips,
  - not suitable for safety-critical planning.
- Evaluation:
  - SWD,
  - H3 JSD,
  - top-k hotspot recall,
  - latency.
- Deployment:
  - FastAPI,
  - Cloud Run,
  - one Uvicorn worker,
  - horizontal scaling,
  - `safetensors`.

---

## 34. Final Portfolio Polish Checklist

Before sending this to recruiters, make sure the repo has:

- [ ] Live Streamlit URL at the top of README.
- [ ] Live FastAPI docs URL.
- [ ] Public W&B report.
- [ ] Demo GIF.
- [ ] DVC pipeline with `dvc.yaml`, `dvc.lock`, and `params.yaml`.
- [ ] Coordinate-level TLC data used as primary source.
- [ ] Model saved as `safetensors`.
- [ ] `metadata.json` contains model SHA, W&B URL, data source, and config.
- [ ] Held-out reference points available in UI.
- [ ] Distributional metrics reported: SWD, H3 JSD, hotspot recall.
- [ ] Baseline comparison table.
- [ ] Docker Compose works locally.
- [ ] Cloud Run deployment works.
- [ ] CI passing.
- [ ] No large files in Git.
- [ ] No secrets in Git.
- [ ] `docs/data_card.md`.
- [ ] `docs/model_card.md`.
- [ ] README explains client-side slider behavior.
- [ ] README explains FastAPI lifespan loading.
- [ ] README explains DVC vs W&B responsibilities.
- [ ] README includes measured p50/p95 latency.

---

## 35. Suggested Six-Week Execution Plan

### Week 1: Repo, Tooling, and Data

- Set up `uv`, Ruff, mypy, pytest, pre-commit.
- Initialize DVC.
- Implement TLC data download.
- Implement geospatial preprocessing.
- Validate processed schema.
- Save normalizer and reference points.

### Week 2: Model Training

- Implement conditioning.
- Implement conditional vector field network.
- Implement ODE solvers.
- Implement training loop.
- Add EMA.
- Add W&B logging.
- Save model with `safetensors`.

### Week 3: Evaluation

- Implement SWD.
- Implement H3 JSD.
- Implement top-k hotspot recall.
- Add Gaussian and KDE baselines.
- Generate evaluation figures.
- Publish W&B report.

### Week 4: FastAPI Serving

- Implement settings.
- Implement normalizer.
- Implement model registry.
- Implement FastAPI lifespan loading.
- Implement `/health`, `/ready`, `/metadata`, `/generate`, `/reference`.
- Add API tests.

### Week 5: Streamlit UI, Docker, CI

- Build Streamlit controls.
- Add generated-vs-actual map.
- Ensure trajectory generation is cached.
- Add Dockerfiles.
- Add Docker Compose.
- Add GitHub Actions CI.

### Week 6: Cloud Deployment and Portfolio Polish

- Configure GCP Artifact Registry.
- Configure Workload Identity Federation.
- Deploy API to Cloud Run.
- Deploy UI to Cloud Run.
- Benchmark latency.
- Record demo GIF.
- Finalize README, data card, and model card.
