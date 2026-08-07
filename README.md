# FlowTaxi: Conditional Flow Matching for NYC Taxi Demand

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://flowtaxi-ui-yzh4w34xtq-uc.a.run.app)
[![API Docs](https://img.shields.io/badge/FastAPI-OpenAPI_Docs-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://flowtaxi-api-yzh4w34xtq-uc.a.run.app/docs)
[![W&B Run](https://img.shields.io/badge/Weights_%26_Biases-c8s7vb5k-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black)](https://wandb.ai/theo-teske-umn/flowtaxi-flow-matching/runs/c8s7vb5k)
[![Model Card](https://img.shields.io/badge/Docs-Model_Card-blue?style=for-the-badge)](docs/model_card.md)
[![Data Card](https://img.shields.io/badge/Docs-Data_Card-green?style=for-the-badge)](docs/data_card.md)
[![Architecture](https://img.shields.io/badge/Docs-Architecture-purple?style=for-the-badge)](docs/architecture.md)

![FlowTaxi Continuous Particle Trajectory](docs/assets/demo.gif)

> **FlowTaxi** trains a conditional continuous-time flow matching model (Rectified Flow) that transports 2D Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(0, \mathbf{I}_2)$ into Manhattan yellow taxi drop-off locations $\mathbf{x}_1$, conditioned on weekday clock hour $h \in \{0, \dots, 23\}$.
>
> Users interact with a Streamlit web application to select a target weekday hour, trigger neural ODE trajectory generation via a FastAPI backend, and move a client-side time slider $t \in [0, 1]$ to watch particles flow into realistic NYC demand hotspots.

---

## 1. Key Engineering Highlights

- **Coordinate-Level Data Engineering**: Built on historical 2010 NYC TLC yellow taxi records containing genuine GPS coordinates (`dropoff_longitude`, `dropoff_latitude`) rather than coarse zone polygons.
- **Continuous-Time Flow Matching**: Implements Rectified Flow Matching with straight vector field probability paths, enabling high-fidelity sample generation in significantly fewer ODE steps than standard diffusion models.
- **Strict Layer Separation**:
  - `src/flowtaxi/ml/`: Pure PyTorch ML core with **zero FastAPI or Streamlit dependencies**.
  - `services/api/`: FastAPI serving wrapper using Pydantic v2 schemas (`extra="forbid"`).
  - `apps/streamlit_app/`: Streamlit frontend with **zero PyTorch/training dependencies**, communicating over HTTP via `httpx`.
- **FastAPI Lifespan Model Registry**: Model weights (`safetensors`), normalizer parameters, metadata, and reference points are loaded **once into RAM at server startup**, eliminating per-request disk I/O.
- **Client-Side Trajectory Caching**: Backend generates the full trajectory sequence once. The Streamlit $t$-slider indexes into cached local frames client-side with **zero repeated backend HTTP calls**.
- **Production MLOps Pipeline**:
  - **DVC**: Pipelines (`dvc.yaml`), parameter tracking (`params.yaml`), and GCS remote artifact versioning.
  - **W&B**: Experiment tracking, loss curves, metric logging, and hyperparameter sweeps.
  - **GCP Cloud Run**: Fully dockerized API and UI container deployment.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Data & Pipeline Layer ["Data Engineering & Versioning (DVC)"]
        TLC["NYC TLC Coordinate-Era Data (2010)"] --> Preprocess["Polars + GeoPandas Preprocessor"]
        Preprocess --> Normalizer["Train Normalizer (EPSG:32618)"]
        Preprocess --> Split["Temporal Split (70 / 15 / 15)"]
        Split --> DVC["DVC Versioned Artifact Store"]
    end

    subgraph Training Layer ["Pure PyTorch ML Core (src/flowtaxi/ml)"]
        DVC --> Train["Continuous Flow Matching Training"]
        Train --> WB["W&B Experiment Tracking"]
        Train --> Safetensors["Safetensors Model Weights & Metadata"]
    end

    subgraph Serving Layer ["FastAPI Backend (services/api)"]
        Safetensors --> Registry["Lifespan Model Registry (Load Once)"]
        Registry --> Lifespan["Verify SHA256 & Hold Model in Memory"]
        Lifespan --> SyncRoute["Sync Route: /api/v1/generate"]
        SyncRoute --> Solver["Neural ODE Solver (Euler / Midpoint / RK4)"]
    end

    subgraph User Experience Layer ["Streamlit Frontend (apps/streamlit_app)"]
        SyncRoute -- "HTTP JSON (Full Trajectory)" --> Streamlit["Streamlit UI (httpx)"]
        Streamlit --> ClientCache["Client-Side Trajectory Cache"]
        ClientCache --> Slider["Local t-Slider (0 <= t <= 1)"]
    end
```

---

## 3. Quantitative Evaluation & Baseline Comparison

Evaluated against held-out test drop-offs ($N=50,000$) across 5 key weekday hours ($00:00$, $08:00$, $12:00$, $18:00$, $23:00$) using $10,000$ generated samples per hour with the Midpoint solver (48 steps).

### Overall Benchmark Metrics

| Model / Baseline | Sliced Wasserstein Distance (SWD) ↓ | H3 Jensen-Shannon Divergence (Res 9) ↓ | Top-20 Hotspot Recall ↑ |
| :--- | :---: | :---: | :---: |
| **Global Gaussian Baseline** | 0.1431 | 0.1807 | 24.0% |
| **Spatial KDE Baseline** | 0.0616 | 0.1326 | 42.0% |
| **FlowTaxi CFM (Ours)** | **0.0592** | **0.0589** | **62.0%** |

### Per-Hour Metrics Breakdown (FlowTaxi CFM)

| Weekday Hour | Sliced Wasserstein Distance (SWD) ↓ | H3 JSD (Res 9) ↓ | Top-20 Hotspot Recall ↑ |
| :---: | :---: | :---: | :---: |
| **00:00 (Midnight)** | 0.0789 | 0.0911 | 45.0% |
| **08:00 (Morning Rush)** | 0.0650 | 0.0533 | **90.0%** |
| **12:00 (Midday)** | 0.0553 | 0.0561 | 60.0% |
| **18:00 (Evening Rush)** | **0.0272** | **0.0421** | 60.0% |
| **23:00 (Late Night)** | 0.0696 | 0.0517 | 55.0% |

---

## 4. Serving & Hardware Latency Benchmarks

Measured on **GCP Cloud Run** (1 vCPU, 2 GiB RAM, single Uvicorn worker, PyTorch CPU execution) for $800$ trajectory samples per request with trajectory stride $2$:

| Quality Preset | ODE Solver | ODE Steps | Min Latency | p50 (Median) Latency | p95 Latency | Error Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fast** | Midpoint | 48 | 10.14s | **11.95s** | 13.55s | 0.0% |
| **High Quality** | RK4 | 64 | 26.11s | **32.49s** | 35.36s | 0.0% |

---

## 5. Local Reproduction & Development

### Prerequisites
- Python 3.11+
- [`uv`](https://github.com/astral-sh/uv) package manager
- Docker & Docker Compose (optional for containerized runs)

### Setup Environment
```bash
make setup
```

### Reproduce Data Preprocessing, Training & Evaluation (DVC Pipeline)
```bash
make dvc-repro
```

### Run Local API & UI Services
```bash
# Start FastAPI backend service (http://localhost:8080)
make api

# In a separate terminal, start Streamlit UI (http://localhost:8501)
make ui
```

### Run Containerized Stack via Docker Compose
```bash
make docker-up
```

---

## 6. Testing & Quality Assurance

FlowTaxi enforces a complete quality suite covering formatting (`ruff`), strict static typing (`mypy`), unit tests (`pytest`), API contracts, and pre-commit hooks.

```bash
# Run full lint, type check, and pytest test suite
make quality

# Run all pre-commit hooks across files
uv run pre-commit run --all-files
```

---

## 7. Model & Data Cards

- 📄 **[Model Card](docs/model_card.md)**: Deep dive into the Flow Matching architecture, Spatial Fourier Features, loss function, evaluation metrics, and model safety (`safetensors`, SHA256 integrity validation).
- 📄 **[Data Card](docs/data_card.md)**: Details on the NYC TLC January 2010 Yellow Taxi dataset, coordinate projection, temporal splitting, normalizer fitting, and usage disclaimers.
- 📄 **[Architecture Specs](docs/architecture.md)**: Comprehensive breakdown of monorepo layer boundaries, FastAPI lifespan state, and client-side UI slider architecture.

---

## 8. Portfolio Disclaimer

> **This model estimates the spatial distribution of Manhattan yellow taxi drop-offs conditional on weekday hour. It is not a complete model of all urban mobility demand and should not be used for operational dispatch decisions without additional validation.**
