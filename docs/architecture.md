# FlowTaxi System Architecture & Design Deep Dive

This document details the architectural boundaries, system components, serving lifecycles, and MLOps design patterns powering **FlowTaxi**.

---

## 1. High-Level System Architecture

FlowTaxi is organized as a clean monorepo with strict layer boundaries separating pure machine learning logic, backend serving infrastructure, frontend user experience, and MLOps pipelines.

```mermaid
flowchart TD
    subgraph Data & Pipeline Layer ["Data Engineering & Versioning (DVC)"]
        TLC["NYC TLC Coordinate-Era Data (2010)"] --> Preprocess["Polars + GeoPandas Preprocessor"]
        Preprocess --> Normalizer["Train Normalizer (EPSG:32618)"]
        Preprocess --> Split["Temporal Split (70 / 15 / 15)"]
        Split --> DVC["DVC Versioned Artifact Store (GCS/Local)"]
    end

    subgraph Training Layer ["Pure PyTorch ML Core (src/flowtaxi/ml)"]
        DVC --> Train["Continuous Flow Matching Training"]
        Train --> WB["W&B Experiment Tracking & Sweeps"]
        Train --> Safetensors["Safetensors Model Weights & Metadata"]
    end

    subgraph Serving Layer ["FastAPI Backend (services/api)"]
        Safetensors --> Registry["Lifespan Model Registry (Load Once)"]
        Registry --> Lifespan["Verify SHA256 & Hold Model in Memory"]
        Lifespan --> SyncRoute["Sync Serving Route: /api/v1/generate"]
        SyncRoute --> Solver["Neural ODE Solver (Euler / Midpoint / RK4)"]
    end

    subgraph User Experience Layer ["Streamlit Frontend (apps/streamlit_app)"]
        SyncRoute -- "HTTP JSON (Full Trajectory)" --> Streamlit["Streamlit UI (httpx)"]
        Streamlit --> ClientCache["Client-Side Trajectory Cache"]
        ClientCache --> Slider["Local t-Slider (0 <= t <= 1)"]
    end
```

---

## 2. Non-Negotiable Layer Boundaries

1. **Pure PyTorch ML Layer (`src/flowtaxi/ml/`)**:
   - Contains **zero FastAPI imports** and **zero Streamlit imports**.
   - Implements dataset loading, spatial Fourier features, hour/time conditioning, residual vector field MLPs, ODE integration algorithms, and distributional metrics (SWD, H3 JSD, Hotspot Recall).
   - Functions are pure, deterministic, and independently unit-tested.

2. **Backend Serving Infrastructure (`services/api/` & `src/flowtaxi/serving/`)**:
   - Wraps PyTorch model inference for HTTP client access.
   - Depends strictly on Pydantic v2 schemas configured with `extra="forbid"`.
   - Never calls dataset downloading or training routines.

3. **Frontend Application Layer (`apps/streamlit_app/`)**:
   - Contains **zero PyTorch, NumPy, or training imports**.
   - Communicates with the backend exclusively over HTTP using `httpx`.
   - Never loads model weights or executes local neural ODE solves.

---

## 3. Serving Lifecycle & Performance Optimizations

### Lifespan Model Registry (Load Once)
PyTorch model weights, normalizer parameters, metadata, and reference ground truth points are initialized **once at server startup** using FastAPI's `lifespan` context manager:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model bundle into RAM during startup
    app.state.bundle = ModelBundle.load(settings.model_dir, device=device)
    yield
    # Cleanup state on shutdown
```

- **Zero Per-Request Disk I/O**: Inference calls read directly from the warm in-memory `ModelBundle`.
- **SHA256 Integrity Protection**: Startup verifies that `model.safetensors` matches the `model_sha256` digest recorded in `metadata.json`. If corrupted, server startup fails immediately.

### Sync CPU-Bound Route Design
Inference endpoints (`/api/v1/generate`) are declared as **synchronous functions** (`def generate(...)` rather than `async def generate(...)`). Because PyTorch ODE integration is CPU-bound, Uvicorn automatically offloads sync routes to an internal threadpool, preventing blocking of FastAPI's main async event loop.

---

## 4. Frontend State & Non-Blocking Slider UX

To deliver a instantaneous recruiter UX, FlowTaxi enforces a strict client-server interaction model:

1. **Single Trajectory Fetch**: When the user clicks "Generate", Streamlit issues a single HTTP `POST /api/v1/generate` request for the full trajectory ($t \in [0, 1]$ across $N$ steps).
2. **Client-Side Frame Selection**: The full sequence of returned coordinate frames is stored in Streamlit `st.session_state`.
3. **Local $t$-Slider Scrubbing**: Moving the time slider $t \in [0, 1]$ indexes directly into the locally cached frames. The UI **never makes repeated backend HTTP calls** as the user drags the slider.

---

## 5. MLOps Responsibilities: DVC vs. W&B

FlowTaxi maintains a clear separation between artifact version control and experiment tracking:

| Tool | Primary Responsibility | Tracked Artifacts |
| :--- | :--- | :--- |
| **DVC (Data Version Control)** | Reproducible data pipelines, data versioning, model storage | `dvc.yaml`, `dvc.lock`, `params.yaml`, raw/processed parquet, `model.safetensors` |
| **Weights & Biases (W&B)** | Real-time training metrics, loss plots, hyperparameter sweeps | Training/Validation loss curves, gradient norms, SWD/JSD metrics, run configs |
