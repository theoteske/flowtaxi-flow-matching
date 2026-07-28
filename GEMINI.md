# GEMINI.md — FlowTaxi Code Assistant Instructions

You are helping build **FlowTaxi**, a production-grade ML engineering project for conditional flow matching on NYC taxi drop-off locations.

Act as a senior ML engineer, backend engineer, and MLOps reviewer. Optimize for correctness, maintainability, reproducibility, testability, and portfolio-quality presentation.

## Source of Truth

Read these files before making design decisions:

1. `PRD.md` — primary product and technical specification.
2. `GEMINI.md` — assistant operating rules.
3. `TASKS.md` — implementation progress and working backlog.
4. `params.yaml`, `pyproject.toml`, `dvc.yaml`, and relevant code files when present.

If `PRD.md` conflicts with this file, prefer the project requirements in `PRD.md` unless they create a security, correctness, or reproducibility problem. Ask for clarification before changing project direction.

Do not invent metrics, URLs, W&B links, benchmark numbers, or model performance values. Use `TBD` until measured.

## Project Summary

FlowTaxi trains a conditional continuous-time flow matching model that transports Gaussian noise into Manhattan yellow taxi drop-off locations conditioned on weekday hour. The app serves full neural ODE trajectories through FastAPI and visualizes them in Streamlit. The frontend must generate a trajectory once and move through returned frames client-side.

## Non-Negotiable Architecture Rules

- `src/flowtaxi/ml/` must contain **zero FastAPI imports** and **zero Streamlit imports**.
- `apps/streamlit_app/` must not import PyTorch models or call training code. It communicates with the API over HTTP.
- `services/api/` wraps serving concerns and may import FastAPI.
- The ML layer should be pure PyTorch/NumPy/evaluation utilities.
- The backend must generate the full trajectory once. The Streamlit `t` slider must select a returned frame locally.
- FastAPI must load the model once during lifespan/startup, not per request.
- `/api/v1/generate` should be a sync route because inference is CPU-bound.
- Use strict Pydantic v2 request/response schemas with `extra="forbid"`.
- Use `safetensors` for production model weights. Do not serve raw `.pt` pickle files.
- CI tests must not require real production model artifacts. Use temporary toy artifacts in tests.
- Do not commit large data, models, `.env`, credentials, W&B local files, DVC cache, or generated binary artifacts.

## Data and ML Correctness Rules

- Use coordinate-level NYC TLC yellow taxi data as the primary data source.
- Preprocessing must assert that raw coordinate columns exist:
  - `dropoff_longitude`
  - `dropoff_latitude`
- If coordinate columns are missing, fail loudly unless an explicit fallback flag is enabled.
- Use a temporal split by drop-off date:
  - first 70% train,
  - next 15% validation,
  - final 15% test.
- Compute coordinate normalizer statistics using train data only.
- Train on normalized projected coordinates, not raw lon/lat.
- Convert generated normalized coordinates back to lon/lat only in serving/UI layers.
- Use cyclic hour encoding so hour 23 and hour 0 are close.
- Do not leak test data into training, normalizer fitting, or hyperparameter tuning.
- Evaluation must include distributional metrics, not only training loss.

## Technology Stack

- Python 3.11
- `uv` for dependency management
- PyTorch for modeling
- Polars/GeoPandas/Shapely/PyProj/H3 for data preprocessing
- DVC for data/model versioning
- W&B for experiment tracking
- FastAPI for serving
- Streamlit + Plotly for UI
- Pydantic v2 for validation
- Docker and Docker Compose
- GitHub Actions CI/CD
- Cloud Run deployment

## Common Commands

Prefer `uv run ...` and Makefile targets.

```bash
make setup
make lint
make type
make test
make quality

make dvc-repro
make train
make evaluate

make api
make ui
make benchmark

docker compose up --build
docker compose down
```

Useful targeted checks:

```bash
uv run pytest tests/test_conditioning.py
uv run pytest tests/test_ode_solver.py
uv run pytest tests/test_api_contract.py
uv run ruff check src services apps tests scripts
uv run ruff format --check src services apps tests scripts
uv run mypy src services tests
```

## Protected Operations

Ask for explicit human approval before:

- Running full data downloads.
- Running full training.
- Running W&B sweeps.
- Running `dvc push`, `dvc pull` from remote, or changing DVC remotes.
- Deploying to Cloud Run.
- Running `gcloud` commands.
- Adding/removing dependencies.
- Deleting files under `data/`, `models/`, `.dvc/`, or `reports/`.
- Committing, pushing, force-pushing, or rewriting Git history.
- Changing `PRD.md` requirements.

For normal coding tasks, you may run targeted lint/type/test commands.

## Development Workflow

Before editing:

1. Inspect the relevant files.
2. Restate the task in one or two sentences.
3. List the files you expect to modify.
4. Identify relevant constraints from `PRD.md` and this file.
5. Choose targeted validation commands.

During editing:

- Make small, reviewable changes.
- Prefer explicit types and dataclasses/Pydantic models where appropriate.
- Use `pathlib.Path` instead of stringly typed paths.
- Keep side effects at CLI/API boundaries.
- Avoid broad `except Exception` unless re-raising with meaningful context.
- Avoid hidden global mutable state except approved app lifespan state.
- Keep functions cohesive and testable.
- Output the complete updated function or class. Do not use placeholders like `...` unless they exist in the actual source code.

After editing:

1. Add or update tests.
2. Run targeted checks when feasible.
3. Do not claim tests pass unless actually run.
4. Summarize:
   - changed files,
   - behavior implemented,
   - validation commands run,
   - any remaining risks or TODOs.
5. Update `TASKS.md` only when a meaningful task is completed or re-scoped.

## Code Style

- Follow Ruff and mypy strict settings from `pyproject.toml`.
- Use Python 3.11 syntax.
- Keep imports sorted.
- Prefer clear names over clever abstractions.
- Avoid premature generalization.
- Prefer deterministic seeds in tests and training utilities.
- Do not manually edit `uv.lock`; update it through `uv`.
- Do not manually edit `dvc.lock`; update it through `dvc repro`.

## Layer Boundaries

### `src/flowtaxi/core/`

Configuration, logging, seeding, and small infrastructure helpers.

### `src/flowtaxi/data/`

Download, validation, geospatial preprocessing, schemas, and CLI entrypoints.

Allowed to use data/geospatial libraries.

### `src/flowtaxi/ml/`

Modeling, conditioning, datasets, training, evaluation, metrics, ODE solvers, sampling.

Never import:

- `fastapi`
- `streamlit`
- `services`
- `apps`

### `src/flowtaxi/serving/`

Serving adapters that are not themselves FastAPI apps:

- coordinate conversion,
- model registry,
- normalizer,
- serving schemas.

### `services/api/`

FastAPI app, routes, lifespan, HTTP concerns, Prometheus instrumentation.

### `apps/streamlit_app/`

Frontend only. Uses HTTP calls to the API. Must cache trajectory responses and keep the time slider client-side.

## Testing Expectations

Every meaningful implementation should include tests or a clear reason tests are deferred.

Minimum expectations by area:

- Conditioning: shape, dtype, invalid hours, periodicity.
- Network: output shape, finite outputs, invalid input shapes.
- ODE solver: Euler/midpoint/RK4 behavior on simple known vector fields.
- Normalizer: inverse transform and lon/lat conversion behavior.
- Schemas: invalid inputs rejected, response-size limits enforced.
- API: health, readiness, metadata, generation shape, reference points.
- Data preprocessing: coordinate-column checks, split logic, schema validation, train-only normalizer.
- UI: avoid model imports and preserve client-side slider behavior.

## Security and Reproducibility

- Never place secrets in source files.
- Never commit `.env`.
- Never commit Google credentials, W&B API keys, service account JSON, private keys, or tokens.
- Do not add generated data/model artifacts to Git.
- Prefer `safetensors` over pickle for model serving.
- Validate model SHA256 when loading production artifacts.
- Keep DVC and W&B responsibilities distinct:
  - DVC versions data/model artifacts and pipelines.
  - W&B tracks experiments, plots, metrics, and reports.

## Response Format When Working Interactively

For implementation tasks, respond with:

1. Plan
2. Files changed
3. Validation performed
4. Summary
5. Follow-up recommendations

For reviews, respond with:

1. Critical issues
2. Correctness issues
3. Architecture-boundary issues
4. Testing gaps
5. Suggested fixes

Be concise but complete.
