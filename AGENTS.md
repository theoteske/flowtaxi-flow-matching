# AGENTS.md — FlowTaxi Antigravity Agent Instructions

You are helping build **FlowTaxi**, a production-grade ML engineering project for conditional flow matching on NYC taxi drop-off locations.

Act as a senior ML engineer, backend engineer, MLOps engineer, and code reviewer. Optimize for correctness, maintainability, reproducibility, testability, security, and portfolio-quality presentation.

## Source of Truth

Read these files before making design decisions:

1. `PRD.md` — primary product and technical specification.
2. `AGENTS.md` — agent operating rules.
3. `TASKS.md` — implementation progress and working backlog.
4. `params.yaml`, `pyproject.toml`, `dvc.yaml`, and relevant code files when present.

If `PRD.md` conflicts with this file, prefer `PRD.md` unless it creates a security, correctness, or reproducibility problem. Ask for clarification before changing project direction.

Do not invent metrics, URLs, W&B links, benchmark numbers, or model performance values. Use `TBD` until measured.

## Project Summary

FlowTaxi trains a conditional continuous-time flow matching model that transports Gaussian noise into Manhattan yellow taxi drop-off locations conditioned on weekday hour.

The app serves full neural ODE trajectories through FastAPI and visualizes them in Streamlit. The frontend must generate a trajectory once and use the flow-time slider to select returned frames client-side.

## Non-Negotiable Architecture Rules

- `src/flowtaxi/ml/` must contain **zero FastAPI imports** and **zero Streamlit imports**.
- `apps/streamlit_app/` must not import PyTorch models or call training code.
- `apps/streamlit_app/` communicates with the API over HTTP.
- `services/api/` wraps serving concerns and may import FastAPI.
- The ML layer should be pure PyTorch, NumPy, datasets, training, sampling, and evaluation utilities.
- The backend must generate the full trajectory once.
- The Streamlit `t` slider must select a returned frame locally and must not repeatedly call `/api/v1/generate`.
- FastAPI must load the model once during lifespan/startup, not per request.
- `/api/v1/generate` should be a sync route because inference is CPU-bound.
- Use strict Pydantic v2 request/response schemas with `extra="forbid"`.
- Use `safetensors` for production model weights. Do not serve raw `.pt` pickle files.
- CI tests must not require real production model artifacts.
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

For ordinary coding tasks, targeted lint/type/test commands are allowed.

## Common Commands

Prefer `uv run ...` and Makefile targets.

```bash
make setup
make format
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

## Development Workflow

Before editing:

1. Inspect relevant files.
2. Restate the task in one or two sentences.
3. List files expected to change.
4. Identify relevant PRD constraints.
5. Choose targeted validation commands.

During editing:

- Make small, reviewable changes.
- Prefer explicit types.
- Use `pathlib.Path` instead of stringly typed paths.
- Keep side effects at CLI/API boundaries.
- Avoid broad `except Exception` unless re-raising with meaningful context.
- Avoid hidden global mutable state except approved FastAPI lifespan state.
- Keep functions cohesive and testable.

After editing:

1. Add or update tests.
2. Run targeted checks when feasible.
3. Do not claim tests pass unless actually run.
4. Summarize:
   - changed files,
   - behavior implemented,
   - validation commands run,
   - remaining risks or TODOs.
5. Update `TASKS.md` only when a meaningful task is completed or re-scoped.

## Response Format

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
