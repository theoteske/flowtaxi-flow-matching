# FlowTaxi Improvement PRD — OT-CFM, DOPRI5, and Solver Pareto Benchmarking

## 1. Purpose

This PRD specifies an incremental improvement release for the already functional FlowTaxi repository.

The release adds three modular capabilities:

1. Hour-grouped, chunked minibatch OT-CFM for training.
2. Optional `dopri5` adaptive ODE solving for custom inference.
3. Solver Pareto benchmarking across one or more supplied model directories, with optional Streamlit asset export.

The existing FlowTaxi product remains intact: a FastAPI backend serves full trajectories, and the Streamlit frontend selects returned trajectory frames client-side with its flow-time slider.

Each phase is independently shippable. After every phase, the repository must remain testable, deployable, and backward compatible with existing production model artifacts.

---

## 2. Baseline Invariants

The following existing architecture rules remain mandatory:

- `src/flowtaxi/ml/` must not import FastAPI or Streamlit.
- `apps/streamlit_app/` must not import PyTorch models or `flowtaxi.ml`.
- The Streamlit app communicates with the API over HTTP.
- FastAPI loads the model once during lifespan/startup.
- `/api/v1/generate` remains a synchronous route.
- The backend returns a full trajectory once per generation request.
- The Streamlit `t` slider only selects an already-returned local frame.
- Production model weights are loaded from `safetensors`.
- CI and tests must not require real production model artifacts.
- `reports/metrics.json` remains reserved for model evaluation metrics and must not be overwritten by solver benchmarking.

---

## 3. Release Phases

This improvement release has three phases:

1. **Phase 1 — Hour-Grouped Chunked Minibatch OT-CFM**
2. **Phase 2 — Optional DOPRI5 Adaptive Solver**
3. **Phase 3 — Solver Pareto Benchmarking and Optional Streamlit Asset Export**

Each phase must preserve a deployable repository state before the next phase begins.

---

## 4. Phase 1 — Hour-Grouped Chunked Minibatch OT-CFM

### 4.1 Goal

Improve the conditional flow matching training objective by supporting minibatch optimal-transport coupling between Gaussian source samples and target taxi coordinates.

Because FlowTaxi is conditioned on weekday hour, OT pairing must occur within target-hour groups rather than globally across mixed-hour batches.

### 4.2 New ML Modules

Add the following pure-ML modules:

- `src/flowtaxi/ml/coupling.py`
- `src/flowtaxi/ml/flow_matching.py`

These modules must remain independent of data loading, FastAPI, and Streamlit.

OT logic must not be placed in `dataset.py`.

### 4.3 Coupling Requirements

`coupling.py` must provide minibatch source-target pairing utilities with these properties:

- Accept paired tensors `x0` and `x1` with shape `(batch, dim)`.
- Leave target samples `x1` unchanged.
- Return a reordered `x0` so each target is paired with a lower-cost source sample.
- Support optional integer or categorical `labels`.
- When labels are provided, perform matching independently inside each label group.
- For FlowTaxi training, labels are the target `dropoff_hour` values when hour-grouped OT is enabled.
- Split large label groups into deterministic chunks.
- Never run full-batch Hungarian matching over the entire batch when the group exceeds `ot_max_group_size`.
- Ensure no Hungarian assignment is larger than `ot_max_group_size`.
- Support at least two coupling methods:
  - `hungarian`
  - `greedy`
- Import `scipy.optimize.linear_sum_assignment` lazily and only inside the Hungarian path.
- Provide a deterministic greedy fallback that does not require SciPy.
- Validate tensor shapes, label lengths, non-empty batches, positive chunk sizes, and supported method names.
- Preserve input tensor dtype and device in returned tensors.
- Expose simple transport-cost helpers for tests and diagnostics.

### 4.4 Flow Matching Batch Helper

`flow_matching.py` must provide a helper that constructs one training batch for conditional flow matching.

The helper must:

- Accept normalized target coordinates `x1`.
- Optionally accept hour labels.
- Sample Gaussian source coordinates `x0`.
- Apply either independent coupling or OT coupling.
- Sample continuous flow times `t` uniformly on `[0, 1]`.
- Produce interpolants `x_t`.
- Produce target velocities `x1 - x0`.
- Return a structured object containing at least:
  - `x_t`
  - `t`
  - `target_velocity`
  - `x0`
  - `x1`
- Support deterministic generation through an optional PyTorch generator when provided.

### 4.5 Training Integration

Update training so the training objective uses the flow matching helper instead of constructing `x0`, `t`, `x_t`, and target velocities inline.

Training must support these configuration options under `train.flow_matching` in `params.yaml`:

| Key | Allowed values | Required default |
|---|---|---|
| `coupling` | `independent`, `ot` | `ot` |
| `ot_group_by_hour` | boolean | `true` |
| `ot_max_group_size` | positive integer | `256` |
| `ot_method` | `hungarian`, `greedy` | `hungarian` |

Training and validation loss construction must use the same configured flow matching mode unless a future PRD explicitly separates them.

When OT coupling is enabled and `ot_group_by_hour` is true, the training loop must pass `dropoff_hour` labels into the helper.

### 4.6 Metadata Requirements

Model export metadata must include the effective flow matching configuration.

The serving model constructor configuration must not be changed by this phase.

Existing production artifacts without a `flow_matching` metadata section must remain loadable.

If the exported model was trained with OT coupling, metadata may identify the model type as an OT rectified flow variant. Otherwise, the existing model type remains valid.

### 4.7 Tests

Add or update tests covering:

- Coupling reduces cost on simple deterministic examples.
- Hungarian coupling works when SciPy is available.
- Greedy coupling works without requiring SciPy.
- Grouped coupling respects labels and does not match across label groups.
- Chunking handles groups larger than the configured maximum.
- Invalid tensor shapes, empty batches, invalid labels, invalid method names, and invalid chunk sizes are rejected.
- Flow matching helper returns correct shapes.
- Flow matching target velocity equals `x1 - x0`.
- OT and independent flow matching modes both work.
- ML-layer import boundaries remain intact.

### 4.8 Phase 1 Deployability Checkpoint

After Phase 1:

- Existing API behavior remains unchanged.
- Existing Streamlit behavior remains unchanged.
- Existing production model artifacts remain loadable.
- The repository can still build API and Streamlit Docker images.
- The training pipeline can train either independent CFM or OT-CFM based on config.
- Unit tests for the new ML modules pass.
- Full repository quality checks pass.

---

## 5. Phase 2 — Optional DOPRI5 Adaptive Solver

### 5.1 Goal

Add `dopri5` as an optional adaptive ODE solver while preserving existing fixed-step solver behavior and UI quality presets.

`dopri5` must be available only through custom solver selection in the Streamlit UI. It must not become a default preset.

### 5.2 Solver Requirements

Extend `src/flowtaxi/ml/ode_solver.py` to support:

- Existing fixed-step solvers:
  - `euler`
  - `midpoint`
  - `rk4`
- New adaptive solver:
  - `dopri5`

The existing `solve_flow_ode` public helper must remain backward compatible and continue returning only the trajectory tensor.

Add a richer solver entrypoint that returns:

- trajectory tensor,
- number of function evaluations,
- accepted internal steps,
- rejected internal steps.

For fixed-step solvers:

- `euler` uses one vector-field evaluation per step.
- `midpoint` uses two vector-field evaluations per step.
- `rk4` uses four vector-field evaluations per step.
- rejected steps are zero.

For `dopri5`:

- Implement Dormand-Prince 4(5) adaptive integration.
- Use `atol` and `rtol` to control adaptive error.
- Use a scalar batch error criterion suitable for batched inference.
- Track model function evaluations.
- Track accepted and rejected internal steps.
- Enforce `max_adaptive_steps`.
- Raise clear errors for invalid tolerances, invalid step limits, non-finite error estimates, or step-size underflow.

### 5.3 Uniform Output Grid Contract

All solvers, including `dopri5`, must return frames on the same uniform output grid contract:

- `steps` defines the number of output-grid intervals over `[0, 1]`.
- `trajectory_stride` controls which output-grid frames are returned.
- The initial frame at `t = 0` is always returned.
- The final frame at `t = 1` is always returned.
- Returned frame count must remain consistent with existing response-size validation.

Adaptive internal steps must not alter the Streamlit slider contract.

### 5.4 Sampling Configuration

Add adaptive solver defaults under `sample` in `params.yaml`:

| Key | Required default |
|---|---:|
| `dopri5_atol` | `0.0001` |
| `dopri5_rtol` | `0.001` |
| `max_adaptive_steps` | `1024` |

These values are defaults, not quality presets.

### 5.5 Serving Schema Requirements

Update serving schemas so `dopri5` is a valid solver.

`GenerateRequest` must include:

- `atol`
- `rtol`
- `max_adaptive_steps`

These fields must have safe defaults and strict validation.

The response-size validator must still bound returned trajectory size.

For `dopri5`, validation must reject requests where `max_adaptive_steps` is too small to produce the requested output frames.

`InferenceMetadata` must include optional fields:

- `nfe`
- `accepted_steps`
- `rejected_steps`
- `atol`
- `rtol`

Fixed-step solvers may report `nfe`, accepted steps, and rejected steps. Adaptive tolerances should be populated only when meaningful for adaptive solving.

### 5.6 API Requirements

Update `/api/v1/generate` to use the richer solver entrypoint.

The route must:

- remain synchronous,
- continue loading the model only through lifespan state,
- preserve existing request compatibility,
- return the full trajectory once,
- convert normalized coordinates to lon/lat exactly as before,
- include solver statistics in metadata.

Update `/api/v1/metadata` so:

- `dopri5` appears in the solver list,
- adaptive solver limits are exposed,
- adaptive solver defaults are exposed,
- default solver remains `midpoint`.

### 5.7 Streamlit Requirements

The Streamlit app must preserve existing presets:

| Preset | Solver | Steps |
|---|---|---:|
| Fast | `midpoint` | `48` |
| High quality | `rk4` | `64` |

`dopri5` must appear only under Custom solver controls.

When Custom `dopri5` is selected, the UI must show controls for:

- absolute tolerance,
- relative tolerance,
- maximum adaptive internal steps.

These controls must not appear for fixed-step solvers.

The API payload must include solver settings, sample count, output-grid steps, trajectory stride, seed, and adaptive parameters. The flow-time slider value must not be part of the API payload.

The performance panel must display solver statistics when present, including NFE and accepted/rejected steps.

### 5.8 Tests

Add or update tests covering:

- `dopri5` on a constant vector field.
- `dopri5` on a simple linear vector field with known analytical behavior.
- Backward compatibility of `solve_flow_ode`.
- Solver statistics for fixed and adaptive solvers.
- Invalid adaptive tolerances and step limits.
- Schema acceptance of `dopri5`.
- Schema rejection of invalid adaptive requests.
- `/api/v1/metadata` includes `dopri5`.
- `/api/v1/generate` returns correct shape and metadata for `dopri5`.
- Streamlit does not import PyTorch or `flowtaxi.ml`.
- Streamlit slider remains client-side.

### 5.9 Phase 2 Deployability Checkpoint

After Phase 2:

- Existing fixed-step API requests still work.
- Existing Streamlit presets are unchanged.
- `dopri5` works through API and Custom UI controls.
- Existing production model artifacts remain loadable.
- API and Streamlit Docker images build.
- Full repository quality checks pass.
- No serving path enables `torch.compile` by default.

---

## 6. Phase 3 — Solver Pareto Benchmarking and Optional Streamlit Asset Export

### 6.1 Goal

Add a reproducible local benchmarking script for latency-quality tradeoffs across ODE solvers, step counts, hours, and one or more supplied model directories.

The benchmark must compare model directories explicitly supplied by the caller. It must not pretend to compare independent CFM versus OT-CFM from a single trained artifact.

### 6.2 Normalizer Requirements

Extend the coordinate normalizer with reverse transforms needed by benchmarking:

- lon/lat to projected coordinates,
- projected coordinates to normalized coordinates,
- lon/lat to normalized coordinates.

Existing normalized-to-projected and normalized-to-lonlat behavior must remain unchanged.

Normalizer methods must validate that input arrays have final dimension size 2.

Transformer initialization should avoid repeated expensive construction during repeated conversions.

### 6.3 Benchmark Script Requirements

Add `scripts/benchmark_solvers.py`.

The script must:

- accept zero or more repeated `--model LABEL=PATH` arguments,
- default to a single model labeled `FlowTaxi` at `models/production` when no model is supplied,
- validate model spec format,
- load each model directory using the existing serving model registry,
- use the model directory’s own normalizer and reference points,
- benchmark one or more hours,
- benchmark one or more solvers,
- benchmark one or more output-grid step counts,
- support fixed-step solvers and `dopri5`,
- record latency,
- record NFE,
- record accepted and rejected steps,
- compute sliced Wasserstein distance against held-out reference points,
- compute H3 Jensen-Shannon divergence,
- compute top-20 H3 hotspot recall,
- aggregate summary rows over benchmarked hours,
- produce a Pareto-style latency-quality figure,
- fail clearly if required model artifacts or reference points are missing.

The script must not overwrite `reports/metrics.json`.

### 6.4 Benchmark Outputs

Default outputs are:

- `reports/solver_benchmark.json`
- `reports/figures/solver_pareto.png`

The JSON output must include at least:

- generation timestamp,
- benchmark settings,
- per-run records,
- aggregated summary rows.

Per-run records must include at least:

- model label,
- model directory,
- solver,
- steps,
- hour,
- latency,
- NFE,
- accepted steps,
- rejected steps,
- sliced Wasserstein distance,
- H3 Jensen-Shannon divergence,
- top-20 H3 recall.

Summary rows must aggregate over hours by model label, solver, and step count.

### 6.5 Model Comparison Semantics

Independent-vs-OT comparisons require separate trained model directories.

The benchmark script must not infer coupling type or synthesize coupling comparisons from a single model artifact.

Model labels are supplied through CLI model specs and must be reflected exactly in output records and plots.

### 6.6 Optional Benchmark Flags

The script may expose flags for:

- device,
- torch thread count,
- random seed,
- number of samples,
- trajectory stride,
- adaptive tolerances,
- maximum adaptive steps,
- H3 resolution,
- sliced Wasserstein projection count,
- disabling warmup,
- compiling the model for benchmarking only.

`torch.compile` must remain disabled by default and must not be enabled in serving.

### 6.7 Optional Streamlit Asset Export

When an explicit copy/export flag is used, the script may copy lightweight assets to:

- `apps/streamlit_app/assets/solver_benchmark.json`
- `apps/streamlit_app/assets/solver_pareto.png`

The Streamlit app may display these assets in the Technical Details expander when they exist.

If assets are absent, the Streamlit app must continue to work and should display a graceful informational message rather than failing.

### 6.8 Tests

Add or update tests covering:

- normalizer reverse transforms,
- normalizer input validation,
- benchmark CLI parser behavior,
- repeated model spec parsing,
- invalid model spec rejection,
- summary aggregation on synthetic records,
- Pareto helper behavior on synthetic records,
- script help invocation,
- no writes to `reports/metrics.json`,
- Streamlit behavior when benchmark assets are absent.

Tests must not require production model artifacts or full benchmark execution.

### 6.9 Phase 3 Deployability Checkpoint

After Phase 3:

- Existing API and Streamlit generation behavior still works.
- Solver benchmark outputs are separate from model evaluation metrics.
- Missing benchmark assets do not break the UI.
- Optional benchmark assets can be displayed by the UI when present.
- API and Streamlit Docker images build.
- Full repository quality checks pass.
- The repository remains deployable without running benchmarks.

---

## 7. Cross-Phase Acceptance Criteria

The release is complete when:

- OT-CFM training support is implemented with hour-grouped, chunked minibatch coupling.
- Training can be configured for either independent or OT coupling.
- Flow matching configuration is recorded in model metadata.
- `dopri5` is available through API and Custom UI controls.
- Fast and High quality presets remain unchanged.
- The API returns solver statistics in metadata.
- All solvers return trajectories on the uniform output-grid contract.
- The Streamlit `t` slider remains client-side.
- Solver Pareto benchmarking writes only solver benchmark artifacts.
- Optional UI benchmark assets are displayed only when present.
- `torch.compile` is not enabled in serving by default.
- `src/flowtaxi/ml/` remains free of FastAPI and Streamlit imports.
- CI tests do not depend on production data or production model artifacts.
- Full quality checks pass.
