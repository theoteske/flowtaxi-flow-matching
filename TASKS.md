# FlowTaxi Improvement Task Board

Implementation tracker for the FlowTaxi improvement release.

`PRD.md` is the source of truth. This file tracks execution status only.

Status legend:

- `[ ]` not started
- `[~]` in progress
- `[x]` done
- `[!]` blocked or needs decision

---

## Phase 1 — Hour-Grouped Chunked Minibatch OT-CFM

Repository must remain functional and deployable after this phase.

### Pure ML Coupling Support

- [ ] Add `src/flowtaxi/ml/coupling.py`.
- [ ] Implement minibatch OT coupling with optional labels.
- [ ] Ensure OT matching is performed within label groups when labels are provided.
- [ ] Add deterministic chunking with `ot_max_group_size`.
- [ ] Ensure no full-batch Hungarian matching is used for oversized groups.
- [ ] Add Hungarian method with lazy SciPy import.
- [ ] Add deterministic greedy fallback method.
- [ ] Add transport-cost helper utilities.
- [ ] Validate tensor shapes, labels, methods, and chunk sizes.
- [ ] Keep coupling code out of `dataset.py`.

### Flow Matching Helper

- [ ] Add `src/flowtaxi/ml/flow_matching.py`.
- [ ] Add structured flow matching training batch return type.
- [ ] Support independent coupling.
- [ ] Support OT coupling.
- [ ] Support hour labels for grouped OT.
- [ ] Sample Gaussian source points, flow times, interpolants, and target velocities.
- [ ] Support optional PyTorch generator for deterministic tests.

### Training Integration

- [ ] Add `train.flow_matching` settings to `params.yaml`.
- [ ] Set default coupling to `ot`.
- [ ] Set default `ot_group_by_hour` to `true`.
- [ ] Set default `ot_max_group_size` to `256`.
- [ ] Set default `ot_method` to `hungarian`.
- [ ] Update `src/flowtaxi/ml/train.py` to use the flow matching helper.
- [ ] Pass `dropoff_hour` labels when grouped OT is enabled.
- [ ] Apply configured flow matching mode consistently in validation loss construction.
- [ ] Preserve serving `model_config` constructor fields.
- [ ] Add flow matching config to exported `metadata.json`.
- [ ] Preserve loading compatibility for existing metadata without flow matching config.

### Tests

- [ ] Add `tests/test_coupling.py`.
- [ ] Add `tests/test_flow_matching.py`.
- [ ] Test greedy coupling on deterministic examples.
- [ ] Test Hungarian coupling when SciPy is available.
- [ ] Test label-grouped matching does not cross groups.
- [ ] Test chunked matching for groups larger than max chunk size.
- [ ] Test invalid coupling inputs are rejected.
- [ ] Test flow matching helper shapes.
- [ ] Test target velocity equals `x1 - x0`.
- [ ] Test independent and OT flow matching modes.
- [ ] Verify ML import boundaries remain intact.

### Phase 1 Checkpoint

- [ ] Existing API tests still pass.
- [ ] Existing Streamlit behavior is unchanged.
- [ ] Existing production model artifacts remain loadable.
- [ ] API Docker image builds.
- [ ] Streamlit Docker image builds.
- [ ] Full quality checks pass.

---

## Phase 2 — Optional DOPRI5 Adaptive Solver

Repository must remain functional and deployable after this phase.

### ML Solver

- [ ] Add `dopri5` to the internal solver enum.
- [ ] Add solver result/statistics return types.
- [ ] Add `solve_flow_ode_with_info`.
- [ ] Keep `solve_flow_ode` backward compatible.
- [ ] Preserve Euler behavior.
- [ ] Preserve midpoint behavior.
- [ ] Preserve RK4 behavior.
- [ ] Add fixed-solver NFE accounting.
- [ ] Implement Dormand-Prince 4(5) adaptive solving.
- [ ] Add `atol` validation.
- [ ] Add `rtol` validation.
- [ ] Add `max_adaptive_steps` validation.
- [ ] Track NFE.
- [ ] Track accepted steps.
- [ ] Track rejected steps.
- [ ] Return adaptive trajectories on the same uniform output-grid contract.
- [ ] Raise clear errors for non-finite errors, step underflow, or exceeded adaptive step limits.

### Sampling Configuration

- [ ] Add `sample.dopri5_atol` to `params.yaml`.
- [ ] Add `sample.dopri5_rtol` to `params.yaml`.
- [ ] Add `sample.max_adaptive_steps` to `params.yaml`.

### Serving Schemas

- [ ] Add `dopri5` to public serving solver enum.
- [ ] Add `atol` to `GenerateRequest`.
- [ ] Add `rtol` to `GenerateRequest`.
- [ ] Add `max_adaptive_steps` to `GenerateRequest`.
- [ ] Preserve strict Pydantic validation.
- [ ] Preserve returned trajectory size validation.
- [ ] Reject invalid adaptive tolerance values.
- [ ] Reject adaptive requests with too few maximum adaptive steps.
- [ ] Add optional `nfe` to `InferenceMetadata`.
- [ ] Add optional `accepted_steps` to `InferenceMetadata`.
- [ ] Add optional `rejected_steps` to `InferenceMetadata`.
- [ ] Add optional adaptive tolerance metadata fields.

### API Integration

- [ ] Update `/api/v1/generate` to call `solve_flow_ode_with_info`.
- [ ] Preserve synchronous `/api/v1/generate`.
- [ ] Preserve FastAPI lifespan model loading.
- [ ] Preserve normalized-to-lonlat conversion behavior.
- [ ] Return solver statistics in response metadata.
- [ ] Add `dopri5` to `/api/v1/metadata` solvers.
- [ ] Add adaptive solver limits to `/api/v1/metadata`.
- [ ] Add adaptive solver defaults to `/api/v1/metadata`.
- [ ] Keep default solver as `midpoint`.

### Streamlit Integration

- [ ] Keep Fast preset as midpoint with 48 steps.
- [ ] Keep High quality preset as RK4 with 64 steps.
- [ ] Add `dopri5` only under Custom solver selection.
- [ ] Show adaptive tolerance controls only for Custom `dopri5`.
- [ ] Show max adaptive step control only for Custom `dopri5`.
- [ ] Include adaptive parameters in API payload.
- [ ] Ensure flow-time slider value is not included in API payload.
- [ ] Display NFE when present.
- [ ] Display accepted and rejected step counts when present.
- [ ] Preserve client-side trajectory frame selection.

### Tests

- [ ] Add DOPRI5 constant-vector-field test.
- [ ] Add DOPRI5 linear-vector-field test.
- [ ] Test backward compatibility of `solve_flow_ode`.
- [ ] Test fixed-solver statistics.
- [ ] Test adaptive-solver statistics.
- [ ] Test invalid adaptive parameters.
- [ ] Update schema tests for `dopri5`.
- [ ] Update API contract tests for `dopri5`.
- [ ] Verify `/api/v1/metadata` includes `dopri5`.
- [ ] Verify Streamlit does not import PyTorch.
- [ ] Verify Streamlit does not import `flowtaxi.ml`.

### Phase 2 Checkpoint

- [ ] Existing fixed-step API requests still pass.
- [ ] Existing Streamlit presets are unchanged.
- [ ] DOPRI5 API generation returns expected trajectory shape.
- [ ] DOPRI5 UI controls work only under Custom.
- [ ] Existing production model artifacts remain loadable.
- [ ] API Docker image builds.
- [ ] Streamlit Docker image builds.
- [ ] No serving path enables `torch.compile` by default.
- [ ] Full quality checks pass.

---

## Phase 3 — Solver Pareto Benchmarking and Optional Streamlit Asset Export

Repository must remain functional and deployable after this phase.

### Normalizer Extensions

- [ ] Add lon/lat to projected coordinate transform.
- [ ] Add projected to normalized coordinate transform.
- [ ] Add lon/lat to normalized coordinate transform.
- [ ] Preserve existing normalized to projected transform.
- [ ] Preserve existing normalized to lon/lat transform.
- [ ] Validate input array final dimension.
- [ ] Avoid repeated transformer construction during repeated conversions.

### Benchmark Script

- [ ] Add `scripts/benchmark_solvers.py`.
- [ ] Support repeated `--model LABEL=PATH` arguments.
- [ ] Default to `FlowTaxi=models/production` when no model is supplied.
- [ ] Validate model spec format.
- [ ] Load models through the existing model registry.
- [ ] Use each model directory’s own normalizer.
- [ ] Use each model directory’s own reference points.
- [ ] Support configurable hours.
- [ ] Support configurable solver list.
- [ ] Support configurable step-count list.
- [ ] Support configurable sample count.
- [ ] Support configurable trajectory stride.
- [ ] Support adaptive tolerance flags.
- [ ] Support configurable max adaptive steps.
- [ ] Support configurable H3 resolution.
- [ ] Support configurable sliced Wasserstein projection count.
- [ ] Support configurable device.
- [ ] Support configurable torch thread count.
- [ ] Add optional benchmark-only model compilation flag.
- [ ] Keep model compilation disabled by default.
- [ ] Add optional warmup control.
- [ ] Fail clearly when required artifacts are missing.

### Benchmark Metrics and Outputs

- [ ] Measure latency per model, solver, step count, and hour.
- [ ] Record NFE.
- [ ] Record accepted steps.
- [ ] Record rejected steps.
- [ ] Compute sliced Wasserstein distance.
- [ ] Compute H3 Jensen-Shannon divergence.
- [ ] Compute top-20 H3 hotspot recall.
- [ ] Aggregate summary rows over hours.
- [ ] Produce `reports/solver_benchmark.json`.
- [ ] Produce `reports/figures/solver_pareto.png`.
- [ ] Ensure `reports/metrics.json` is never overwritten.
- [ ] Ensure model labels in outputs match supplied labels exactly.
- [ ] Do not infer independent-vs-OT comparison from a single model artifact.

### Optional Streamlit Asset Export

- [ ] Add optional copy/export behavior for UI assets.
- [ ] Copy benchmark JSON to `apps/streamlit_app/assets/solver_benchmark.json` only when requested.
- [ ] Copy Pareto figure to `apps/streamlit_app/assets/solver_pareto.png` only when requested.
- [ ] Ensure copied assets are lightweight enough for the frontend image.

### Streamlit Display

- [ ] Display solver Pareto figure in Technical Details when asset exists.
- [ ] Display solver benchmark summary table when asset exists.
- [ ] Show graceful message when benchmark assets are absent.
- [ ] Preserve app startup when asset directory is absent.
- [ ] Preserve trajectory generation behavior.
- [ ] Preserve client-side flow-time slider behavior.

### Tests

- [ ] Update normalizer tests for reverse transforms.
- [ ] Test normalizer input validation.
- [ ] Add benchmark parser tests.
- [ ] Test repeated model spec parsing.
- [ ] Test invalid model spec rejection.
- [ ] Test benchmark summary aggregation on synthetic records.
- [ ] Test Pareto helper behavior on synthetic records.
- [ ] Test benchmark script help invocation.
- [ ] Test benchmark code does not overwrite `reports/metrics.json`.
- [ ] Test Streamlit asset-absent behavior where feasible.
- [ ] Ensure benchmark tests do not require production artifacts.
- [ ] Ensure benchmark tests do not run full benchmark workloads.

### Phase 3 Checkpoint

- [ ] Existing API behavior still works.
- [ ] Existing Streamlit generation behavior still works.
- [ ] Missing benchmark assets do not break Streamlit.
- [ ] Optional benchmark assets display when present.
- [ ] Solver benchmark artifacts are separate from evaluation metrics.
- [ ] API Docker image builds.
- [ ] Streamlit Docker image builds.
- [ ] Full quality checks pass.
- [ ] Repository remains deployable without running benchmarks.

---

## Final Release Checklist

- [ ] Phase 1 checkpoint complete.
- [ ] Phase 2 checkpoint complete.
- [ ] Phase 3 checkpoint complete.
- [ ] `src/flowtaxi/ml/` has no FastAPI imports.
- [ ] `src/flowtaxi/ml/` has no Streamlit imports.
- [ ] Streamlit has no PyTorch imports.
- [ ] Streamlit has no `flowtaxi.ml` imports.
- [ ] API model loading remains lifespan-based.
- [ ] `/api/v1/generate` returns full trajectories once.
- [ ] Streamlit `t` slider remains client-side.
- [ ] Production serving still uses `safetensors`.
- [ ] `reports/metrics.json` is untouched by solver benchmarking.
- [ ] `torch.compile` is not enabled in serving by default.
- [ ] CI tests do not require production artifacts.
- [ ] Full quality checks pass.
