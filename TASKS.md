# FlowTaxi Task Board

This is the working implementation tracker for Gemini-assisted development.

`PRD.md` remains the source of truth. This file is a lightweight execution ledger, not a replacement for the PRD.

Status legend:

- `[ ]` not started
- `[~]` in progress
- `[x]` done
- `[!]` blocked or needs human decision

## Phase 0 — Bootstrap and Tooling

- [x] Create repository skeleton.
- [x] Add `pyproject.toml` with uv-managed extras.
- [x] Add `.env.example`.
- [x] Add `.gitignore`, `.dockerignore`, `.dvcignore`.
- [x] Add pre-commit config.
- [x] Add Makefile.
- [x] Initialize DVC.
- [ ] Add initial CI workflow.

## Phase 1 — Data Pipeline

- [x] Implement TLC trip download.
- [x] Implement taxi zone download.
- [x] Validate coordinate-level columns.
- [x] Implement geospatial preprocessing.
- [x] Implement Manhattan filtering.
- [x] Implement temporal train/val/test split.
- [x] Fit train-only coordinate normalizer.
- [x] Save processed parquet, normalizer, reference points, and stats.
- [x] Add preprocessing tests.

## Phase 2 — ML Core

- [x] Implement hour conditioning.
- [x] Implement vector field network.
- [x] Implement ODE solvers.
- [x] Implement dataset/dataloader.
- [x] Implement EMA.
- [~] Implement training loop.
- [~] Save model as `safetensors`.
- [~] Save metadata with hashes.
- [x] Add ML unit tests.

## Phase 3 — Evaluation

- [x] Implement sliced Wasserstein distance.
- [x] Implement H3 Jensen-Shannon divergence.
- [x] Implement top-k hotspot recall.
- [x] Implement Gaussian baseline.
- [x] Implement KDE baseline.
- [~] Generate evaluation figures.
- [~] Write `reports/metrics.json`.

## Phase 4 — API Serving

- [ ] Implement settings.
- [ ] Implement coordinate normalizer.
- [ ] Implement model registry.
- [ ] Implement serving schemas.
- [ ] Implement FastAPI app factory and lifespan.
- [ ] Implement `/health`.
- [ ] Implement `/ready`.
- [ ] Implement `/api/v1/metadata`.
- [ ] Implement `/api/v1/generate`.
- [ ] Implement `/api/v1/reference`.
- [ ] Add API contract tests.

## Phase 5 — Streamlit UI

- [ ] Implement metadata fetch.
- [ ] Implement controls and quality presets.
- [ ] Implement cached trajectory generation.
- [ ] Implement client-side time slider frame selection.
- [ ] Implement generated-vs-actual toggle.
- [ ] Add performance panel.
- [ ] Add technical expander.

## Phase 6 — Docker, CI/CD, Deployment

- [ ] Add API Dockerfile.
- [ ] Add Streamlit Dockerfile.
- [ ] Add Docker Compose.
- [ ] Add deploy workflow.
- [ ] Configure GCP Artifact Registry.
- [ ] Configure Workload Identity Federation.
- [ ] Deploy API to Cloud Run.
- [ ] Deploy UI to Cloud Run.
- [ ] Run smoke tests.
- [ ] Benchmark latency.

## Phase 7 — Portfolio Polish

- [ ] Finalize README.
- [ ] Add model card.
- [ ] Add data card.
- [ ] Add demo GIF.
- [ ] Add W&B report link.
- [ ] Add live demo link.
- [ ] Add API docs link.
- [ ] Fill real metric tables.
- [ ] Fill real latency tables.
