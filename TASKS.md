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
- [x] Implement training loop.
- [x] Save model as `safetensors`.
- [x] Save metadata with hashes.
- [x] Add ML unit tests.

## Phase 3 — Evaluation

- [x] Implement sliced Wasserstein distance.
- [x] Implement H3 Jensen-Shannon divergence.
- [x] Implement top-k hotspot recall.
- [x] Implement Gaussian baseline.
- [x] Implement KDE baseline.
- [x] Generate evaluation figures.
- [x] Write `reports/metrics.json`.

## Phase 4 — API Serving

- [x] Implement settings.
- [x] Implement coordinate normalizer.
- [x] Implement model registry.
- [x] Implement serving schemas.
- [x] Implement FastAPI app factory and lifespan.
- [x] Implement `/health`.
- [x] Implement `/ready`.
- [x] Implement `/api/v1/metadata`.
- [x] Implement `/api/v1/generate`.
- [x] Implement `/api/v1/reference`.
- [x] Add API contract tests.

## Phase 5 — Streamlit UI

- [x] Implement metadata fetch.
- [x] Implement controls and quality presets.
- [x] Implement cached trajectory generation.
- [x] Implement client-side time slider frame selection.
- [x] Implement generated-vs-actual toggle.
- [x] Add performance panel.
- [x] Add technical expander.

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
