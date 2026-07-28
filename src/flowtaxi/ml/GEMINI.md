# ML Layer Instructions

This directory contains pure ML code.

Non-negotiable:

- Do not import FastAPI.
- Do not import Streamlit.
- Do not import from `services` or `apps`.
- Do not perform HTTP serving work here.
- Do not read `.env` here.
- Keep training/evaluation code reproducible and testable.

Allowed concerns:

- PyTorch model definitions.
- Conditional flow matching objective.
- Hour conditioning.
- Datasets and dataloaders.
- EMA.
- ODE solvers.
- Sampling.
- Metrics and evaluation utilities.
- W&B logging only inside training/evaluation entrypoints.

Important invariants:

- Train on normalized projected coordinates.
- Use cyclic hour conditioning.
- Preserve solver API shape: returned trajectory should be `(frames, n_samples, 2)`.
- Keep model loading for production in `src/flowtaxi/serving/model_registry.py`, not here.
