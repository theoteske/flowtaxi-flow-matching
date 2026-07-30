# FastAPI Service Instructions

This directory contains the HTTP API layer.

Rules:

- Load the model bundle once in FastAPI lifespan.
- Do not load model weights inside individual request handlers.
- Keep `/api/v1/generate` as a normal sync route unless the serving architecture changes.
- Use strict Pydantic response models from `flowtaxi.serving.schemas`.
- Convert generated normalized points to lon/lat before returning.
- Return the full trajectory once; the UI handles frame selection client-side.
- Do not run training, preprocessing, W&B sweeps, DVC operations, or Cloud deployment from request handlers.
