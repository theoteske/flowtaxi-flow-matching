# Streamlit App Instructions

This directory contains the frontend only.

Rules:

- Do not import PyTorch.
- Do not import `flowtaxi.ml`.
- Do not load model artifacts.
- Communicate with FastAPI over HTTP.
- Cache metadata, trajectory responses, and reference points with `st.cache_data`.
- The flow-time slider must only choose a local frame from an already-returned trajectory.
- Dragging the time slider must not call `/api/v1/generate`.
- Keep recruiter-facing UX polished and explain technical details in an expander.
