---
name: flowtaxi-boundary-check
description: >
  Use when the user asks to check FlowTaxi architecture boundaries, import rules,
  serving/UI separation, safetensors usage, model loading behavior, or client-side
  trajectory-slider behavior.
---

# FlowTaxi Boundary Check Skill

Do not modify files unless explicitly asked.

## Verify

1. `src/flowtaxi/ml/` has no FastAPI imports.
2. `src/flowtaxi/ml/` has no Streamlit imports.
3. `src/flowtaxi/ml/` does not import from `services` or `apps`.
4. Streamlit app does not import PyTorch.
5. Streamlit app does not import `flowtaxi.ml`.
6. Streamlit app communicates with the API over HTTP.
7. UI time slider selects local frames and does not regenerate trajectories.
8. API loads the model through FastAPI lifespan/model registry.
9. API does not load model weights per request.
10. Production serving uses `safetensors`, not pickle.
11. CI tests do not require production artifacts.
12. Request/response schemas use strict Pydantic validation.
13. `/api/v1/generate` returns a full trajectory once.

## Suggested Inspection Commands

Use these when feasible:

```bash
grep -R "fastapi\|FastAPI" -n src/flowtaxi/ml || true
grep -R "streamlit\|st\." -n src/flowtaxi/ml || true
grep -R "import torch\|from torch" -n apps/streamlit_app || true
grep -R "flowtaxi.ml" -n apps/streamlit_app || true
grep -R "torch.load\|pickle.load\|joblib.load" -n src services apps || true
```

## Output Format

Return:

1. Boundary violations
2. Confirmed compliant areas
3. Risky patterns
4. Suggested fixes
