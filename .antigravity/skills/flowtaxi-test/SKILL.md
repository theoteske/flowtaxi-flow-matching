---
name: flowtaxi-test
description: >
  Use when the user asks to add, repair, design, or run tests for a FlowTaxi
  component. Prefer deterministic synthetic fixtures and avoid production data
  or production model artifacts.
---

# FlowTaxi Test Skill

Use the user's current request as the test target.

## Requirements

- Use `pytest`.
- Prefer deterministic synthetic fixtures.
- Do not depend on production data.
- Do not depend on production model artifacts.
- For API tests, use a temporary tiny model bundle.
- For ML tests, check shapes, finite outputs, invalid inputs, and simple known cases.
- Add tests close to the behavior being implemented.
- Run targeted tests if feasible and report exact commands.

## Expected Coverage by Area

- Conditioning:
  - shape
  - dtype/device behavior
  - invalid hours
  - cyclic behavior
- Network:
  - output shape
  - finite outputs
  - invalid input shapes
- ODE solver:
  - Euler/midpoint/RK4 behavior on constant or simple linear vector fields
  - returned trajectory shape
- Normalizer:
  - normalized-to-projected transform
  - lon/lat conversion behavior with simple fixtures
- Schemas:
  - invalid inputs rejected
  - response-size limits enforced
- API:
  - `/health`
  - `/ready`
  - `/api/v1/metadata`
  - `/api/v1/generate`
  - `/api/v1/reference`
- Data preprocessing:
  - coordinate-column checks
  - temporal split logic
  - train-only normalizer
  - processed schema
- UI:
  - no PyTorch/model imports
  - trajectory response cached
  - time slider selects local frames

## Output Format

Return:

1. Test plan
2. Files changed
3. Tests added or repaired
4. Validation commands run
5. Remaining testing gaps
