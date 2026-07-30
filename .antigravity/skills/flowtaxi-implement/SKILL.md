---
name: flowtaxi-implement
description: >
  Use when the user asks to implement a bounded FlowTaxi feature, fix, module,
  endpoint, test, or configuration change. This skill may edit files, add tests,
  and run targeted validation commands while respecting protected operations.
---

# FlowTaxi Implement Skill

Use the user's current request as the implementation task.

Follow `AGENTS.md` and `PRD.md` strictly.

## Before Editing

1. Inspect existing relevant files.
2. State a concise plan.
3. Identify architecture-boundary constraints.
4. Identify files expected to change.
5. Identify targeted validation commands.

## While Editing

- Keep the diff small and focused.
- Add or update tests for meaningful behavior.
- Preserve PRD architecture boundaries.
- Do not run protected operations without explicit approval.
- Do not invent metrics, benchmark values, W&B URLs, or live deployment URLs.
- Do not modify unrelated files.
- Do not manually edit `uv.lock`; update it through `uv`.
- Do not manually edit `dvc.lock`; update it through `dvc repro`.

## After Editing

1. Run targeted lint/type/test commands if feasible.
2. Report exactly which commands were run.
3. Do not claim tests passed unless they actually ran.
4. Summarize changed files and behavior.
5. Mention any remaining risks or TODOs.
6. Update `TASKS.md` only when a meaningful task is completed or re-scoped.

## Output Format

Return:

1. Plan
2. Files changed
3. Validation performed
4. Summary
5. Follow-up recommendations
