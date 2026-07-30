---
name: flowtaxi-debug-ci
description: >
  Use when the user asks to diagnose or fix a FlowTaxi CI failure, local quality
  failure, lint error, type-checking error, pytest failure, Docker build failure,
  or pre-commit failure.
---

# FlowTaxi Debug CI Skill

Use the user's current request or pasted logs as the failure input.

## Procedure

1. Identify the failing command.
2. Inspect only relevant files.
3. Explain the likely root cause.
4. Propose the smallest safe fix.
5. Apply the fix only if the user asked for implementation or the fix is clearly in scope.
6. Run the targeted failing command if feasible.
7. Report exactly what was run and what happened.

## Constraints

- Do not make broad unrelated refactors.
- Do not weaken tests to hide failures.
- Do not disable lint/type rules without a strong reason.
- Do not remove security checks.
- Do not change dependencies without approval.
- Do not run protected operations without approval.

## Output Format

Return:

1. Failing command
2. Root cause
3. Fix applied or proposed
4. Validation performed
5. Remaining risks
