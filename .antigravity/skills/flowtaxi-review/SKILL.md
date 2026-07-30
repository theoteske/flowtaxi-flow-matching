---
name: flowtaxi-review
description: >
  Use when the user asks to review current changes, a diff, a pull request, or
  repository state for FlowTaxi correctness, architecture compliance, testing,
  security, reproducibility, or PRD alignment.
---

# FlowTaxi Review Skill

Do not modify files unless the user explicitly asks for fixes.

Review the current uncommitted changes or specified files.

## Focus Areas

1. PRD compliance
2. Architecture-boundary violations
3. ML/data leakage issues
4. API contract correctness
5. Pydantic validation strictness
6. Test coverage
7. Security, secrets, and large-file risks
8. Reproducibility and DVC/W&B hygiene
9. Docker/CI/deployment correctness when relevant
10. Recruiter-facing README/docs claims when relevant

## Review Rules

- Prioritize correctness and security issues.
- Be concrete: name files, functions, endpoints, or tests.
- Do not invent performance or metric values.
- Distinguish blocking issues from suggestions.
- Prefer small, actionable fixes.

## Output Format

Return:

1. Critical issues
2. Correctness issues
3. Architecture-boundary issues
4. Testing gaps
5. Security/reproducibility risks
6. Suggested fixes
