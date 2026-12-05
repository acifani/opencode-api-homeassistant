# Agent instructions

## Verification

- Run `make check` (lint, format check, ty, pytest) before calling a change done; CI runs the same targets.
- `make help` lists the other targets.

## Code comments

- A comment or docstring must say something the code cannot: why, an invariant, or an external fact.
- Delete comments that restate the code, and fix or delete stale ones.
- If a stale comment reveals a code problem, fix the code.
- A comment that justifies a hack is a bug: fix the hack, or raise it with the user.
- Keep short why-comments for non-obvious decisions where they apply.
