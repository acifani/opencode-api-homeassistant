# Agent instructions

## Verification

- Run `make check` (lint, format check, ty, pytest) before calling a change done; CI runs the same targets.
- `make help` lists the other targets.
- Verify with mocked responses, not the live OpenCode API: live requests need a real key and cost money.
- Don't loosen a test, `make check` or CI to get a pass, because nothing else catches a bad change automatically. If a check looks wrong, say so instead.

## Releases

- Leave merging, version tags and releases to the maintainer: users install from releases, so a bad one reaches them directly.

## Code comments

- A comment or docstring must say something the code cannot: why, an invariant, or an external fact.
- Delete comments that restate the code, and fix or delete stale ones: a wrong comment misleads more than a missing one.
- If a stale comment reveals a code problem, fix the code.
- A comment that justifies a hack is a bug, because it makes the problem look settled: fix the hack, or raise it with the user.
- Keep short why-comments for non-obvious decisions where they apply.
