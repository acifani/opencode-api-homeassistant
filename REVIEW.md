# Review instructions

## What failure means here

Home Assistant users install this integration from its releases, with their own OpenCode key. Treat these as important:

- The API key, a prompt or provider error text reaches a log, an exception message, a repair or diagnostics.
- A request is sent that should have been refused, or is repeated without need. Requests cost the user money.
- An update breaks an existing setup: a changed `unique_id`, a changed stored config key, or a model replaced without the user choosing it.
- A pay-as-you-go feature becomes available on a Go profile, or Go chat skips the coding-use acknowledgment.
- A test, `make check` or CI is loosened so that a change passes.

## Look closest at

- `client.py` sends the key, `config_flow.py` stores it, and `diagnostics.py` must redact it.
- `manifest.json` decides what Home Assistant loads.
- `Makefile`, `pyproject.toml`, `.github/`, `tests/conftest.py` and `.claude/` decide what passes and what Claude may do.

## How to report

- Give the file and line, and the input or state that triggers the problem. If you can't show it in the code, leave it out or say it is unconfirmed.
- Skip what CI already checks: lint, formatting, types, translation keys and version numbers that don't match.
- Report at most five nits.
