UV ?= uv
RUN := $(UV) run --no-sync
PYTEST_ARGS ?=

.DEFAULT_GOAL := help

.PHONY: help setup lint format format-check typecheck test check clean

help: ## List targets (default)
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install all dependency groups from uv.lock
	$(UV) sync --locked --all-groups

lint: setup ## Ruff lint
	$(RUN) ruff check .

format: setup ## Apply ruff fixes and formatting
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

format-check: setup ## Verify formatting without changing files
	$(RUN) ruff format --check .

typecheck: setup ## ty type check
	$(RUN) ty check

test: setup ## pytest (extra args via PYTEST_ARGS)
	$(RUN) pytest $(PYTEST_ARGS)

check: lint format-check typecheck test ## Everything CI runs

clean: ## Remove caches and coverage artifacts
	rm -rf .pytest_cache .ruff_cache .ty_cache .mypy_cache htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -f .coverage .coverage.* coverage.xml
