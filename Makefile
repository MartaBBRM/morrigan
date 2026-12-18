.DEFAULT_GOAL := gate
PYTHONS := 3.11 3.12 3.13 3.14 3.15

.PHONY: gate lint typecheck test format gate-matrix mutate install-hooks

## The single quality gate: identical everywhere it runs (pre-push hook, release).
gate: lint typecheck test

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -n auto --cov --cov-report=term-missing

format:
	uv run ruff check --fix .
	uv run ruff format .

## Run the test suite on every supported Python (before a release).
gate-matrix:
	@for v in $(PYTHONS); do \
		echo "== Python $$v =="; \
		UV_PROJECT_ENVIRONMENT=.venv-$$v uv run --python $$v pytest -n auto -q || exit 1; \
	done

## Mutation testing: a surviving mutant means a missing test (or dead code).
mutate:
	uv run mutmut run
	uv run mutmut results

install-hooks:
	uv run pre-commit install
