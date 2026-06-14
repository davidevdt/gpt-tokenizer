.PHONY: install lint format test check

install:
	uv sync --group dev

format:
	uv run ruff format .

lint:
	uv run ruff check --fix .
	uv run mypy .

test:
	uv run pytest

check: format lint test