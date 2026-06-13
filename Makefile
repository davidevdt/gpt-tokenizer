install:
	uv sync

lint-and-format:
	uv run ruff format .
	uv run ruff check --fix .
	uv run mypy . 

test: 
	uv run pytest 