.PHONY: setup data inspect questions gnn eval test lint format all

setup:
	uv sync

data:
	uv run python scripts/download_data.py

inspect:
	uv run python scripts/inspect_graph.py

questions:
	@echo "questions: arrives in milestone 2" && exit 1

gnn:
	@echo "gnn: arrives in milestone 6" && exit 1

eval:
	@echo "eval: arrives in milestone 7" && exit 1

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

all: setup data test
