.PHONY: setup data inspect questions pilot jaeger gnn eval test lint format all

setup:
	uv sync

data:
	uv run python scripts/download_data.py

inspect:
	uv run python scripts/inspect_graph.py

questions:
	uv run python -m kgagent.questions.generate

pilot:
	uv run python -m kgagent.eval.run --baselines B0 B1 B1R --n 50 --tag pilot
	uv run python -m kgagent.eval.retry --tag pilot

jaeger:
	docker compose up -d jaeger
	@echo "Jaeger UI: http://localhost:16686"

gnn:
	uv run python scripts/train_gnn.py

eval:
	uv run python -m kgagent.eval.run --all --baselines B0 B1 B1R --tag full
	uv run python -m kgagent.eval.invented --tag full
	uv run python -m kgagent.eval.report --tag full
	uv run python scripts/make_figures.py

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

all: setup data questions gnn eval test
