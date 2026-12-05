# ATT&CK Graph Agent: verified, traceable answers

An LLM agent that answers multi-hop questions over a knowledge graph built from MITRE ATT&CK,
cites the chain of triples it used, and has that chain checked by a deterministic verifier.

Work in progress. Results, architecture diagram and a trace screenshot will be added once the
evaluation runs exist.

## Quick start

```
uv sync                                 # or: make setup
uv run python scripts/download_data.py  # or: make data
uv run python scripts/inspect_graph.py  # or: make inspect
uv run pytest -q                        # or: make test
```

Without `make` (e.g. on Windows): `uv run python tasks.py setup data inspect test`.
