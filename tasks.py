"""Cross-platform task runner mirroring the Makefile (for machines without `make`).

Usage: uv run python tasks.py <target> [<target> ...]
"""

from __future__ import annotations

import subprocess
import sys

TASKS: dict[str, list[list[str]]] = {
    "setup": [["uv", "sync"]],
    "data": [["uv", "run", "python", "scripts/download_data.py"]],
    "inspect": [["uv", "run", "python", "scripts/inspect_graph.py"]],
    "questions": [["uv", "run", "python", "-m", "kgagent.questions.generate"]],
    "pilot": [
        [
            "uv",
            "run",
            "python",
            "-m",
            "kgagent.eval.run",
            "--baselines",
            "B0",
            "B1",
            "B1R",
            "--n",
            "50",
            "--tag",
            "pilot",
        ],
        ["uv", "run", "python", "-m", "kgagent.eval.retry", "--tag", "pilot"],
    ],
    "jaeger": [["docker", "compose", "up", "-d", "jaeger"]],
    "gnn": [["uv", "run", "python", "scripts/train_gnn.py"]],
    "eval": [
        ["uv", "run", "python", "-m", "kgagent.eval.run", "--all", "--tag", "full"],
        ["uv", "run", "python", "-m", "kgagent.eval.invented", "--tag", "full"],
        ["uv", "run", "python", "-m", "kgagent.eval.report", "--tag", "full"],
        ["uv", "run", "python", "scripts/make_figures.py"],
    ],
    "test": [["uv", "run", "pytest", "-q"]],
    "lint": [
        ["uv", "run", "ruff", "check", "."],
        ["uv", "run", "ruff", "format", "--check", "."],
    ],
    "format": [["uv", "run", "ruff", "format", "."], ["uv", "run", "ruff", "check", "--fix", "."]],
}
NOT_YET: dict[str, int] = {}
ALL = ["setup", "data", "questions", "gnn", "eval", "test"]


def run(target: str) -> None:
    if target in NOT_YET:
        sys.exit(f"`{target}` arrives in milestone {NOT_YET[target]}.")
    if target == "all":
        for t in ALL:
            run(t)
        return
    if target not in TASKS:
        sys.exit(f"Unknown target `{target}`. Choose from: {', '.join([*TASKS, 'all'])}")
    for cmd in TASKS[target]:
        print(f"$ {' '.join(cmd)}", flush=True)
        if subprocess.call(cmd) != 0:
            sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        run(arg)
