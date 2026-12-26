"""Draw the README figures from results/curves.json (written by `make eval`).

Writes results/figures/coverage_accuracy.png and results/figures/signal_auroc.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVES_PATH = ROOT / "results" / "curves.json"
FIG_DIR = ROOT / "results" / "figures"
# No timestamps or version strings in the files, so reruns give identical bytes.
PNG_METADATA = {"Software": None}
COLORS = {"agent confidence": "#4C72B0", "GNN weakest-link score": "#55A868"}
VERIFIER_COLOR = "#C44E52"
MIN_ANSWERED = 25  # operating points with fewer answered questions are too noisy to plot


def coverage_accuracy(data: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, metric, label in zip(axes, ("exact_match", "f1"), ("exact match", "F1"), strict=True):
        min_cov = MIN_ANSWERED / data["n_questions"]
        for name, all_points in data["curves"].items():
            points = [p for p in all_points if p["coverage"] >= min_cov]
            xs = [p["coverage"] for p in points]
            ys = [p[metric] for p in points]
            ax.plot(
                xs, ys, drawstyle="steps-post", label=f"threshold on {name}", color=COLORS[name]
            )
        b2 = data["b2"]
        ax.scatter(
            [b2["coverage"]],
            [b2[metric]],
            s=60,
            zorder=5,
            color=VERIFIER_COLOR,
            label="verifier (B2)",
        )
        ax.set_xlabel("coverage (share of questions answered)")
        ax.set_ylabel(f"{label} on answered questions")
        ax.set_xlim(0, 1)
        ax.set_ylim(0.4, 1.0)  # fixed scale: auto-zoom would exaggerate small gaps
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        f"B1 graph agent ({', '.join(data['model'])}): selective answering, "
        f"{data['n_questions']} questions (points with >= {MIN_ANSWERED} answered)"
    )
    fig.tight_layout()
    path = FIG_DIR / "coverage_accuracy.png"
    fig.savefig(path, dpi=120, metadata=PNG_METADATA)
    plt.close(fig)
    return path


def signal_auroc(data: dict) -> Path:
    rows = [s for s in data["signals"] if s["baseline"] == "B1"]
    names = [s["signal"] for s in rows]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.27
    xs = range(len(rows))
    for offset, key, label, color in (
        (-width, "auroc_exact", "target: exact match", "#4C72B0"),
        (0, "auroc_graph", "target: graph match", "#8172B3"),
        (width, "auroc_no_wrong", "target: no wrong entity", "#DD8452"),
    ):
        values = [s[key] if s[key] is not None else 0.0 for s in rows]
        cis = [s[f"{key}_ci"] or (v, v) for s, v in zip(rows, values, strict=True)]
        errors = [
            [max(0.0, v - lo) for v, (lo, _) in zip(values, cis, strict=True)],
            [max(0.0, hi - v) for v, (_, hi) in zip(values, cis, strict=True)],
        ]
        bars = ax.bar(
            [x + offset for x in xs],
            values,
            width,
            yerr=errors,
            label=label,
            color=color,
            error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#333333"},
        )
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=8, padding=2)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="chance")
    ax.set_xticks(list(xs), names)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("AUROC")
    ax.set_title("Which signal knows when the graph agent (B1) is wrong?")
    ax.legend(fontsize=8, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout()
    path = FIG_DIR / "signal_auroc.png"
    fig.savefig(path, dpi=120, metadata=PNG_METADATA)
    plt.close(fig)
    return path


def main() -> None:
    data = json.loads(CURVES_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (coverage_accuracy(data), signal_auroc(data)):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
