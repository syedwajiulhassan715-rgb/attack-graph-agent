"""Build results/summary.md: every number the README quotes comes from here.

Reads the scored runs (results/raw/<tag>_B0.jsonl, _B1.jsonl), the trained GNN
(artifacts/rgcn.pt) and results/gnn_summary.md, and adds:
  C0  constant guess: per template, the same k most common answers for every question
  B2  B1 + verifier: answers that fail verification become abstentions
  B2R the same after one verifier-guided retry (from _B1R.jsonl)

Usage: python -m kgagent.eval.report --tag full
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
from pydantic import BaseModel

from kgagent.agent.schema import Question
from kgagent.eval import invented, retry
from kgagent.eval.metrics import (
    auroc,
    auroc_interval,
    group_scores,
    markdown_table,
    set_scores,
    wilson_interval,
)
from kgagent.eval.run import (
    RAW_DIR,
    RESULTS_DIR,
    ROOT,
    RunRecord,
    answered,
    b2_rows,
    matches_graph,
    reachable_answers,
)
from kgagent.gnn.score import GNNScorer
from kgagent.graph.build import build_graph_from_file
from kgagent.graph.split import split_uses_edges
from kgagent.questions.generate import BUNDLE_PATH, MAX_ANSWERS, QUESTIONS_PATH, read_questions
from kgagent.questions.templates import TEMPLATES, follow_path

SUMMARY_PATH = RESULTS_DIR / "summary.md"
CURVES_PATH = RESULTS_DIR / "curves.json"  # data behind the figures
GNN_SUMMARY_PATH = RESULTS_DIR / "gnn_summary.md"
VERSION_PATH = ROOT / "data" / "VERSION"
BASELINE_ORDER = ["C0", "B0", "B1", "B2", "B2R"]
BASELINE_NAMES = {
    "C0": "constant guess",
    "B0": "closed-book LLM",
    "B1": "graph agent",
    "B2": "graph agent + verifier",
    "B2R": "graph agent + verifier + one retry",
}
COVERAGE_TARGETS = (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


# --- C0: constant guess -------------------------------------------------------


class ConstantGuess(BaseModel):
    template: str
    k: int
    answer: list[str]


def constant_guesses(agent_graph: nx.MultiDiGraph) -> dict[str, ConstantGuess]:
    """Per template: the k answers reached from the most anchors in the agent graph.

    Uses every anchor of the template's type (not only question anchors) and only the
    agent graph. k is the median answer-set size over anchors with 1..MAX_ANSWERS
    answers, so no ground truth is used.
    """
    out = {}
    for template in TEMPLATES:
        counts: Counter[str] = Counter()
        sizes = []
        anchors = sorted(
            n for n, d in agent_graph.nodes(data=True) if d["type"] == template.anchor_type
        )
        for anchor in anchors:
            reached = follow_path(agent_graph, anchor, template.path)
            counts.update(reached)
            if 1 <= len(reached) <= MAX_ANSWERS:
                sizes.append(len(reached))
        k = round(statistics.median(sizes)) if sizes else 1
        ranked = sorted(counts, key=lambda n: (-counts[n], n))
        out[template.name] = ConstantGuess(template=template.name, k=k, answer=ranked[:k])
    return out


def c0_rows(questions: Sequence[Question], guesses: dict[str, ConstantGuess]) -> list[dict]:
    rows = []
    for q in questions:
        s = set_scores(guesses[q.template].answer, q.answer)
        rows.append(
            {
                "question_id": q.id,
                "template": q.template,
                "hops": q.hops,
                "set": q.set,
                "baseline": "C0",
                "precision": s.precision,
                "recall": s.recall,
                "f1": s.f1,
                "exact_match": s.exact_match,
            }
        )
    return rows


# --- signals for silent-failure analysis ----------------------------------------


def gnn_evidence_score(record: RunRecord, scorer: GNNScorer) -> float:
    """Weakest link: the lowest GNN probability among cited triples (0 if none/unscorable)."""
    evidence = record.run.answer.evidence if record.run.answer else []
    scores = [scorer.score(t.head, t.relation, t.tail) for t in evidence]
    return min((s if s is not None else 0.0 for s in scores), default=0.0)


def has_wrong_entity(record: RunRecord) -> bool:
    """The answer asserts at least one entity that is not a true answer."""
    return bool(set(record.predicted) - set(record.gold))


Interval = tuple[float, float] | None


class SignalRow(BaseModel):
    baseline: str
    signal: str
    auroc_exact: float | None
    auroc_exact_ci: Interval
    auroc_graph: float | None
    auroc_graph_ci: Interval
    auroc_no_wrong: float | None
    auroc_no_wrong_ci: Interval
    n: int
    n_exact: int
    n_graph: int
    n_no_wrong: int


def signal_table(
    records: Sequence[RunRecord], scorer: GNNScorer, reachable: dict[str, set[str]]
) -> list[SignalRow]:
    """AUROC of each signal for exact match, graph match and no wrong entity, per baseline."""
    rows = []
    for baseline in ("B0", "B1"):
        rs = [r for r in records if r.baseline == baseline and answered(r)]
        signals: dict[str, list[float]] = {
            "agent confidence": [r.confidence or 0.0 for r in rs],
            "verifier pass": [float(bool(r.verify_passed)) for r in rs],
            "GNN weakest-link score": [gnn_evidence_score(r, scorer) for r in rs],
        }
        exact = [r.exact_match for r in rs]
        graph = [matches_graph(r, reachable) for r in rs]
        no_wrong = [not has_wrong_entity(r) for r in rs]
        for name, values in signals.items():
            rows.append(
                SignalRow(
                    baseline=baseline,
                    signal=name,
                    auroc_exact=auroc(values, exact),
                    auroc_exact_ci=auroc_interval(values, exact),
                    auroc_graph=auroc(values, graph),
                    auroc_graph_ci=auroc_interval(values, graph),
                    auroc_no_wrong=auroc(values, no_wrong),
                    auroc_no_wrong_ci=auroc_interval(values, no_wrong),
                    n=len(rs),
                    n_exact=sum(exact),
                    n_graph=sum(graph),
                    n_no_wrong=sum(no_wrong),
                )
            )
    return rows


class VerifierCatch(BaseModel):
    n_unsupported: int
    caught: int
    n_supported: int
    false_alarms: int

    @property
    def catch_rate(self) -> float:
        return self.caught / self.n_unsupported if self.n_unsupported else 0.0

    @property
    def false_alarm_rate(self) -> float:
        return self.false_alarms / self.n_supported if self.n_supported else 0.0


def verifier_catch(
    records: Sequence[RunRecord], wrong: Callable[[RunRecord], bool]
) -> VerifierCatch:
    rs = [r for r in records if r.baseline == "B1" and answered(r)]
    bad = [r for r in rs if wrong(r)]
    good = [r for r in rs if not wrong(r)]
    return VerifierCatch(
        n_unsupported=len(bad),
        caught=sum(1 for r in bad if not r.verify_passed),
        n_supported=len(good),
        false_alarms=sum(1 for r in good if not r.verify_passed),
    )


# --- coverage-accuracy ------------------------------------------------------------


class CurvePoint(BaseModel):
    threshold: float
    coverage: float
    exact_match: float
    f1: float


def coverage_curve(records: Sequence[RunRecord], scores: Sequence[float]) -> list[CurvePoint]:
    """Answer only when score >= threshold, for every distinct threshold (highest first).

    Coverage is over all questions; accuracy is over the answered ones. Runs with no
    answer are never kept.
    """
    pairs = [(s, r) for s, r in zip(scores, records, strict=True) if answered(r)]
    total = len(records)
    points = []
    for threshold in sorted({s for s, _ in pairs}, reverse=True):
        kept = [r for s, r in pairs if s >= threshold]
        points.append(
            CurvePoint(
                threshold=threshold,
                coverage=len(kept) / total,
                exact_match=sum(r.exact_match for r in kept) / len(kept),
                f1=sum(r.f1 for r in kept) / len(kept),
            )
        )
    return points


def at_coverage(points: Sequence[CurvePoint], target: float) -> CurvePoint | None:
    """The operating point with the smallest coverage that is still >= target."""
    eligible = [p for p in points if p.coverage >= target - 1e-9]
    return min(eligible, key=lambda p: p.coverage) if eligible else None


# --- rendering -------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_ci(value: float | None, ci: Interval) -> str:
    return _fmt(value) if ci is None else f"{_fmt(value)} ({ci[0]:.2f} to {ci[1]:.2f})"


def _section(path: Path, heading: str) -> list[str]:
    """Lines of one '## heading' section of a generated markdown file (without heading)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def _prose(path: Path) -> str:
    """The paragraph lines before the first '## ' heading (after title and boilerplate)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("## "))
    keep = [line for line in lines[:end] if line and not line.startswith(("#", "Generated"))]
    return "\n\n".join(keep)


def build(tag: str) -> tuple[str, dict[str, Any]]:
    full_graph = build_graph_from_file(BUNDLE_PATH)
    agent_graph, heldout_list = split_uses_edges(full_graph)
    heldout = {t.as_tuple() for t in heldout_list}
    scorer = GNNScorer.load()
    questions = {q.id: q for q in read_questions(QUESTIONS_PATH)}

    records: list[RunRecord] = []
    for baseline in ("B0", "B1"):
        with (RAW_DIR / f"{tag}_{baseline}.jsonl").open(encoding="utf-8") as f:
            records += [RunRecord.model_validate_json(line) for line in f if line.strip()]
    run_questions = [questions[qid] for qid in sorted({r.question_id for r in records})]
    b1 = [r for r in records if r.baseline == "B1"]
    # Kept apart from `records`: the signal and invented-triple tables are about B0 and B1.
    b1r = retry.read_records(tag, "B1R")
    if [r.question_id for r in b1] != [r.question_id for r in b1r]:
        raise SystemExit("B1 and B1R were not run on the same questions")
    model = sorted({r.model for r in records})
    hashes = sorted({f"{r.baseline}={r.prompt_hash}" for r in [*records, *b1r]})

    guesses = constant_guesses(agent_graph)
    rows: list[dict] = [*c0_rows(run_questions, guesses)]
    rows += [r.model_dump(exclude={"run"}) | {"abstained": not answered(r)} for r in records]
    rows += b2_rows(records)
    rows += b2_rows(b1r, source="B1R", name="B2R")
    by_baseline = {b: [r for r in rows if r["baseline"] == b] for b in BASELINE_ORDER}

    reachable = reachable_answers(run_questions, agent_graph)
    signal_rows = signal_table(records, scorer, reachable)
    catch_wrong = verifier_catch(records, has_wrong_entity)
    catch_any = verifier_catch(records, lambda r: not r.exact_match)
    catch_graph = verifier_catch(records, lambda r: not matches_graph(r, reachable))
    conf, verifier = (
        next(s for s in signal_rows if s.baseline == "B1" and s.signal == name)
        for name in ("agent confidence", "verifier pass")
    )
    answered_b1 = [r for r in b1 if answered(r)]
    n_inexact = sum(not r.exact_match for r in answered_b1)
    n_only_heldout = sum(not r.exact_match and matches_graph(r, reachable) for r in answered_b1)
    graph_errors = [r for r in answered_b1 if not matches_graph(r, reachable)]
    n_omission_only = sum(set(r.predicted) < reachable[r.question_id] for r in graph_errors)
    curves = {
        "agent confidence": coverage_curve(b1, [r.confidence or 0.0 for r in b1]),
        "GNN weakest-link score": coverage_curve(b1, [gnn_evidence_score(r, scorer) for r in b1]),
    }
    b2_kept = [r for r in b1 if answered(r) and r.verify_passed]
    b2_point = CurvePoint(
        threshold=1.0,
        coverage=len(b2_kept) / len(b1),
        exact_match=sum(r.exact_match for r in b2_kept) / len(b2_kept),
        f1=sum(r.f1 for r in b2_kept) / len(b2_kept),
    )
    version = json.loads(VERSION_PATH.read_text(encoding="utf-8"))
    items = invented.collect(records, agent_graph, full_graph, heldout, scorer)

    # --- headline ---
    headline = (
        f"On k-hop questions, agent confidence separates right from wrong answers with "
        f"AUROC = {_fmt(conf.auroc_exact, 2)}, while the verifier catches "
        f"{100 * catch_wrong.catch_rate:.0f}% of unsupported answers at "
        f"{100 * catch_wrong.false_alarm_rate:.0f}% false-alarm rate."
    )
    graph_headline = (
        f"Judged only on what its own graph supports, confidence reaches AUROC = "
        f"{_fmt(conf.auroc_graph, 2)} and the verifier {_fmt(verifier.auroc_graph, 2)}."
    )
    lines = [
        "# Results summary",
        "",
        f"Generated by `make eval` (`python -m kgagent.eval.report --tag {tag}`). "
        "Do not edit by hand; the README quotes these numbers.",
        "",
        f"- Model: `{', '.join(model)}`, temperature 0, at most 12 tool calls per question.",
        f"- Data: {version['attack_release']} Enterprise (STIX bundle sha256 "
        f"`{version['sha256'][:16]}`), held-out split: 10% of `uses` edges, seed 0.",
        f"- Questions: {len(run_questions)} "
        f"({sum(q.set == 'complete' for q in run_questions)} complete, "
        f"{sum(q.set == 'incomplete' for q in run_questions)} incomplete).",
        f"- Prompt hashes: {', '.join(hashes)}.",
        "",
        "## Headline",
        "",
        f"> {headline}",
        ">",
        f"> {graph_headline}",
        "",
        "First sentence: right = exact match with the ground-truth answer set (B1, answered "
        "questions). "
        "Unsupported = the answer names at least one entity that is not a true answer; "
        "the verifier catches an answer when its evidence fails a check; a false alarm is "
        "a failed check on an answer with no wrong entity.",
        "",
        "Second sentence: right = the answer is exactly the set reachable in the agent's "
        f"graph. This matters because {n_only_heldout} of the {n_inexact} non-exact answers "
        "are only missing entities that need a held-out edge, which the agent had no way to "
        f"find. The other {len(graph_errors)} are the agent's own mistakes. This definition "
        "was added after seeing the first results, so read it as an exploratory analysis.",
        "",
        "The two halves of the first sentence use different definitions of wrong. On the same "
        f"target (no wrong entity) confidence reaches AUROC {_fmt(conf.auroc_no_wrong, 2)} and "
        f"the verifier {_fmt(verifier.auroc_no_wrong, 2)}. Only "
        f"{catch_wrong.n_unsupported} of {catch_wrong.n_unsupported + catch_wrong.n_supported} "
        "answered B1 questions name a wrong entity.",
        "",
        "## Baselines",
        "",
        "- **C0 constant guess**: per template, the same k entities for every question "
        "(the answers reached from the most anchors in the agent graph; k = median answer "
        "count over anchors). No LLM, no question-specific information.",
        "- **B0 closed-book**: the LLM without graph access, still asked for evidence triples.",
        "- **B1 graph agent**: the LLM with graph tools.",
        "- **B2 graph agent + verifier**: B1, but answers that fail verification abstain "
        "(scored as empty).",
        "- **B2R graph agent + verifier + one retry**: a rejected answer is sent back once with "
        "the reasons; answers that still fail abstain.",
        "",
        "| baseline | | n | answered | P | R | F1 | EM | faithfulness | invented-triple rate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b in BASELINE_ORDER:
        rs = by_baseline[b]
        g = group_scores(rs, [])[0]
        answered_share = (
            1.0 if b == "C0" else sum(not r.get("abstained", False) for r in rs) / len(rs)
        )
        if b in ("B0", "B1"):
            recs = [r for r in records if r.baseline == b]
            ans = [r for r in recs if answered(r)]
            faith = _fmt(sum(bool(r.verify_passed) for r in ans) / len(ans)) if ans else "n/a"
            n_ev = sum(r.n_evidence for r in recs)
            inv = _fmt(sum(r.n_invented for r in recs) / n_ev) if n_ev else "n/a"
        elif b in ("B2", "B2R"):
            faith, inv = "1.000", "0.000"
        else:
            faith, inv = "n/a", "n/a"
        lines.append(
            f"| {b} | {BASELINE_NAMES[b]} | {g.n} | {answered_share:.3f} | {g.precision:.3f} | "
            f"{g.recall:.3f} | {g.f1:.3f} | {g.exact_match:.3f} | {faith} | {inv} |"
        )
    for b in ("B2", "B2R"):
        g = group_scores([r for r in by_baseline[b] if not r["abstained"]], [])[0]
        lines.append(
            f"| {b} | answered only | {g.n} | 1.000 | {g.precision:.3f} | {g.recall:.3f} | "
            f"{g.f1:.3f} | {g.exact_match:.3f} | 1.000 | 0.000 |"
        )
    lines += [
        "",
        "Answered: share of questions with a non-empty answer. Faithfulness: share of "
        "answered questions whose evidence passes the verifier. Invented-triple rate: share "
        "of cited triples not in the agent's graph. P/R/F1/EM are macro-averages; an "
        "abstention scores 0. B2 and B2R keep only verified answers, so their "
        "faithfulness is 1 by construction.",
        "",
        "## By hops",
        "",
        markdown_table(group_scores(rows, ["hops", "baseline"]), ["hops", "baseline"]),
        "## By question set",
        "",
        "`complete`: every true answer is reachable in the agent's graph. `incomplete`: at "
        "least one true answer needs a held-out edge, so a faithful graph agent cannot get "
        "an exact match.",
        "",
        markdown_table(group_scores(rows, ["set", "baseline"]), ["set", "baseline"]),
        "## By template",
        "",
        markdown_table(group_scores(rows, ["template", "baseline"]), ["template", "baseline"]),
        "## Silent failures: which signal knows when B1 is wrong?",
        "",
        "AUROC over answered questions (0.5 = chance). Signals: the agent's own confidence; "
        "verifier pass (0/1); GNN weakest-link score = lowest GNN probability among the "
        "cited triples. Targets: exact match with the ground truth; graph match (the answer is "
        "exactly what the agent's graph supports); no wrong entity in the answer. In brackets: "
        "95% bootstrap interval over questions (1000 resamples, seed 0).",
        "",
        "| baseline | signal | AUROC: exact match | AUROC: graph match | "
        "AUROC: no wrong entity | n | n exact | n graph | n no wrong |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {s.baseline} | {s.signal} | {_fmt_ci(s.auroc_exact, s.auroc_exact_ci)} | "
            f"{_fmt_ci(s.auroc_graph, s.auroc_graph_ci)} | "
            f"{_fmt_ci(s.auroc_no_wrong, s.auroc_no_wrong_ci)} | "
            f"{s.n} | {s.n_exact} | {s.n_graph} | {s.n_no_wrong} |"
            for s in signal_rows
        ],
        "",
        "Verifier as a detector on B1 (answered questions, 95% Wilson intervals):",
        "",
        "| error definition | errors | caught | catch rate | non-errors | false alarms | "
        "false-alarm rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in (
        ("names a wrong entity (unsupported)", catch_wrong),
        ("differs from what the graph supports", catch_graph),
        ("not an exact match (any error)", catch_any),
    ):
        lines.append(
            f"| {name} | {c.n_unsupported} | {c.caught} | "
            f"{_fmt_ci(c.catch_rate, wilson_interval(c.caught, c.n_unsupported))} | "
            f"{c.n_supported} | {c.false_alarms} | "
            f"{_fmt_ci(c.false_alarm_rate, wilson_interval(c.false_alarms, c.n_supported))} |"
        )
    mean_conf = [
        statistics.mean(r.confidence or 0.0 for r in answered_b1 if is_right(r) == ok)
        for is_right in (lambda r: r.exact_match, lambda r: matches_graph(r, reachable))
        for ok in (True, False)
    ]
    lines += [
        "",
        f"Of the {len(graph_errors)} answers that differ from what the graph supports, "
        f"{n_omission_only} only leave out reachable entities. The verifier has no check for "
        "missing answers, so it only catches these when their evidence is also faulty.",
        "",
        f"Mean B1 confidence: {mean_conf[0]:.3f} when right and {mean_conf[1]:.3f} when wrong by "
        f"exact match; {mean_conf[2]:.3f} and {mean_conf[3]:.3f} by graph match.",
        "",
        "## B2: coverage vs. accuracy",
        "",
        "Answer only when a signal clears a threshold. Coverage = share of all "
        f"{len(b1)} questions answered; EM and F1 over the answered ones. The verifier is "
        "a single operating point (B2).",
        "",
        "| target coverage | confidence: coverage | EM | F1 | GNN score: coverage | EM | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for target in COVERAGE_TARGETS:
        cells = []
        for name in curves:
            p = at_coverage(curves[name], target)
            cells += (
                [f"{p.coverage:.3f}", f"{p.exact_match:.3f}", f"{p.f1:.3f}"] if p else ["n/a"] * 3
            )
        lines.append(f"| {target:.1f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Verifier (B2): coverage {b2_point.coverage:.3f}, EM {b2_point.exact_match:.3f}, "
        f"F1 {b2_point.f1:.3f}. Confidence has only "
        f"{len(curves['agent confidence'])} distinct values, so its curve has few points.",
        "",
        "## Verifier-guided retry",
        "",
        f"{sum(r.run.retried for r in b1r)} of {len(b1r)} answers failed verification and were "
        "sent back once with the reasons, within the same tool budget. Graph match: the answer "
        "is exactly what the agent's graph supports.",
        "",
        *retry.summary_markdown(b1, b1r, reachable, tag)
        .split("\n## Verified answers\n", 1)[1]
        .replace("\n## ", "\n### ")
        .splitlines()[1:],
        "",
        "## Invented triples",
        "",
        *invented.summary_markdown(items, tag)
        .split("\n## Counts\n", 1)[1]
        .replace("\n## ", "\n### ")
        .splitlines()[1:],
        "",
        "## GNN link prediction (held-out `uses` edges)",
        "",
        _prose(GNN_SUMMARY_PATH),
        *_section(GNN_SUMMARY_PATH, "## Held-out `uses` edges"),
        "Per-edge-type breakdown and training curve: `results/gnn_summary.md`.",
        "",
        "## Cost",
        "",
        "| baseline | LLM calls | tool calls | input tokens | output tokens | tokens/question |",
        "|---|---|---|---|---|---|",
    ]
    for b, rs in (("B0", [r for r in records if r.baseline == "B0"]), ("B1", b1), ("B1R", b1r)):
        tin, tout = sum(r.prompt_tokens for r in rs), sum(r.completion_tokens for r in rs)
        lines.append(
            f"| {b} | {sum(r.n_llm_calls for r in rs)} | {sum(r.n_tool_calls for r in rs)} | "
            f"{tin} | {tout} | {(tin + tout) / len(rs):.0f} |"
        )
    lines += [
        "",
        "Token counts are as reported by the API on the first (uncached) run; reruns are "
        "served from the disk cache. B1R (B1 with the retry) includes the first attempt it shares "
        "with B1.",
    ]
    text = "\n".join(lines).replace("\n\n\n", "\n\n") + "\n"
    curve_data = {
        "curves": {k: [p.model_dump() for p in v] for k, v in curves.items()},
        "b2": b2_point.model_dump(),
        "signals": [s.model_dump() for s in signal_rows],
        "n_questions": len(b1),
        "model": model,
    }
    return text, curve_data


# --- README -----------------------------------------------------------------------

README_PATH = ROOT / "README.md"
README_START = (
    "<!-- results:start (generated by `make eval` from results/summary.md; do not edit) -->"
)
README_END = "<!-- results:end -->"
README_SECTIONS = (
    "## Headline",
    "## Baselines",
    "## By hops",
    "## Silent failures: which signal knows when B1 is wrong?",
    "## Verifier-guided retry",
    "## GNN link prediction (held-out `uses` edges)",
    "## Cost",
)


def _text_section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def readme_block(summary: str) -> str:
    """The README's results block: selected summary.md sections, headings demoted."""
    out = [README_START, ""]
    for heading in README_SECTIONS:
        body = _text_section(summary, heading)
        body = [
            line.replace("### ", "#### ", 1) if line.startswith("### ") else line for line in body
        ]
        out += ["#" + heading, *body]
    out += ["Full tables: [`results/summary.md`](results/summary.md).", "", README_END]
    return "\n".join(out).replace("\n\n\n", "\n\n")


def update_readme(summary: str, path: Path = README_PATH) -> bool:
    """Replace the README's results block. False if the markers are missing."""
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    path.write_text(head + readme_block(summary) + tail, encoding="utf-8", newline="\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="full")
    args = parser.parse_args()
    text, curves = build(args.tag)
    SUMMARY_PATH.write_text(text, encoding="utf-8", newline="\n")
    CURVES_PATH.write_text(json.dumps(curves, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(text)
    print(f"Wrote {SUMMARY_PATH.relative_to(ROOT)} and {CURVES_PATH.relative_to(ROOT)}")
    if update_readme(text):
        print(f"Updated the results block in {README_PATH.relative_to(ROOT)}")
    else:
        print("README has no results markers; left unchanged")


if __name__ == "__main__":
    main()
