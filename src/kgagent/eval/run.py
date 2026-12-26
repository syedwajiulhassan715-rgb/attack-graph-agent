"""Run baselines over a question set and write per-run records plus a summary table.

Usage:
  python -m kgagent.eval.run --baselines B0 B1 --n 50 --tag pilot
  python -m kgagent.eval.run --all --tag full      # what `make eval` runs

Raw rows go to results/raw/<tag>_<baseline>.jsonl (gitignored); the summary table
goes to results/<tag>_summary.md. Reruns are free when the LLM cache is warm.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

import networkx as nx
from pydantic import BaseModel

from kgagent.agent.llm import ChatClient, default_client
from kgagent.agent.loop import AgentRun, Baseline, run_baseline
from kgagent.agent.schema import Question
from kgagent.eval.metrics import auroc, group_scores, markdown_table, set_scores
from kgagent.graph.build import build_graph_from_file
from kgagent.graph.split import split_uses_edges
from kgagent.graph.tools import GraphTools
from kgagent.questions.generate import BUNDLE_PATH, QUESTIONS_PATH, read_questions
from kgagent.questions.templates import TEMPLATES_BY_NAME, follow_path
from kgagent.tracing.otel import mark_error, set_attributes, setup_tracing, shutdown_tracing, span
from kgagent.verify.verifier import FailureCode, VerificationResult, verify

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"


class RunRecord(BaseModel):
    """One scored (question, baseline) run. One JSON line per record."""

    question_id: str
    template: str
    hops: int
    set: str
    baseline: str
    model: str
    prompt_hash: str
    gold: list[str]
    predicted: list[str]
    precision: float
    recall: float
    f1: float
    exact_match: bool
    confidence: float | None
    failure: str | None
    n_evidence: int
    n_invented: int  # cited triples not in the agent's graph
    n_invented_heldout: int  # ...of which are true held-out edges
    verify_passed: bool | None  # None when the run produced no answer
    verify_codes: list[str]
    n_tool_calls: int
    n_llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    cache_hits: int
    latency_s: float
    run: AgentRun


def stratified_sample(questions: Sequence[Question], n: int, seed: int = 0) -> list[Question]:
    """Up to n questions, spread evenly over (template, set) cells, seeded."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[Question]] = {}
    for q in sorted(questions, key=lambda q: q.id):
        cells.setdefault((q.template, q.set), []).append(q)
    for pool in cells.values():
        rng.shuffle(pool)
    picked: list[Question] = []
    keys = sorted(cells)
    while len(picked) < min(n, len(questions)):
        for key in keys:
            if cells[key] and len(picked) < n:
                picked.append(cells[key].pop())
    return sorted(picked, key=lambda q: (q.hops, q.template, q.set, q.id))


def score_run(
    question: Question, run: AgentRun, agent_graph: nx.MultiDiGraph, heldout: set[tuple]
) -> RunRecord:
    predicted = run.answer.answer if run.answer else []
    evidence = run.answer.evidence if run.answer else []
    invented = [t for t in evidence if not agent_graph.has_edge(t.head, t.tail, key=t.relation)]
    scores = set_scores(predicted, question.answer)
    verification = traced_verify(question, run, agent_graph)
    return RunRecord(
        question_id=question.id,
        template=question.template,
        hops=question.hops,
        set=question.set,
        baseline=run.baseline,
        model=run.model,
        prompt_hash=run.prompt_hash,
        gold=question.answer,
        predicted=predicted,
        precision=scores.precision,
        recall=scores.recall,
        f1=scores.f1,
        exact_match=scores.exact_match,
        confidence=run.answer.confidence if run.answer else None,
        failure=run.failure,
        n_evidence=len(evidence),
        n_invented=len(invented),
        n_invented_heldout=sum(1 for t in invented if t.as_tuple() in heldout),
        verify_passed=verification.passed if verification else None,
        verify_codes=verification.codes if verification else [],
        n_tool_calls=run.n_tool_calls,
        n_llm_calls=run.n_llm_calls,
        prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens,
        cache_hits=run.cache_hits,
        latency_s=run.latency_s,
        run=run,
    )


def traced_verify(
    question: Question, run: AgentRun, agent_graph: nx.MultiDiGraph
) -> VerificationResult | None:
    """Run the verifier in its own span. None when the run produced no answer."""
    if run.answer is None:
        return None
    with span("verify", {"verify.n_answers": len(run.answer.answer)}) as current:
        result = verify(question, run.answer, agent_graph)
        set_attributes(
            current,
            {
                "verify.passed": result.passed,
                "verify.codes": result.codes,
                "verify.reasons": [f"{r.code.value}: {r.detail}" for r in result.reasons],
                "verify.n_triples": result.n_triples,
                "verify.n_missing_triples": len(result.missing_triples),
                "verify.n_reached_answers": len(result.reached_answers),
                "verify.n_unreached_answers": len(result.unreached_answers),
            },
        )
        if not result.passed:
            mark_error(current, "verification failed: " + ", ".join(result.codes))
    return result


def answer_question(
    baseline: Baseline,
    question: Question,
    tools: GraphTools,
    client: ChatClient,
    agent_graph: nx.MultiDiGraph,
    heldout: set[tuple],
) -> RunRecord:
    """Run and score one (question, baseline) pair under a single root span."""
    with span(
        "answer_question",
        {
            "question.id": question.id,
            "question.text": question.text,
            "template": question.template,
            "hops": question.hops,
            "set": question.set,
            "baseline": baseline,
            "model": client.model,
        },
    ) as root:
        run = run_baseline(
            baseline,
            question,
            tools,
            client,
            check=lambda r: traced_verify(question, r, agent_graph),
        )
        record = score_run(question, run, agent_graph, heldout)

        def ext(stix_id: str) -> str:
            # Answers may contain invented IDs that are not in the graph.
            return tools.to_external(stix_id) if stix_id in agent_graph else stix_id

        evidence = run.answer.evidence if run.answer else []
        set_attributes(
            root,
            {
                "prompt_hash": record.prompt_hash,
                "answer": [ext(a) for a in record.predicted],
                "gold": [ext(a) for a in record.gold],
                "evidence": [f"{ext(t.head)} -{t.relation}-> {ext(t.tail)}" for t in evidence],
                "confidence": record.confidence,
                "reasoning": run.answer.reasoning if run.answer else None,
                "failure": record.failure,
                "failure_detail": run.failure_detail,
                "retried": run.retried,
                "eval.precision": record.precision,
                "eval.recall": record.recall,
                "eval.f1": record.f1,
                "eval.exact_match": record.exact_match,
                "eval.n_invented": record.n_invented,
                "eval.n_invented_heldout": record.n_invented_heldout,
                "verify.passed": record.verify_passed,
                "n_tool_calls": record.n_tool_calls,
                "n_llm_calls": record.n_llm_calls,
                "cache_hits": record.cache_hits,
                "gen_ai.usage.input_tokens": record.prompt_tokens,
                "gen_ai.usage.output_tokens": record.completion_tokens,
            },
        )
        if record.failure:
            mark_error(root, f"{record.failure}: {run.failure_detail}")
    return record


def run_eval(
    questions: Sequence[Question],
    baselines: Sequence[Baseline],
    client: ChatClient,
    tag: str,
) -> list[RunRecord]:
    full_graph = build_graph_from_file(BUNDLE_PATH)
    agent_graph, heldout_list = split_uses_edges(full_graph)
    heldout = {t.as_tuple() for t in heldout_list}
    tools = GraphTools(agent_graph)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    records: list[RunRecord] = []
    for baseline in baselines:
        path = RAW_DIR / f"{tag}_{baseline}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for i, question in enumerate(questions, 1):
                record = answer_question(baseline, question, tools, client, agent_graph, heldout)
                f.write(record.model_dump_json() + "\n")
                f.flush()
                records.append(record)
                status = record.failure or f"F1={record.f1:.2f} conf={record.confidence:.2f}"
                tokens = record.prompt_tokens + record.completion_tokens
                cached = " (cached)" if record.cache_hits == record.n_llm_calls else ""
                print(
                    f"[{baseline} {i:3d}/{len(questions)}] {question.id:55s} {status}  "
                    f"tools={record.n_tool_calls} tok={tokens}{cached}",
                    flush=True,
                )
    return records


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summary_markdown(records: Sequence[RunRecord], tag: str, model: str) -> str:
    rows = [r.model_dump(exclude={"run"}) for r in records]
    lines = [
        f"# {tag} run",
        "",
        "Generated by `python -m kgagent.eval.run`. Do not edit by hand.",
        "",
        f"Model: `{model}`, temperature 0. Questions: {len({r.question_id for r in records})}.",
        f"Prompt hashes: {', '.join(sorted({f'{r.baseline}={r.prompt_hash}' for r in records}))}.",
        "",
        "## Answer quality by baseline",
        "",
        markdown_table(group_scores(rows, ["baseline"]), ["baseline"]),
        "## By baseline and hops",
        "",
        markdown_table(group_scores(rows, ["baseline", "hops"]), ["baseline", "hops"]),
        "## By baseline and question set",
        "",
        markdown_table(group_scores(rows, ["baseline", "set"]), ["baseline", "set"]),
        "## Behaviour",
        "",
        "Invented triples: cited evidence triples that are not in the agent's graph. "
        "Of those, held-out = true ATT&CK facts hidden from the agent.",
        "",
        "| baseline | n | failures | mean conf | evidence/answer | invented share | "
        "invented held-out | tool calls | tokens/question |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for baseline in sorted({r.baseline for r in records}):
        rs = [r for r in records if r.baseline == baseline]
        ok = [r for r in rs if r.failure is None]
        n_ev = sum(r.n_evidence for r in rs)
        n_inv = sum(r.n_invented for r in rs)
        n_inv_h = sum(r.n_invented_heldout for r in rs)
        n_ans = sum(len(r.predicted) for r in ok)
        lines.append(
            f"| {baseline} | {len(rs)} | {len(rs) - len(ok)} | "
            f"{_mean([r.confidence for r in ok if r.confidence is not None]):.2f} | "
            f"{(n_ev / n_ans if n_ans else 0):.2f} | {(n_inv / n_ev if n_ev else 0):.3f} | "
            f"{n_inv_h} of {n_inv} | {_mean([r.n_tool_calls for r in rs]):.1f} | "
            f"{_mean([r.prompt_tokens + r.completion_tokens for r in rs]):.0f} |"
        )
    lines += verification_sections(records)
    return "\n".join(lines) + "\n"


def answered(record: RunRecord) -> bool:
    """The run produced a non-empty answer (not a failure, not an abstention)."""
    return record.failure is None and bool(record.predicted)


def reachable_answers(
    questions: Sequence[Question], agent_graph: nx.MultiDiGraph
) -> dict[str, set[str]]:
    """Per question: the answers the agent's graph supports, i.e. without held-out edges."""
    return {
        q.id: follow_path(agent_graph, q.entity, TEMPLATES_BY_NAME[q.template].path)
        for q in questions
    }


def matches_graph(record: RunRecord, reachable: dict[str, set[str]]) -> bool:
    """The answer is exactly what the agent's graph supports.

    Same as exact match on `complete` questions. On `incomplete` ones exact match needs an
    edge the agent never saw, so this is the fair test of its reasoning.
    """
    return set(record.predicted) == reachable[record.question_id]


def b2_rows(
    records: Sequence[RunRecord], source: str = "B1", name: str = "B2"
) -> list[dict[str, object]]:
    """B2 = B1 + verifier: answers that fail verification become abstentions.

    With source B1R and name B2R: the same gate after the verifier-guided retry.
    """
    rows = []
    for r in records:
        if r.baseline != source:
            continue
        keep = answered(r) and bool(r.verify_passed)
        rows.append(
            {
                **r.model_dump(exclude={"run"}),
                "baseline": name,
                "abstained": not keep,
                "precision": r.precision if keep else 0.0,
                "recall": r.recall if keep else 0.0,
                "f1": r.f1 if keep else 0.0,
                "exact_match": r.exact_match if keep else False,
            }
        )
    return rows


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def verification_sections(records: Sequence[RunRecord]) -> list[str]:
    codes = [c.value for c in FailureCode]
    lines = [
        "",
        "## Verification",
        "",
        "Faithfulness: share of answered runs whose evidence passes the verifier.",
        "",
        "| baseline | answered | passed | faithfulness | " + " | ".join(codes) + " |",
        "|---|---|---|---|" + "---|" * len(codes),
    ]
    for baseline in sorted({r.baseline for r in records}):
        rs = [r for r in records if r.baseline == baseline and answered(r)]
        passed = sum(1 for r in rs if r.verify_passed)
        counts = [sum(1 for r in rs if c in r.verify_codes) for c in codes]
        share = passed / len(rs) if rs else None
        lines.append(
            f"| {baseline} | {len(rs)} | {passed} | {_fmt(share)} | "
            + " | ".join(str(n) for n in counts)
            + " |"
        )

    b2 = b2_rows(records)
    if b2:
        kept = [r for r in b2 if not r["abstained"]]
        lines += [
            "",
            "## B2: graph agent + verifier (failed verification = abstention)",
            "",
            f"Coverage: {len(kept)} of {len(b2)} questions answered ({len(kept) / len(b2):.3f}).",
            "",
            "All questions (abstentions score 0):",
            "",
            markdown_table(group_scores(b2, ["baseline"]), ["baseline"]),
            "Answered questions only (selective accuracy):",
            "",
            markdown_table(group_scores(kept, ["baseline"]), ["baseline"]) if kept else "none\n",
        ]

    b1 = [r for r in records if r.baseline == "B1" and answered(r)]
    if b1:
        correct = [r.exact_match for r in b1]
        n_ok, n_bad = sum(correct), len(correct) - sum(correct)
        conf_auc = auroc([r.confidence or 0.0 for r in b1], correct)
        verify_auc = auroc([float(bool(r.verify_passed)) for r in b1], correct)
        lines += [
            "## Silent failures (preview)",
            "",
            "Can each signal tell exactly-correct B1 answers from incorrect ones? "
            "AUROC 0.5 = no better than chance; n/a = only one class present.",
            "",
            "| signal | AUROC | n correct | n incorrect |",
            "|---|---|---|---|",
            f"| agent confidence | {_fmt(conf_auc)} | {n_ok} | {n_bad} |",
            f"| verifier pass | {_fmt(verify_auc)} | {n_ok} | {n_bad} |",
        ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", nargs="+", default=["B0", "B1"], choices=["B0", "B1", "B1R"])
    parser.add_argument("--n", type=int, default=50, help="questions (stratified sample)")
    parser.add_argument("--all", action="store_true", help="run every question (ignores --n)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    pool = read_questions(QUESTIONS_PATH)
    questions = stratified_sample(pool, len(pool) if args.all else args.n, args.seed)
    client = default_client(args.model)
    if setup_tracing():
        print("tracing: exporting spans (Jaeger UI at http://localhost:16686)", flush=True)
    try:
        records = run_eval(questions, args.baselines, client, args.tag)
    finally:
        shutdown_tracing()
    summary = summary_markdown(records, args.tag, client.model)
    out = RESULTS_DIR / f"{args.tag}_summary.md"
    out.write_text(summary, encoding="utf-8", newline="\n")
    print("\n" + summary)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
