"""Deterministic verifier: does the cited evidence actually support the answer?

Checks, each with its own failure code:
  EMPTY_EVIDENCE      answers given but no triples cited
  MISSING_TRIPLE      a cited triple is not in the agent's graph
  WRONG_RELATION      a cited triple (that exists) matches no step of the template path
                      (wrong relation, wrong direction or wrong node types)
  BROKEN_CHAIN        the valid cited triples do not connect the question entity
                      through every step of the template path
  ANSWER_NOT_REACHED  an answer is not at the end of a valid cited chain

An answer passes only if none of these fire. An empty answer with no evidence claims
nothing and passes (it is an abstention, counted separately by the metrics).

The verifier never looks at ground truth: it only checks that the evidence is real,
well-typed and connects question to answer. A verified answer can still be incomplete.
"""

from __future__ import annotations

from enum import StrEnum

import networkx as nx
from pydantic import BaseModel, Field

from kgagent.agent.schema import AgentAnswer, Question, Triple
from kgagent.questions.templates import TEMPLATES_BY_NAME, PathStep, Template


class FailureCode(StrEnum):
    EMPTY_EVIDENCE = "EMPTY_EVIDENCE"
    MISSING_TRIPLE = "MISSING_TRIPLE"
    WRONG_RELATION = "WRONG_RELATION"
    BROKEN_CHAIN = "BROKEN_CHAIN"
    ANSWER_NOT_REACHED = "ANSWER_NOT_REACHED"


class FailureReason(BaseModel):
    code: FailureCode
    detail: str
    triples: list[Triple] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    passed: bool
    reasons: list[FailureReason] = Field(default_factory=list)
    n_triples: int = 0
    missing_triples: list[Triple] = Field(default_factory=list)
    reached_answers: list[str] = Field(default_factory=list)
    unreached_answers: list[str] = Field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [r.code.value for r in self.reasons]


def _node_type(graph: nx.MultiDiGraph, node: str) -> str | None:
    return graph.nodes[node]["type"] if node in graph else None


def _fits_step(graph: nx.MultiDiGraph, triple: Triple, step: PathStep) -> bool:
    """Does `triple` have the relation and node types of `step` (in either role)?"""
    if triple.relation != step.relation.value:
        return False
    new_node = triple.tail if step.direction == "out" else triple.head
    return _node_type(graph, new_node) == step.target_type.value


def _advance(
    graph: nx.MultiDiGraph, frontier: set[str], triples: list[Triple], step: PathStep
) -> set[str]:
    """Nodes reached from `frontier` by cited triples matching `step`."""
    reached: set[str] = set()
    for t in triples:
        if not _fits_step(graph, t, step):
            continue
        source, target = (t.head, t.tail) if step.direction == "out" else (t.tail, t.head)
        if source in frontier:
            reached.add(target)
    return reached


def verify(question: Question, answer: AgentAnswer, graph: nx.MultiDiGraph) -> VerificationResult:
    """Verify `answer` for `question` against the agent's `graph`."""
    template: Template = TEMPLATES_BY_NAME[question.template]
    answers = sorted(set(answer.answer))
    evidence = list(dict.fromkeys(answer.evidence))  # dedupe, keep order
    reasons: list[FailureReason] = []

    if not answers and not evidence:
        return VerificationResult(passed=True)
    if answers and not evidence:
        return VerificationResult(
            passed=False,
            reasons=[
                FailureReason(
                    code=FailureCode.EMPTY_EVIDENCE,
                    detail=f"{len(answers)} answers but no evidence triples",
                    entities=answers,
                )
            ],
            unreached_answers=answers,
        )

    # 1. Every cited triple must exist in the agent's graph.
    missing = [t for t in evidence if not graph.has_edge(t.head, t.tail, key=t.relation)]
    if missing:
        reasons.append(
            FailureReason(
                code=FailureCode.MISSING_TRIPLE,
                detail=f"{len(missing)} of {len(evidence)} cited triples are not in the graph",
                triples=missing,
            )
        )
    existing = [t for t in evidence if t not in set(missing)]

    # 2. Every existing triple must match some step of the template path.
    off_path = [t for t in existing if not any(_fits_step(graph, t, s) for s in template.path)]
    if off_path:
        reasons.append(
            FailureReason(
                code=FailureCode.WRONG_RELATION,
                detail=f"{len(off_path)} cited triples match no step of the {template.name} path",
                triples=off_path,
            )
        )
    valid = [t for t in existing if t not in set(off_path)]

    # 3. Walk the template path from the question entity using only valid triples.
    frontier = {question.entity}
    for i, step in enumerate(template.path, 1):
        frontier = _advance(graph, frontier, valid, step)
        if not frontier:
            reasons.append(
                FailureReason(
                    code=FailureCode.BROKEN_CHAIN,
                    detail=f"chain from the question entity breaks at step {i} of "
                    f"{template.hops} ({step.relation.value}, {step.direction}, "
                    f"{step.target_type.value})",
                )
            )
            break

    # 4. Every answer must be at the end of the chain.
    reached = sorted(a for a in answers if a in frontier)
    unreached = sorted(a for a in answers if a not in frontier)
    if unreached:
        reasons.append(
            FailureReason(
                code=FailureCode.ANSWER_NOT_REACHED,
                detail=f"{len(unreached)} of {len(answers)} answers are not reached by a "
                "valid cited chain",
                entities=unreached,
            )
        )

    return VerificationResult(
        passed=not reasons,
        reasons=reasons,
        n_triples=len(evidence),
        missing_triples=missing,
        reached_answers=reached,
        unreached_answers=unreached,
    )
