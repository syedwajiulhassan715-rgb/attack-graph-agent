"""Pydantic models shared across the project."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Triple(BaseModel):
    """A directed, typed fact: (head) -[relation]-> (tail), with STIX IDs."""

    model_config = ConfigDict(frozen=True)

    head: str
    relation: str
    tail: str

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.head, self.relation, self.tail)


class LLMAnswer(BaseModel):
    """The structured final output the LLM must produce, using ATT&CK IDs (e.g. G0016, T1566).

    LLMs know ATT&CK IDs but not STIX UUIDs, so the model-facing contract uses
    ATT&CK IDs. `to_agent_answer` maps them to STIX IDs deterministically.
    """

    answer: list[str]
    evidence: list[Triple]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(max_length=2000)


class AgentAnswer(BaseModel):
    """The agent's answer in graph terms: STIX IDs throughout.

    IDs the model wrote that do not exist in the graph are kept verbatim (never
    repaired), so they count as wrong answers / unsupported triples downstream.
    """

    answer: list[str]
    evidence: list[Triple]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


QuestionSet = Literal["complete", "incomplete"]


class Question(BaseModel):
    """A templated question with ground truth computed from the full graph.

    `answer` is the ground truth on the full graph. `heldout_answers` is the part
    of it that can only be reached through a held-out edge, i.e. is missing from
    the agent's graph. The question is `incomplete` iff that part is non-empty.
    """

    id: str
    template: str
    hops: int
    text: str
    entity: str
    entity_name: str
    answer: list[str]
    heldout_answers: list[str] = Field(default_factory=list)
    set: QuestionSet
