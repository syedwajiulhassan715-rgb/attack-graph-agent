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
