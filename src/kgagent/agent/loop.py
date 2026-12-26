"""Agent loops: B1 (graph tools) and B0 (closed-book), both ending in a structured answer.

The model submits its answer by calling the `final_answer` tool. The arguments must
validate against `LLMAnswer`; an invalid answer gets exactly one re-ask, then the
run counts as a failure. Nothing is repaired silently.

B1R is B1 plus one retry: if the verifier rejects the answer, the agent sees why and
answers once more, within the same tool budget.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from kgagent.agent.llm import ChatClient, LLMResponse, Message
from kgagent.agent.schema import AgentAnswer, LLMAnswer, Question, Triple
from kgagent.graph.tools import TOOL_SPECS, GraphTools
from kgagent.tracing.otel import mark_error, set_attributes, span
from kgagent.verify.verifier import FailureCode, VerificationResult

PROMPT_DIR = Path(__file__).parent / "prompts"
MAX_TOOL_CALLS = 12
# Hard stop on LLM round trips, so a model that keeps chatting cannot loop forever.
EXTRA_LLM_CALLS = 4
MAX_LLM_CALLS = MAX_TOOL_CALLS + EXTRA_LLM_CALLS
MAX_FEEDBACK_ITEMS = 20  # triples or entities listed per problem in the retry message
FINAL_ANSWER = "final_answer"

Baseline = Literal["B0", "B1", "B1R"]
Failure = Literal["invalid_output", "no_final_answer"]

FINAL_ANSWER_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": FINAL_ANSWER,
        "description": "Submit the final answer. Call exactly once, at the end.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "ATT&CK IDs of all entities that answer the question.",
                },
                "evidence": {
                    "type": "array",
                    "description": "Triples (graph direction) linking the question entity "
                    "to each answer.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "head": {"type": "string"},
                            "relation": {"type": "string"},
                            "tail": {"type": "string"},
                        },
                        "required": ["head", "relation", "tail"],
                    },
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Probability that the answer set is exactly right.",
                },
                "reasoning": {"type": "string", "description": "One or two sentences."},
            },
            "required": ["answer", "evidence", "confidence", "reasoning"],
        },
    },
}
FORCE_FINAL: dict[str, Any] = {"type": "function", "function": {"name": FINAL_ANSWER}}


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any] | str
    n_results: int | None = None
    error: str | None = None


class AgentRun(BaseModel):
    """Everything about one (question, baseline) run, for evaluation and debugging."""

    question_id: str
    baseline: Baseline
    model: str
    prompt_hash: str
    answer: AgentAnswer | None = None
    raw_answer: LLMAnswer | None = None
    failure: Failure | None = None
    failure_detail: str | None = None
    reasked: bool = False
    retried: bool = False  # B1R: the verifier rejected the first answer
    first_answer: AgentAnswer | None = None  # that rejected answer
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    n_rejected_tool_calls: int = 0  # provider rejected a malformed/unknown tool call
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hits: int = 0
    latency_s: float = 0.0


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def prompt_hash(baseline: Baseline) -> str:
    """Hash of everything that defines the prompt for a baseline (texts + tool specs)."""
    system = "system_closed_book" if baseline == "B0" else "system_graph"
    tools = [FINAL_ANSWER_SPEC] if baseline == "B0" else [*TOOL_SPECS, FINAL_ANSWER_SPEC]
    names = [system, "user", "reask", "nudge", "tool_rejected"]
    if baseline == "B1R":
        names.append("verify_retry")
    texts = [load_prompt(name) for name in names]
    parts = [*texts, json.dumps(tools)]
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:12]


def to_agent_answer(raw: LLMAnswer, tools: GraphTools) -> AgentAnswer:
    """Map ATT&CK IDs to STIX IDs. Unknown IDs are kept verbatim, never repaired."""

    def stix(ext: str) -> str:
        return tools.to_stix(ext) or ext

    return AgentAnswer(
        answer=sorted({stix(a) for a in raw.answer}),
        evidence=[
            Triple(head=stix(t.head), relation=t.relation.strip(), tail=stix(t.tail))
            for t in raw.evidence
        ],
        confidence=raw.confidence,
        reasoning=raw.reasoning,
    )


def parse_final_answer(arguments: str) -> tuple[LLMAnswer | None, str | None]:
    """Validate final_answer arguments. Returns (answer, None) or (None, error)."""
    try:
        return LLMAnswer.model_validate_json(arguments), None
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
            for e in exc.errors()[:5]
        )
        return None, errors


def _count_results(result: dict[str, Any]) -> int | None:
    for key in ("n_triples", "n_results", "n_matches"):
        if key in result:
            return int(result[key])
    return None


class _Conversation:
    """Bookkeeping shared by both loops."""

    def __init__(self, client: ChatClient, run: AgentRun, messages: list[Message]) -> None:
        self.client = client
        self.run = run
        self.messages = messages

    def ask(self, tools: list[dict[str, Any]], tool_choice: str | dict[str, Any]) -> LLMResponse:
        with span(
            "llm.chat",
            {
                "gen_ai.request.model": self.client.model,
                "llm.n_messages": len(self.messages),
                "llm.tools_offered": [t["function"]["name"] for t in tools],
                "llm.tool_choice": tool_choice if isinstance(tool_choice, str) else "required",
            },
        ) as current:
            response = self.client.chat(self.messages, tools=tools, tool_choice=tool_choice)
            calls = response.message.get("tool_calls") or []
            set_attributes(
                current,
                {
                    "gen_ai.response.model": response.model,
                    "gen_ai.response.finish_reasons": [response.finish_reason or "none"],
                    "gen_ai.usage.input_tokens": response.prompt_tokens,
                    "gen_ai.usage.output_tokens": response.completion_tokens,
                    "llm.cache_hit": response.cache_hit,
                    "llm.latency_s": round(response.latency_s, 3),
                    "llm.tool_calls": [c["function"]["name"] for c in calls],
                    "llm.content": response.message.get("content"),
                    "llm.error": response.error,
                },
            )
            if response.error:
                mark_error(current, "provider rejected the model's tool call")
        self.run.n_llm_calls += 1
        if response.finish_reason == "tool_error":
            # The provider rejected the model's tool call; nothing to append. Tell the
            # model what went wrong so the next request differs (temperature 0).
            self.run.n_rejected_tool_calls += 1
            names = [t["function"]["name"] for t in tools]
            self.messages.append(
                {
                    "role": "user",
                    "content": load_prompt("tool_rejected")
                    .format(error=response.error, tools=", ".join(names))
                    .strip(),
                }
            )
        else:
            self.messages.append(response.message)
        self.run.prompt_tokens += response.prompt_tokens
        self.run.completion_tokens += response.completion_tokens
        self.run.cache_hits += int(response.cache_hit)
        self.run.latency_s += response.latency_s
        return response

    def tool_result(self, call_id: str, content: dict[str, Any] | str) -> None:
        text = content if isinstance(content, str) else json.dumps(content, separators=(",", ":"))
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    def handle_final(self, call: dict[str, Any], tools: GraphTools) -> bool:
        """Process a final_answer call. True if the run is finished (success or failure)."""
        with span("agent.final_answer") as current:
            raw, error = parse_final_answer(call["function"]["arguments"])
            set_attributes(
                current,
                {
                    "final.valid": raw is not None,
                    "final.validation_error": error,
                    "final.reask": error is not None and not self.run.reasked,
                    "final.n_answers": len(raw.answer) if raw else None,
                    "final.n_evidence": len(raw.evidence) if raw else None,
                    "final.confidence": raw.confidence if raw else None,
                },
            )
            if error is not None:
                mark_error(current, "final_answer failed schema validation")
        if raw is not None:
            self.run.raw_answer = raw
            self.run.answer = to_agent_answer(raw, tools)
            return True
        if self.run.reasked:
            self.run.failure, self.run.failure_detail = "invalid_output", error
            return True
        self.run.reasked = True
        self.tool_result(call["id"], load_prompt("reask").format(error=error))
        return False


def _run_tool(convo: _Conversation, tools: GraphTools, call: dict[str, Any]) -> None:
    """Execute one graph tool call (within budget) and append its result."""
    run = convo.run
    name = call["function"]["name"]
    with span(f"tool.{name}", {"tool.name": name, "tool.call_id": call["id"]}) as current:
        arguments: dict[str, Any] | str
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            arguments = call["function"]["arguments"]
        if run.n_tool_calls >= MAX_TOOL_CALLS:
            result: dict[str, Any] = {"error": "tool budget exhausted; call final_answer"}
        elif isinstance(arguments, dict):
            result = tools.call(name, arguments)
            run.n_tool_calls += 1
        else:
            result = {"error": "arguments are not valid JSON"}
            run.n_tool_calls += 1
        record = ToolCallRecord(
            name=name,
            arguments=arguments,
            n_results=_count_results(result),
            error=result.get("error"),
        )
        set_attributes(
            current,
            {
                "tool.arguments": arguments,
                "tool.n_results": record.n_results,
                "tool.error": record.error,
                "tool.budget_used": run.n_tool_calls,
                "tool.result": result,  # JSON, truncated to MAX_ATTRIBUTE_CHARS
            },
        )
        if record.error:
            mark_error(current, record.error)
    run.tool_calls.append(record)
    convo.tool_result(call["id"], result)


def retry_message(result: VerificationResult, tools: GraphTools) -> str:
    """Tell the model what the verifier rejected, in ATT&CK IDs.

    Only talks about what the model itself wrote. In particular a broken chain does not
    say which relation or type was expected next: that would hand over the template path.
    """

    def ext(node: str) -> str:
        return tools.to_external(node) if node in tools.graph else node

    def listing(items: list[str]) -> str:
        extra = len(items) - MAX_FEEDBACK_ITEMS
        return ", ".join(items[:MAX_FEEDBACK_ITEMS]) + (f" and {extra} more" if extra > 0 else "")

    problems = []
    for reason in result.reasons:
        triples = listing([f"({ext(t.head)}, {t.relation}, {ext(t.tail)})" for t in reason.triples])
        entities = listing([ext(e) for e in reason.entities])
        problems.append(
            {
                FailureCode.EMPTY_EVIDENCE: "You gave answers but cited no triples.",
                FailureCode.MISSING_TRIPLE: f"These triples are not in the graph: {triples}.",
                FailureCode.WRONG_RELATION: "These triples are real but do not belong to a "
                f"chain that answers the question: {triples}.",
                FailureCode.BROKEN_CHAIN: "The cited triples do not form a complete chain "
                "from the question entity; at least one hop is missing.",
                FailureCode.ANSWER_NOT_REACHED: "No complete chain of cited triples leads to "
                f"these answers: {entities}.",
            }[reason.code]
        )
    return load_prompt("verify_retry").format(problems="\n".join(f"- {p}" for p in problems))


def run_graph_agent(
    question: Question,
    tools: GraphTools,
    client: ChatClient,
    check: Callable[[AgentRun], VerificationResult | None] | None = None,
) -> AgentRun:
    """B1: tool-calling loop over the agent graph. With `check` it is B1R: one retry."""
    baseline: Baseline = "B1R" if check else "B1"
    run = AgentRun(
        question_id=question.id,
        baseline=baseline,
        model=client.model,
        prompt_hash=prompt_hash(baseline),
    )
    convo = _Conversation(
        client,
        run,
        [
            {"role": "system", "content": load_prompt("system_graph")},
            {"role": "user", "content": load_prompt("user").format(question=question.text)},
        ],
    )
    _answer_loop(convo, tools)
    if check is None or run.answer is None:
        return run
    result = check(run)
    if result is None or result.passed:
        return run

    run.retried = True
    run.first_answer, run.answer, run.raw_answer = run.answer, None, None
    run.reasked = False  # the second answer gets its own re-ask
    feedback = retry_message(result, tools)
    # Every tool call needs a reply, also those the model sent along with final_answer.
    last = max(i for i, m in enumerate(convo.messages) if m["role"] == "assistant")
    replied = {m["tool_call_id"] for m in convo.messages[last + 1 :] if m["role"] == "tool"}
    for call in convo.messages[last]["tool_calls"]:
        if call["id"] not in replied:
            is_final = call["function"]["name"] == FINAL_ANSWER
            convo.tool_result(call["id"], feedback if is_final else {"error": "not executed"})
    _answer_loop(convo, tools)
    return run


def _answer_loop(convo: _Conversation, tools: GraphTools) -> None:
    """Let the model call tools until it submits a final answer or fails."""
    run = convo.run
    all_tools = [*TOOL_SPECS, FINAL_ANSWER_SPEC]
    force_final = False
    max_calls = MAX_TOOL_CALLS - run.n_tool_calls + EXTRA_LLM_CALLS
    last_call = run.n_llm_calls + max_calls

    while run.n_llm_calls < last_call:
        open_tools = run.n_tool_calls < MAX_TOOL_CALLS and not force_final
        with span("agent.step", {"step": run.n_llm_calls + 1, "step.forced_final": not open_tools}):
            response = convo.ask(
                all_tools if open_tools else [FINAL_ANSWER_SPEC],
                "auto" if open_tools else FORCE_FINAL,
            )
            if response.finish_reason == "tool_error":
                continue
            calls = response.message.get("tool_calls") or []
            if not calls:
                # Plain text instead of a tool call: an invalid final output. The one
                # re-ask forces the final_answer tool.
                if run.reasked:
                    run.failure, run.failure_detail = "invalid_output", "no tool call"
                    return
                run.reasked = True
                force_final = True
                convo.messages.append({"role": "user", "content": load_prompt("nudge").strip()})
                continue
            for call in calls:
                name = call["function"]["name"]
                if name == FINAL_ANSWER:
                    if convo.handle_final(call, tools):
                        return
                    continue
                _run_tool(convo, tools, call)

    run.failure = "no_final_answer"
    run.failure_detail = f"no valid final_answer within {max_calls} LLM calls"


def run_closed_book(question: Question, tools: GraphTools, client: ChatClient) -> AgentRun:
    """B0: no graph access. `tools` is used only to map ATT&CK IDs to STIX IDs."""
    run = AgentRun(
        question_id=question.id, baseline="B0", model=client.model, prompt_hash=prompt_hash("B0")
    )
    convo = _Conversation(
        client,
        run,
        [
            {"role": "system", "content": load_prompt("system_closed_book")},
            {"role": "user", "content": load_prompt("user").format(question=question.text)},
        ],
    )
    for attempt in range(2):  # first attempt + one re-ask
        with span("agent.step", {"step": attempt + 1, "step.forced_final": True}):
            response = convo.ask([FINAL_ANSWER_SPEC], FORCE_FINAL)
            if response.finish_reason == "tool_error":
                run.failure_detail = response.error
                run.reasked = True
                continue
            calls = response.message.get("tool_calls") or []
            if not calls:
                run.failure, run.failure_detail = "invalid_output", "no tool call"
                return run
            if convo.handle_final(calls[0], tools):
                return run
    run.failure = run.failure or "invalid_output"
    return run


def run_baseline(
    baseline: Baseline,
    question: Question,
    tools: GraphTools,
    client: ChatClient,
    check: Callable[[AgentRun], VerificationResult | None] | None = None,
) -> AgentRun:
    if baseline == "B1R":
        if check is None:
            raise ValueError("B1R needs a verifier check")
        return run_graph_agent(question, tools, client, check)
    if baseline == "B1":
        return run_graph_agent(question, tools, client)
    return run_closed_book(question, tools, client)
