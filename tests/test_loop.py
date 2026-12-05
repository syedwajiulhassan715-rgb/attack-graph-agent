"""Tests for agent/loop.py with a scripted fake LLM (no network)."""

import json

import pytest

from kgagent.agent.llm import LLMResponse
from kgagent.agent.loop import (
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    parse_final_answer,
    prompt_hash,
    run_closed_book,
    run_graph_agent,
    to_agent_answer,
)
from kgagent.agent.schema import LLMAnswer, Question, Triple
from kgagent.graph.tools import GraphTools

QUESTION = Question(
    id="group_techniques--G0001",
    template="group_techniques",
    hops=1,
    text="Which techniques does Alpha Group use?",
    entity="intrusion-set--g1",
    entity_name="Alpha Group",
    answer=["attack-pattern--t1"],
    set="complete",
)

GOOD_FINAL = {
    "answer": ["T1000"],
    "evidence": [{"head": "G0001", "relation": "uses", "tail": "T1000"}],
    "confidence": 0.9,
    "reasoning": "Alpha Group uses Phishing.",
}


def tool_call(name, arguments, call_id="c1"):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def reply(*calls, content=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return LLMResponse(message=message, finish_reason="tool_calls", model="fake", prompt_tokens=10)


class FakeClient:
    model = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.requests.append(
            {"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice}
        )
        if not self.responses:
            raise AssertionError("fake client ran out of scripted responses")
        return self.responses.pop(0)


@pytest.fixture
def tools(mini_graph):
    return GraphTools(mini_graph)


# --- B1 graph agent ----------------------------------------------------------


def test_graph_agent_happy_path(tools):
    client = FakeClient(
        [
            reply(tool_call("find_entity", {"query": "Alpha Group"}, "c1")),
            reply(tool_call("final_answer", GOOD_FINAL, "c2")),
        ]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure is None
    assert run.answer.answer == ["attack-pattern--t1"]
    assert run.answer.evidence == [
        Triple(head="intrusion-set--g1", relation="uses", tail="attack-pattern--t1")
    ]
    assert run.raw_answer.answer == ["T1000"]
    assert run.n_tool_calls == 1 and run.n_llm_calls == 2
    assert run.tool_calls[0].name == "find_entity" and run.tool_calls[0].n_results == 1
    # The tool result was sent back with the matching tool_call_id.
    tool_msg = client.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"])["matches"][0]["id"] == "G0001"


def test_invalid_final_gets_one_reask_then_succeeds(tools):
    bad = {**GOOD_FINAL, "confidence": 1.7}
    client = FakeClient(
        [reply(tool_call("final_answer", bad, "c1")), reply(tool_call("final_answer", GOOD_FINAL))]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.reasked and run.failure is None
    reask = client.requests[1]["messages"][-1]
    assert reask["role"] == "tool" and "confidence" in reask["content"]


def test_two_invalid_finals_is_failure_not_repair(tools):
    bad = {**GOOD_FINAL, "confidence": 1.7}
    client = FakeClient(
        [reply(tool_call("final_answer", bad)), reply(tool_call("final_answer", bad))]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure == "invalid_output"
    assert run.answer is None and run.raw_answer is None
    assert "confidence" in run.failure_detail


def test_malformed_json_final_is_invalid(tools):
    client = FakeClient(
        [reply(tool_call("final_answer", "{not json")), reply(tool_call("final_answer", "[]"))]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure == "invalid_output"


def test_text_reply_gets_one_nudge(tools):
    client = FakeClient(
        [reply(content="I think T1000."), reply(tool_call("final_answer", GOOD_FINAL))]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure is None and run.reasked
    assert client.requests[1]["messages"][-1]["role"] == "user"
    # The re-ask forces final_answer.
    assert client.requests[1]["tool_choice"]["function"]["name"] == "final_answer"


def test_two_text_replies_fail(tools):
    client = FakeClient([reply(content="T1000"), reply(content="T1000 again")])
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure == "invalid_output" and run.failure_detail == "no tool call"


def test_tool_budget_forces_final_answer(tools):
    calls = [
        reply(tool_call("find_entity", {"query": "Alpha"}, f"c{i}")) for i in range(MAX_TOOL_CALLS)
    ]
    client = FakeClient([*calls, reply(tool_call("final_answer", GOOD_FINAL))])
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure is None
    assert run.n_tool_calls == MAX_TOOL_CALLS
    last = client.requests[-1]
    assert [t["function"]["name"] for t in last["tools"]] == ["final_answer"]
    assert last["tool_choice"] == {"type": "function", "function": {"name": "final_answer"}}
    assert client.requests[0]["tool_choice"] == "auto"


def test_tool_calls_beyond_budget_are_refused(tools):
    many = [
        tool_call("find_entity", {"query": "Alpha"}, f"c{i}") for i in range(MAX_TOOL_CALLS + 2)
    ]
    client = FakeClient([reply(*many), reply(tool_call("final_answer", GOOD_FINAL))])
    run = run_graph_agent(QUESTION, tools, client)
    assert run.n_tool_calls == MAX_TOOL_CALLS
    assert run.tool_calls[-1].error == "tool budget exhausted; call final_answer"


def test_never_finishing_is_failure(tools):
    # Model ignores forced final_answer and keeps calling other tools.
    client = FakeClient(
        [reply(tool_call("find_entity", {"query": "Alpha"}, f"c{i}")) for i in range(MAX_LLM_CALLS)]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure == "no_final_answer"
    assert run.n_llm_calls == MAX_LLM_CALLS


def test_tool_errors_are_recorded(tools):
    client = FakeClient(
        [
            reply(tool_call("no_such_tool", {}, "c1")),
            reply(tool_call("get_node", "{bad json", "c2")),
            reply(tool_call("final_answer", GOOD_FINAL, "c3")),
        ]
    )
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure is None
    assert "unknown tool" in run.tool_calls[0].error
    assert run.tool_calls[1].error == "arguments are not valid JSON"


def test_unknown_ids_are_kept_verbatim(tools):
    final = {
        **GOOD_FINAL,
        "answer": ["T1000", "T9999"],
        "evidence": [{"head": "G0001", "relation": "uses", "tail": "T9999"}],
    }
    client = FakeClient([reply(tool_call("final_answer", final))])
    run = run_graph_agent(QUESTION, tools, client)
    assert run.answer.answer == ["T9999", "attack-pattern--t1"]
    assert run.answer.evidence[0].tail == "T9999"


def test_token_and_cache_accounting(tools):
    responses = [reply(tool_call("final_answer", GOOD_FINAL))]
    responses[0].cache_hit = True
    run = run_graph_agent(QUESTION, tools, FakeClient(responses))
    assert run.prompt_tokens == 10 and run.cache_hits == 1


# --- B0 closed book ----------------------------------------------------------


def test_closed_book_only_offers_final_answer(tools):
    client = FakeClient([reply(tool_call("final_answer", GOOD_FINAL))])
    run = run_closed_book(QUESTION, tools, client)
    assert run.baseline == "B0" and run.failure is None
    assert run.answer.answer == ["attack-pattern--t1"]
    request = client.requests[0]
    assert [t["function"]["name"] for t in request["tools"]] == ["final_answer"]
    assert "no tools" in request["messages"][0]["content"]


def test_closed_book_reask_then_fail(tools):
    bad = {**GOOD_FINAL, "evidence": "none"}
    client = FakeClient(
        [reply(tool_call("final_answer", bad)), reply(tool_call("final_answer", bad))]
    )
    run = run_closed_book(QUESTION, tools, client)
    assert run.reasked and run.failure == "invalid_output"


# --- helpers -----------------------------------------------------------------


def test_parse_final_answer_errors_are_readable():
    answer, error = parse_final_answer(json.dumps({"answer": ["T1"]}))
    assert answer is None
    assert "evidence" in error and "confidence" in error


def test_to_agent_answer_dedupes_and_case_insensitive(tools):
    raw = LLMAnswer(answer=["t1000", "T1000"], evidence=[], confidence=0.5, reasoning="")
    assert to_agent_answer(raw, tools).answer == ["attack-pattern--t1"]


def test_prompt_hash_is_stable_and_differs_by_baseline():
    assert prompt_hash("B1") == prompt_hash("B1")
    assert prompt_hash("B0") != prompt_hash("B1")
    assert len(prompt_hash("B0")) == 12


# --- provider-rejected tool calls ---------------------------------------------


def rejected():
    return LLMResponse(
        message={"role": "assistant", "content": None},
        finish_reason="tool_error",
        model="fake",
        error="attempted to call tool 'commentary' which was not in request.tools",
    )


def test_rejected_tool_call_is_reported_and_loop_continues(tools):
    client = FakeClient([rejected(), reply(tool_call("final_answer", GOOD_FINAL))])
    run = run_graph_agent(QUESTION, tools, client)
    assert run.failure is None and run.n_rejected_tool_calls == 1
    feedback = client.requests[1]["messages"][-1]
    assert feedback["role"] == "user" and "commentary" in feedback["content"]
    assert "final_answer" in feedback["content"]
    # The rejected turn itself is not appended as an empty assistant message.
    assert all(m.get("content") is not None for m in client.requests[1]["messages"])


def test_closed_book_rejected_then_ok(tools):
    client = FakeClient([rejected(), reply(tool_call("final_answer", GOOD_FINAL))])
    run = run_closed_book(QUESTION, tools, client)
    assert run.failure is None and run.reasked


def test_closed_book_rejected_twice_fails(tools):
    run = run_closed_book(QUESTION, tools, FakeClient([rejected(), rejected()]))
    assert run.failure == "invalid_output" and "commentary" in run.failure_detail
