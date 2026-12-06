"""Tests for tracing/otel.py and the spans emitted by the agent loop and eval runner."""

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from kgagent.agent.loop import run_graph_agent
from kgagent.eval.run import answer_question
from kgagent.graph.tools import GraphTools
from kgagent.tracing import otel
from test_loop import GOOD_FINAL, QUESTION, FakeClient, reply, tool_call


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.setenv("KGAGENT_TRACING", "1")
    memory = InMemorySpanExporter()
    assert otel.setup_tracing(exporter=memory)
    yield memory
    otel.shutdown_tracing()


@pytest.fixture
def tools(mini_graph):
    return GraphTools(mini_graph)


def happy_client(final=GOOD_FINAL):
    return FakeClient(
        [
            reply(tool_call("find_entity", {"query": "Alpha Group"}, "c1")),
            reply(tool_call("final_answer", final, "c2")),
        ]
    )


def by_name(spans):
    out = {}
    for s in spans:
        out.setdefault(s.name, []).append(s)
    return out


def test_agent_loop_spans_and_nesting(exporter, tools):
    run_graph_agent(QUESTION, tools, happy_client())
    spans = by_name(exporter.get_finished_spans())

    assert len(spans["agent.step"]) == 2
    assert len(spans["llm.chat"]) == 2
    assert len(spans["tool.find_entity"]) == 1
    assert len(spans["agent.final_answer"]) == 1

    steps = {s.context.span_id: s for s in spans["agent.step"]}
    for child in [*spans["llm.chat"], *spans["tool.find_entity"], *spans["agent.final_answer"]]:
        assert child.parent.span_id in steps

    tool = spans["tool.find_entity"][0]
    assert tool.attributes["tool.name"] == "find_entity"
    assert tool.attributes["tool.n_results"] >= 1
    assert '"Alpha Group"' in tool.attributes["tool.arguments"]

    llm = spans["llm.chat"][0]
    assert llm.attributes["gen_ai.request.model"] == "fake"
    assert llm.attributes["gen_ai.usage.input_tokens"] == 10
    assert llm.attributes["llm.cache_hit"] is False
    assert list(llm.attributes["llm.tool_calls"]) == ["find_entity"]

    final = spans["agent.final_answer"][0]
    assert final.attributes["final.valid"] is True
    assert final.attributes["final.confidence"] == 0.9


def test_tool_error_marks_span(exporter, tools):
    client = FakeClient(
        [
            reply(tool_call("get_node", {"entity_id": "NOPE"}, "c1")),
            reply(tool_call("final_answer", GOOD_FINAL, "c2")),
        ]
    )
    run_graph_agent(QUESTION, tools, client)
    tool = by_name(exporter.get_finished_spans())["tool.get_node"][0]
    assert tool.status.status_code == StatusCode.ERROR
    assert tool.attributes["tool.error"]


def test_invalid_final_answer_is_traced(exporter, tools):
    client = FakeClient(
        [
            reply(tool_call("final_answer", {"answer": ["T1000"]}, "c1")),
            reply(tool_call("final_answer", GOOD_FINAL, "c2")),
        ]
    )
    run_graph_agent(QUESTION, tools, client)
    finals = by_name(exporter.get_finished_spans())["agent.final_answer"]
    assert [f.attributes["final.valid"] for f in finals] == [False, True]
    assert finals[0].attributes["final.reask"] is True
    assert finals[0].status.status_code == StatusCode.ERROR


def test_root_span_and_verify_span(exporter, tools, mini_graph):
    record = answer_question("B1", QUESTION, tools, happy_client(), mini_graph, set())
    spans = by_name(exporter.get_finished_spans())

    (root,) = spans["answer_question"]
    assert root.parent is None
    assert root.attributes["question.id"] == QUESTION.id
    assert root.attributes["template"] == "group_techniques"
    assert root.attributes["hops"] == 1
    assert root.attributes["set"] == "complete"
    assert root.attributes["baseline"] == "B1"
    assert list(root.attributes["answer"]) == ["T1000"]
    assert list(root.attributes["evidence"]) == ["G0001 -uses-> T1000"]
    assert root.attributes["eval.exact_match"] is True
    assert root.attributes["verify.passed"] is True

    (verify,) = spans["verify"]
    assert verify.parent.span_id == root.context.span_id
    assert verify.attributes["verify.passed"] is True
    assert list(verify.attributes["verify.codes"]) == []
    assert verify.status.status_code != StatusCode.ERROR

    # Every span of the run belongs to the one trace.
    assert {s.context.trace_id for s in exporter.get_finished_spans()} == {root.context.trace_id}
    assert record.verify_passed is True


def test_failed_verification_is_marked(exporter, tools, mini_graph):
    no_evidence = {**GOOD_FINAL, "evidence": []}
    answer_question("B1", QUESTION, tools, happy_client(no_evidence), mini_graph, set())
    (verify,) = by_name(exporter.get_finished_spans())["verify"]
    assert verify.attributes["verify.passed"] is False
    assert list(verify.attributes["verify.codes"]) == ["EMPTY_EVIDENCE"]
    assert verify.status.status_code == StatusCode.ERROR


def test_tracing_off_with_env(monkeypatch, tools):
    monkeypatch.setenv("KGAGENT_TRACING", "0")
    memory = InMemorySpanExporter()
    assert otel.setup_tracing(exporter=memory) is False
    run = run_graph_agent(QUESTION, tools, happy_client())
    assert run.answer is not None
    assert memory.get_finished_spans() == ()


def test_unreachable_collector_disables_tracing(monkeypatch, capsys):
    monkeypatch.setenv("KGAGENT_TRACING", "1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:9/v1/traces")
    assert otel.setup_tracing() is False
    assert "no OTLP collector" in capsys.readouterr().err


def test_attribute_encoding():
    assert otel._attribute_value(None) is None
    assert otel._attribute_value(3) == 3
    assert otel._attribute_value(["a", "b"]) == ["a", "b"]
    assert otel._attribute_value({"k": [1, 2]}) == '{"k":[1,2]}'
    assert otel._attribute_value([1, "a"]) == '[1,"a"]'
    assert len(otel._attribute_value("x" * 10_000)) == otel.MAX_ATTRIBUTE_CHARS
