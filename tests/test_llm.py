"""LLM.structured: validation retry with the error fed back, then fallback model, with a usage record per call."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from scout.llm import LLM, LLMError, StructuredOutputError
from scout.nodes.brief import _llm_usage


class City(BaseModel):
    name: str


class StubModel:
    """Mimics with_structured_output(include_raw=True) results, in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def with_structured_output(self, schema, include_raw):
        stub = self

        class Runnable:
            def invoke(self, messages):
                stub.seen.append(messages)
                out = stub.outputs.pop(0)
                if isinstance(out, Exception):
                    raise out
                return out
        return Runnable()


BAD = {"raw": None, "parsed": None, "parsing_error": "field 'name' missing"}
GOOD = {"raw": None, "parsed": City(name="Pune"), "parsing_error": None}


def test_retry_sends_validation_error_back_to_model():
    primary = StubModel([BAD, GOOD])
    result, model, calls = LLM(primary, primary_name="p").structured(City, [HumanMessage("x")])
    assert result.name == "Pune" and model == "p"
    assert [(c.attempt, c.ok, c.is_fallback) for c in calls] == [(1, False, False), (2, True, False)]
    assert "field 'name' missing" in primary.seen[1][-1].content


def test_falls_back_to_second_model_after_provider_error():
    primary, fallback = StubModel([RuntimeError("429 quota")]), StubModel([GOOD])
    result, model, calls = LLM(primary, fallback, "p", "f").structured(City, [HumanMessage("x")])
    assert model == "f"
    assert [(c.model, c.ok, c.is_fallback) for c in calls] == [("p", False, False), ("f", True, True)]
    assert all(c.purpose == "City" for c in calls)


def test_raises_when_everything_fails():
    with pytest.raises(StructuredOutputError) as caught:
        LLM(StubModel([BAD, BAD]), StubModel([BAD, BAD])).structured(City, [HumanMessage("x")])
    assert len(caught.value.calls) == 4 and not any(c.ok for c in caught.value.calls)


def test_tokens_come_from_raw_message_usage_metadata():
    raw = AIMessage(content="", usage_metadata={"input_tokens": 120, "output_tokens": 15, "total_tokens": 135})
    _, _, calls = LLM(StubModel([{"raw": raw, "parsed": City(name="Pune"), "parsing_error": None}])) \
        .structured(City, [HumanMessage("x")])
    assert (calls[0].input_tokens, calls[0].output_tokens) == (120, 15)
    assert calls[0].seconds >= 0


def test_missing_usage_is_none_and_summary_reports_null_not_zero():
    no_usage = AIMessage(content="")  # usage_metadata is None
    _, _, calls = LLM(StubModel([{"raw": no_usage, "parsed": City(name="Pune"), "parsing_error": None}])) \
        .structured(City, [HumanMessage("x")])
    assert calls[0].input_tokens is None and calls[0].output_tokens is None
    summary = _llm_usage(calls)
    assert summary.input_tokens is None and summary.output_tokens is None
    assert summary.calls == 1 and summary.calls_without_token_usage == 1


def test_summary_sums_only_calls_that_reported_usage():
    with_usage = AIMessage(content="", usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55})
    _, _, calls = LLM(StubModel([RuntimeError("503")]),
                      StubModel([{"raw": with_usage, "parsed": City(name="Pune"), "parsing_error": None}]), "p", "f") \
        .structured(City, [HumanMessage("x")])
    summary = _llm_usage(calls)
    assert (summary.input_tokens, summary.output_tokens) == (50, 5)
    assert summary.calls_by_model == {"p": 1, "f": 1}
    assert (summary.fallback_calls, summary.failed_calls, summary.calls_without_token_usage) == (1, 1, 1)


class ToolStub:
    def __init__(self, result):
        self.result = result

    def bind_tools(self, tools):
        stub = self

        class Bound:
            def invoke(self, messages):
                if isinstance(stub.result, Exception):
                    raise stub.result
                return stub.result
        return Bound()


def test_tool_turn_falls_back_to_second_model():
    reply, model, calls = LLM(ToolStub(RuntimeError("429")), ToolStub(AIMessage(content="ok")), "p", "f") \
        .invoke_with_tools([], [HumanMessage("x")])
    assert model == "f" and reply.content == "ok"
    assert [(c.purpose, c.model, c.ok, c.is_fallback) for c in calls] == [
        ("search_tools", "p", False, False), ("search_tools", "f", True, True)]


def test_tool_turn_failure_carries_records():
    with pytest.raises(LLMError) as caught:
        LLM(ToolStub(RuntimeError("429")), ToolStub(RuntimeError("503")), "p", "f").invoke_with_tools([], [])
    assert [c.model for c in caught.value.calls] == ["p", "f"]
