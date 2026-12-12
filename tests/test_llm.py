"""LLM.structured: validation retry with the error fed back, then fallback model."""

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from scout.llm import LLM, StructuredOutputError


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
    result, model = LLM(primary, primary_name="p").structured(City, [HumanMessage("x")])
    assert result.name == "Pune" and model == "p"
    assert "field 'name' missing" in primary.seen[1][-1].content


def test_falls_back_to_second_model_after_provider_error():
    primary, fallback = StubModel([RuntimeError("429 quota")]), StubModel([GOOD])
    result, model = LLM(primary, fallback, "p", "f").structured(City, [HumanMessage("x")])
    assert model == "f"


def test_raises_when_everything_fails():
    with pytest.raises(StructuredOutputError):
        LLM(StubModel([BAD, BAD]), StubModel([BAD, BAD])).structured(City, [HumanMessage("x")])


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
    from langchain_core.messages import AIMessage
    reply, model = LLM(ToolStub(RuntimeError("429")), ToolStub(AIMessage(content="ok")), "p", "f") \
        .invoke_with_tools([], [HumanMessage("x")])
    assert model == "f" and reply.content == "ok"
