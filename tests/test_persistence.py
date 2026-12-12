"""SQLite persistence: a paused run and saved preferences survive rebuilding the graph (a restart)."""

import logging

from langgraph.checkpoint.serde import jsonplus
from langgraph.types import Command

from scout.graph import build_graph, make_checkpointer, make_store
from scout.nodes.deps import Deps
from scout.tools import make_search_tool
from tests.fakes import (
    NOW,
    FakeJobsClient,
    FakeLLM,
    assessment,
    default_responses,
    plan,
    search_turn,
    synthetic_postings,
)
from tests.test_graph import QUESTIONS


def sqlite_graph(db, llm, jobs):
    """A fresh graph with fresh saver and store objects on the same file, as after a restart."""
    deps = Deps(llm=llm, search_tool=make_search_tool(jobs), now=lambda: NOW)
    return build_graph(deps, checkpointer=make_checkpointer(db), store=make_store(db))


def test_paused_run_resumes_after_graph_is_rebuilt_on_same_file(tmp_path, caplog, monkeypatch):
    db = tmp_path / "scout.sqlite"
    cfg = {"configurable": {"thread_id": "t1"}}
    first = sqlite_graph(db, FakeLLM(default_responses(RequestAssessment=[
        assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS)])),
        FakeJobsClient())
    result = first.invoke({"raw_request": "Engineer, Texas", "user_id": "u1"}, cfg)
    assert result["__interrupt__"][0].value["type"] == "clarification"
    del first

    llm = FakeLLM(default_responses(
        RequestAssessment=[assessment(role="Software Engineer", location="Austin", country="us")],
        SearchPlan=[plan("Software Engineer", "Austin", "us")]),
        tool_turns=[search_turn("Software Engineer", "Austin", "us")])
    jobs = FakeJobsClient(synthetic_postings(40, title="Software Engineer", location="Austin, Texas"), count=40)
    second = sqlite_graph(db, llm, jobs)
    assert second.get_state(cfg).next == ("ask_clarification",)

    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())  # LangGraph logs each type once per process
    with caplog.at_level(logging.WARNING, logger=jsonplus.logger.name):
        result = second.invoke(Command(resume=["Software", "Austin"]), cfg)
    assert "unregistered type" not in caplog.text  # the schema allowlist is kept on the SQLite saver
    qa = result["brief"].run_notes.questions_and_answers
    assert [q.answer for q in qa] == ["Software", "Austin"]
    assert result["request"].role == "Software Engineer" and jobs.calls


def test_preference_persists_across_graph_rebuilds(tmp_path):
    db = tmp_path / "scout.sqlite"
    first = sqlite_graph(db, FakeLLM(default_responses(RequestAssessment=[assessment(currency="USD")]),
                                     tool_turns=[search_turn()]), FakeJobsClient(synthetic_postings(40)))
    first.invoke({"raw_request": "Data Analyst, Bangalore in USD", "user_id": "u1"},
                 {"configurable": {"thread_id": "run1"}})

    second = sqlite_graph(db, FakeLLM(default_responses(), tool_turns=[search_turn()]),
                          FakeJobsClient(synthetic_postings(40)))
    result = second.invoke({"raw_request": "Data Analyst, Bangalore", "user_id": "u1"},
                           {"configurable": {"thread_id": "run2"}})
    assert result["request"].currency == "USD" and result["currency_source"] == "memory"


def test_default_checkpointer_and_store_stay_in_memory():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    assert isinstance(make_checkpointer(), InMemorySaver) and isinstance(make_store(), InMemoryStore)
