"""Drive the Streamlit UI headlessly through pause -> answers -> brief (fakes, no API calls)."""

from pathlib import Path
from unittest import mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from scout.graph import build_graph
from scout.nodes.deps import Deps
from scout.tools import make_search_tool
from tests.fakes import NOW, FakeJobsClient, FakeLLM, assessment, default_responses, search_turn, synthetic_postings
from tests.test_graph import QUESTIONS

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def fresh_cached_graph():
    """st.cache_resource outlives one AppTest: without this, a later test gets an earlier test's graph."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def submit(at: AppTest, label: str) -> AppTest:
    button = next(b for b in at.get("button") if b.proto.label == label)
    return button.click().run()


def test_ui_pauses_for_questions_then_shows_brief():
    llm = FakeLLM(default_responses(RequestAssessment=[
        assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS),
        assessment(role="Data Analyst", location="Austin", country="us")]), tool_turns=[search_turn()])
    graph = build_graph(Deps(llm=llm, search_tool=make_search_tool(
        FakeJobsClient(synthetic_postings(40), count=40)), now=lambda: NOW))

    with mock.patch("scout.graph.build_default_graph", return_value=graph):
        at = AppTest.from_file(APP, default_timeout=60).run()
        next(t for t in at.text_input if t.label == "Hiring request").input("Engineer, Texas")
        at = submit(at, "Scout the market")
        assert any("clarification" in s.value for s in at.subheader)

        at = submit(at, "Continue")  # accept the default radio options
        assert not at.exception
        assert any("Data Analyst" in s.value for s in at.subheader)
        assert len(at.get("download_button")) == 2


def test_ui_shows_budget_and_offers_cache_only_when_short():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn()])
    graph = build_graph(Deps(llm=llm, search_tool=make_search_tool(
        FakeJobsClient(synthetic_postings(40), count=40)), now=lambda: NOW), live_calls_left=lambda: 3)

    with mock.patch("scout.graph.build_default_graph", return_value=graph) as build, \
            mock.patch("scout.adzuna.live_calls_left", return_value=3):
        at = AppTest.from_file(APP, default_timeout=60).run()
        assert any("Adzuna live calls left: 3" in c.value for c in at.sidebar.caption)
        next(c for c in at.checkbox if c.label == "Let me review the search plan").check()
        next(t for t in at.text_input if t.label == "Hiring request").input("Data Analyst, Bangalore")
        at = submit(at, "Scout the market")
        assert any("Not enough live Adzuna calls" in w.value for w in at.warning)

        at = submit(at, "Approve, cached data only")
        assert not at.exception
        assert any(call.kwargs.get("cache_only") for call in build.call_args_list)
        assert any("Data Analyst" in s.value for s in at.subheader)
