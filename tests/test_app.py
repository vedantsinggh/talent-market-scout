"""Drive the Streamlit UI headlessly through pause -> answers -> brief (fakes, no API calls)."""

from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from scout.graph import build_graph
from scout.nodes.deps import Deps
from scout.tools import make_search_tool
from tests.fakes import NOW, FakeJobsClient, FakeLLM, assessment, default_responses, search_turn, synthetic_postings
from tests.test_graph import QUESTIONS

APP = str(Path(__file__).resolve().parent.parent / "app.py")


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
