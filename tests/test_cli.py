"""CLI: budget shown at start, and --thread resumes a paused run after a restart (fakes, SQLite in tmp_path)."""

import pytest

from scout import cli, config
from scout.graph import build_graph
from scout.nodes.deps import Deps
from scout.tools import make_search_tool
from tests.fakes import NOW, FakeJobsClient, FakeLLM, assessment, default_responses, plan, search_turn, \
    synthetic_postings
from tests.test_graph import QUESTIONS


def test_thread_flag_resumes_paused_run_after_restart(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "SCOUT_DB_PATH", str(tmp_path / "scout.sqlite"))
    monkeypatch.setattr(cli, "live_calls_left", lambda: 7)
    monkeypatch.setattr(cli.uuid, "uuid4", lambda: "thread-1")
    llms = [
        FakeLLM(default_responses(RequestAssessment=[
            assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS)])),
        FakeLLM(default_responses(
            RequestAssessment=[assessment(role="Software Engineer", location="Austin", country="us")],
            SearchPlan=[plan("Software Engineer", "Austin", "us")]),
            tool_turns=[search_turn("Software Engineer", "Austin", "us")]),
    ]
    jobs = FakeJobsClient(synthetic_postings(40, title="Software Engineer", location="Austin, Texas"), count=40)
    monkeypatch.setattr(cli, "build_default_graph", lambda checkpointer, store, cache_only=False: build_graph(
        Deps(llm=llms.pop(0), search_tool=make_search_tool(jobs), now=lambda: NOW), checkpointer, store))

    def quit_at_prompt(prompt):
        raise KeyboardInterrupt  # the process stops while waiting for answers
    monkeypatch.setattr("builtins.input", quit_at_prompt)
    with pytest.raises(KeyboardInterrupt):
        cli.run("Engineer, Texas", approve_plan=False, user_id="u1", save_dir=None)
    out = capsys.readouterr().out
    assert "Adzuna live calls left: 7" in out and "resume with --thread thread-1" in out

    answers = iter(["Software", "Austin"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    state = cli.run(None, approve_plan=False, user_id="u1", save_dir=tmp_path / "out", thread="thread-1")
    assert [q.answer for q in state["brief"].run_notes.questions_and_answers] == ["Software", "Austin"]
    assert '"request": "Engineer, Texas"' in (tmp_path / "out" / "interaction.json").read_text()


def test_thread_flag_with_unknown_thread_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCOUT_DB_PATH", str(tmp_path / "scout.sqlite"))
    monkeypatch.setattr(cli, "build_default_graph", lambda checkpointer, store, cache_only=False: build_graph(
        Deps(llm=FakeLLM(default_responses()), search_tool=make_search_tool(FakeJobsClient())), checkpointer, store))
    with pytest.raises(SystemExit, match="No saved run for thread nope"):
        cli.run(None, approve_plan=False, user_id="u1", save_dir=None, thread="nope")


def test_plan_review_prompt_shows_budget_and_offers_cache_only(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "c")
    answer = cli.review_plan({"type": "plan_review", "plan": {}, "live_calls_left": 3,
                              "max_search_calls": 8, "budget_short": True})
    out = capsys.readouterr().out
    assert "Adzuna live calls left: 3" in out and "cached data only" in out
    assert answer == {"action": "approve", "cache_only": True}
