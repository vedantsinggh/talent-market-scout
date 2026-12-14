"""Failure paths: what the agent does when the LLM, the user's input, the API or the
data misbehaves. Each test names the failure and the behaviour the brief relies on."""

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import analysis
from scout.adzuna import AdzunaError
from scout.llm import LLMError, StructuredOutputError
from scout.normalize import normalize_posting
from scout.schemas import ClarificationQuestion
from tests.fakes import FakeJobsClient, FakeLLM, assessment, default_responses, search_turn, synthetic_postings
from tests.fakes import synthetic_raw_posting
from tests.test_adzuna_and_tool import OK_BODY, client_with
from tests.test_graph import make_graph, run


# --- LLM failures ------------------------------------------------------------------

def test_assessment_failure_asks_for_location_instead_of_guessing_a_country():
    llm = FakeLLM(default_responses(RequestAssessment=[StructuredOutputError("bad json")]))
    jobs = FakeJobsClient(synthetic_postings(40))
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    payload = result["__interrupt__"][0].value
    assert [q["topic"] for q in payload["questions"]] == ["location"]
    assert jobs.calls == []  # no search with a guessed country


def test_plan_failure_falls_back_to_the_requested_title_and_still_finishes():
    llm = FakeLLM(default_responses(SearchPlan=[StructuredOutputError("bad json")]), tool_turns=[search_turn()])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")

    assert result["search_plan"].title_variants == ["Data Analyst"]
    assert result["brief"].run_notes.postings_analysed == 40
    assert any("Search plan fell back to rules" in a for a in result["brief"].run_notes.assumptions)


def test_search_model_failure_mid_attempt_keeps_results_already_fetched():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn(), LLMError("provider down")])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")

    assert result["brief"].run_notes.postings_analysed == 40
    assert any("failed mid-attempt" in a for a in result["brief"].run_notes.assumptions)


def test_tool_call_with_invalid_arguments_is_reported_not_fatal():
    bad = AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"location": "Bangalore"},
                                             "id": "bad_1", "type": "tool_call"}])
    llm = FakeLLM(default_responses(), tool_turns=[bad])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40))), "Data Analyst, Bangalore")

    errors = result["brief"].run_notes.errors
    assert errors and errors[0].startswith("search_jobs call failed")
    assert result["brief"].run_notes.insufficient_evidence


# --- Human input -------------------------------------------------------------------

QUESTIONS = [ClarificationQuestion(topic="role", question="Which kind of engineer?"),
             ClarificationQuestion(topic="location", question="Which city?")]


def ambiguous_graph():
    llm = FakeLLM(default_responses(RequestAssessment=[
        assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS),
        assessment(role="Software Engineer", location="Austin", country="us"),
    ]), tool_turns=[search_turn("Software Engineer", "Austin", "us")])
    jobs = FakeJobsClient(synthetic_postings(40, title="Software Engineer", location="Austin, Texas"))
    return make_graph(llm, jobs)


@pytest.mark.parametrize("reply, expected", [
    ({"Which kind of engineer?": "Software"}, ["Software", "(no answer)"]),  # web form keyed by question
    (["Software"], ["Software", "(no answer)"]),  # fewer answers than questions
    ("Software, in Austin", ["Software, in Austin", "(no answer)"]),  # one free-text reply
])
def test_answers_in_any_shape_map_onto_the_questions(reply, expected):
    graph = ambiguous_graph()
    _, cfg = run(graph, "Engineer, Texas")
    graph.invoke(Command(resume=reply), cfg)
    answers = [qa.answer for qa in graph.get_state(cfg).values["clarifications"]]
    assert answers == expected


def test_invalid_plan_edit_is_rejected_and_the_original_plan_kept():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: AIMessage(content="ok"))
    graph = make_graph(llm, FakeJobsClient())
    _, cfg = run(graph, "Data Analyst, Bangalore", approve=True)
    graph.invoke(Command(resume={"action": "edit", "plan": {"max_days_old": 0, "target_postings": 9999}}), cfg)

    state = graph.get_state(cfg).values
    assert state["plan_feedback"].startswith("Edit rejected (2 invalid fields)")
    assert state["search_plan"].target_postings == 100  # the planner's value, not the edit


# --- Jobs API ----------------------------------------------------------------------

def test_network_error_is_retried(tmp_path):
    client = client_with([httpx.ConnectError("refused"), httpx.Response(200, json=OK_BODY)], tmp_path)
    assert client.search("in", "x", "", 30, 1).count == 2


def test_http_200_with_non_json_body_is_an_error_not_a_crash(tmp_path):
    client = client_with([httpx.Response(200, text="<html>maintenance</html>")], tmp_path)
    with pytest.raises(AdzunaError, match="non-JSON"):
        client.search("in", "x", "", 30, 1)


# --- Messy pay data ----------------------------------------------------------------

def test_salaries_in_a_second_currency_are_dropped_and_reported():
    inr = [normalize_posting(synthetic_raw_posting(i, salary=(1_000_000, 1_200_000)), "in", "x") for i in range(5)]
    gbp = [normalize_posting(synthetic_raw_posting(10 + i, salary=(50_000, 60_000)), "gb", "x") for i in range(2)]
    stats, notes = analysis.compute_compensation(inr + gbp, None, {})
    assert stats.currency == "INR" and stats.advertised_count == 5
    assert "Dropped 2 salaries not in INR." in notes


def test_zero_salary_is_ignored():
    zero = normalize_posting(synthetic_raw_posting(1, salary=(0, 0)), "in", "x")
    paid = normalize_posting(synthetic_raw_posting(2, salary=(900_000, 1_100_000)), "in", "x")
    salaries, predicted = analysis.normalize_salaries([zero, paid])
    assert [s.posting_id for s in salaries] == [paid.id] and predicted == 0


def test_malformed_fx_rate_entries_are_skipped():
    assert analysis.parse_fx_rates("INR:USD=0.012, GBP:USD=abc, ,usd:eur=0.9") == {
        ("INR", "USD"): 0.012, ("USD", "EUR"): 0.9}


def test_currency_without_period_ceilings_is_read_as_annual():
    assert analysis.infer_annual(50, "BRL") == (50, "annual")  # BRL has no configured ceilings
