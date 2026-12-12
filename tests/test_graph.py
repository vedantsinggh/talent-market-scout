"""Graph integration tests: real LangGraph runtime, fake LLM, synthetic job data."""

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import config
from scout.adzuna import AdzunaError
from scout.graph import build_graph
from scout.guard import untraced_numbers
from scout.llm import StructuredOutputError
from scout.nodes.brief import build_facts
from scout.nodes.deps import Deps
from scout.schemas import BriefNarrative, ClarificationQuestion
from scout.tools import make_search_tool
from scout.nodes.search import with_work_mode
from tests.fakes import (
    NOW,
    FakeJobsClient,
    FakeLLM,
    assessment,
    default_responses,
    plan,
    search_turn,
    synthetic_postings,
    synthetic_raw_posting,
)


def make_graph(llm, jobs, store=None, live_calls_left=None):
    return build_graph(Deps(llm=llm, search_tool=make_search_tool(jobs), now=lambda: NOW), store=store,
                       live_calls_left=live_calls_left)


def run(graph, request, thread="t1", user="u1", approve=False):
    config_ = {"configurable": {"thread_id": thread}}
    result = graph.invoke({"raw_request": request, "user_id": user, "require_plan_approval": approve}, config_)
    return result, config_


def visited(graph, config_):
    """Node names in execution order: each checkpoint records which nodes run next."""
    history = list(graph.get_state_history(config_))[::-1]
    return [name for snap in history for name in snap.next]


QUESTIONS = [ClarificationQuestion(topic="role", question="Which kind of engineer?", options=["Software", "Civil"]),
             ClarificationQuestion(topic="location", question="All of Texas or one city?", options=["Austin", "All"])]


# --- Decision 1: clarify or skip ------------------------------------------------

def test_clear_request_skips_clarification_and_produces_brief():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn(pages=(1, 2))])
    jobs = FakeJobsClient(synthetic_postings(80), count=209)
    result, cfg = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    assert "__interrupt__" not in result
    assert result["clarifications"] == [] if "clarifications" in result else True
    brief = result["brief"]
    assert brief.run_notes.postings_analysed == 80 and brief.run_notes.matched_total == 209
    assert brief.hiring_outlook.label in {"Favourable", "Competitive", "Hard to fill"}
    assert all(i.confidence in {"High", "Medium", "Low"} for i in brief.insights)
    assert "## Insights" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_on_same_thread():
    llm = FakeLLM(default_responses(RequestAssessment=[
        assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS),
        assessment(role="Software Engineer", location="Austin", country="us"),
    ], SearchPlan=[__import__("tests.fakes", fromlist=["plan"]).plan("Software Engineer", "Austin", "us")]),
        tool_turns=[search_turn("Software Engineer", "Austin", "us")])
    jobs = FakeJobsClient(synthetic_postings(45, title="Software Engineer", location="Austin, Texas"), count=400)
    graph = make_graph(llm, jobs)

    result, cfg = run(graph, "Engineer, Texas")
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "clarification" and len(payload["questions"]) == 2
    assert graph.get_state(cfg).next == ("ask_clarification",)
    assert jobs.calls == []  # no API call before the user answers

    result = graph.invoke(Command(resume=["Software", "Austin"]), cfg)
    assert "brief" in result
    qa = result["brief"].run_notes.questions_and_answers
    assert [(q.question, q.answer) for q in qa] == [("Which kind of engineer?", "Software"),
                                                   ("All of Texas or one city?", "Austin")]
    # assess ran twice (before and after answers); the question LLM call was not repeated on resume
    assert llm.calls["RequestAssessment"] == 2
    assert visited(graph, cfg).count("ask_clarification") == 1


def test_resume_with_other_thread_id_does_not_continue_paused_run():
    llm = FakeLLM(default_responses(RequestAssessment=[
        assessment(clear=False, questions=QUESTIONS[:1])]))
    graph = make_graph(llm, FakeJobsClient())
    run(graph, "Engineer, Texas", thread="paused")
    assert graph.get_state({"configurable": {"thread_id": "other"}}).values == {}
    assert graph.get_state({"configurable": {"thread_id": "paused"}}).next == ("ask_clarification",)


def test_vague_answers_stop_after_max_rounds():
    unclear = assessment(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS[:1])
    final = assessment(role="Software Engineer", location="Texas", country="us")
    llm = FakeLLM(default_responses(RequestAssessment=[unclear, unclear, final]),
                  tool_turns=[search_turn("Software Engineer", "Texas", "us")])
    jobs = FakeJobsClient(synthetic_postings(40, title="Software Engineer"), count=300)
    graph = make_graph(llm, jobs)
    _, cfg = run(graph, "Engineer, Texas")
    graph.invoke(Command(resume="not sure"), cfg)
    result = graph.invoke(Command(resume=""), cfg)
    assert "brief" in result
    assert result["clarification_rounds"] == config.MAX_CLARIFICATION_ROUNDS
    assert result["brief"].run_notes.questions_and_answers[-1].answer == "(no answer)"


# --- Second pause: plan review --------------------------------------------------

def test_plan_review_pause_applies_user_edit():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: AIMessage(content="ok"))
    graph = make_graph(llm, FakeJobsClient())
    result, cfg = run(graph, "Data Analyst, Bangalore", approve=True)
    assert result["__interrupt__"][0].value["type"] == "plan_review"
    graph.invoke(Command(resume={"action": "edit", "plan": {"max_days_old": 14}}), cfg)
    state = graph.get_state(cfg).values
    assert state["search_plan"].max_days_old <= 90  # edited then possibly broadened
    assert state["plan_feedback"] == "User edited: max_days_old."


def test_plan_review_shows_live_call_budget():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: AIMessage(content="ok"))
    jobs = FakeJobsClient()
    result, _ = run(make_graph(llm, jobs, live_calls_left=lambda: 20), "Data Analyst, Bangalore", approve=True)
    payload = result["__interrupt__"][0].value
    assert payload["live_calls_left"] == 20 and payload["max_search_calls"] == config.MAX_SEARCH_CALLS_PER_RUN
    assert payload["budget_short"] is False and jobs.calls == []  # shown before any search


def test_plan_review_flags_short_budget_and_records_cache_only_choice():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: AIMessage(content="ok"))
    graph = make_graph(llm, FakeJobsClient(), live_calls_left=lambda: config.MAX_SEARCH_CALLS_PER_RUN - 1)
    result, cfg = run(graph, "Data Analyst, Bangalore", approve=True)
    assert result["__interrupt__"][0].value["budget_short"] is True
    graph.invoke(Command(resume={"action": "approve", "cache_only": True}), cfg)
    assert graph.get_state(cfg).values["plan_feedback"] == "Plan approved without changes. Search limited to cached data."


def test_plan_review_budget_unknown_without_counter():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: AIMessage(content="ok"))
    result, _ = run(make_graph(llm, FakeJobsClient()), "Data Analyst, Bangalore", approve=True)
    payload = result["__interrupt__"][0].value
    assert payload["live_calls_left"] is None and payload["budget_short"] is False


# --- Tool calling ---------------------------------------------------------------

def test_postings_arrive_through_model_tool_calls():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn(pages=(1,))])
    jobs = FakeJobsClient(synthetic_postings(40), count=40)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")
    ai = [m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    tools = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert ai and tools and tools[0].tool_call_id == ai[0].tool_calls[0]["id"]
    assert jobs.calls[0]["keywords"] == "Data Analyst"  # args chosen by the model


def test_tool_calls_trimmed_to_budget():
    turn = search_turn(pages=tuple(range(1, 8)))  # model asks for 7 pages
    llm = FakeLLM(default_responses(), tool_turns=[turn])
    jobs = FakeJobsClient(synthetic_postings(60), count=60)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")
    assert len(jobs.calls) <= config.MAX_SEARCH_CALLS_PER_RUN
    assert any("allowed by budget" in a for a in result["brief"].run_notes.assumptions)


# --- Work mode ------------------------------------------------------------------

def test_only_remote_work_mode_changes_search_keywords():
    assert with_work_mode("Data Analyst", "remote") == "Data Analyst remote"
    assert with_work_mode("Remote Data Analyst", "remote") == "Remote Data Analyst"  # not added twice
    for mode in ("onsite", "hybrid", "any"):
        assert with_work_mode("Data Analyst", mode) == "Data Analyst"


def test_remote_request_flows_into_plan_search_keywords_and_facts():
    llm = FakeLLM(default_responses(RequestAssessment=[assessment(work_mode="remote")]),
                  tool_turns=[search_turn()])  # the model's keywords omit "remote"
    postings = synthetic_postings(40)
    for raw in postings[:10]:
        raw["description"] = "Remote role. " + raw["description"]
    jobs = FakeJobsClient(postings, count=40)
    result, _ = run(make_graph(llm, jobs), "Remote Data Analyst, Bangalore")

    assert result["search_plan"].work_mode == "remote"
    assert [c["keywords"] for c in jobs.calls] == ["Data Analyst remote"]
    assert result["stats"].remote.mentions == 10 and result["stats"].remote.searched_with_remote_keyword == 40
    facts = build_facts(result, result["stats"])
    assert "10 of 40 postings (25%) mention remote" in facts
    assert "Requested work mode: remote. 40 of 40 analysed postings came from searches" in facts
    assert "work mode: remote" in result["brief_markdown"]


def test_plan_driven_fallback_also_adds_remote_keyword():
    llm = FakeLLM(default_responses(RequestAssessment=[assessment(work_mode="remote")]),
                  tool_turns=[RuntimeError("model down")])
    jobs = FakeJobsClient(synthetic_postings(40), count=40)
    run(make_graph(llm, jobs), "Remote Data Analyst, Bangalore")
    assert jobs.calls[0]["keywords"] == "Data Analyst remote"


# --- Decision 2: enough postings or broaden ---------------------------------------

def test_too_few_postings_broadens_twice_then_reports_insufficient_evidence():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: (
        search_turn() if not isinstance(msgs[-1], ToolMessage) else AIMessage(content="done")))
    jobs = FakeJobsClient(synthetic_postings(5), count=5)
    result, cfg = run(make_graph(llm, jobs), "Data Analyst, Bangalore")
    notes = result["brief"].run_notes
    assert notes.broaden_attempts == 2 and notes.insufficient_evidence
    assert result["brief"].insights[0].id == "coverage" and result["brief"].insights[0].confidence == "Low"
    assert result["search_plan"].location == ""  # second broaden widened to the whole country


def test_api_down_still_returns_honest_brief():
    llm = FakeLLM(default_responses(), tool_turns=lambda msgs: (
        search_turn() if not isinstance(msgs[-1], ToolMessage) else AIMessage(content="stop")))
    jobs = FakeJobsClient(error=AdzunaError("Adzuna unavailable after 3 attempts (HTTP 503)"))
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")
    brief = result["brief"]
    assert brief.run_notes.postings_analysed == 0
    assert brief.run_notes.errors and "503" in brief.run_notes.errors[0]
    assert brief.recommendations.salary_band is None


# --- Batching with Send -------------------------------------------------------

def test_more_than_200_postings_are_split_into_parallel_batches(monkeypatch):
    monkeypatch.setattr(config, "MAX_SEARCH_CALLS_PER_ATTEMPT", 6)  # default budget caps one attempt at 200
    llm = FakeLLM(default_responses(), tool_turns=[search_turn(pages=(1, 2, 3, 4)),
                                                    search_turn("Data Analyst", pages=(5, 6))])
    jobs = FakeJobsClient(synthetic_postings(260), count=1500)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")
    analysed = result["brief"].run_notes.postings_analysed
    assert analysed > 200
    expected_batches = -(-analysed // config.SKILL_BATCH_SIZE)
    assert llm.calls["BatchSkills"] == expected_batches
    assert len({e.posting_id for e in result["skill_extractions"]}) == analysed
    # every parallel branch's usage record survives the operator.add merge
    assert sum(c.purpose == "BatchSkills" for c in result["llm_calls"]) == expected_batches


# --- Output integrity -------------------------------------------------------------

def test_invented_number_in_prose_is_replaced_by_template():
    lying = BriefNarrative(summary="There are 9999 openings.", recommended_title="Data Analyst",
                           outlook_reason="Demand grew 50%.")
    llm = FakeLLM(default_responses(BriefNarrative=[lying, lying]), tool_turns=[search_turn()])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")
    brief = result["brief"]
    assert "9999" not in brief.summary
    facts = build_facts(result, result["stats"])
    assert untraced_numbers(brief.summary, facts) == []
    assert llm.calls["BriefNarrative"] == 2


def test_structured_output_failure_falls_back_without_crashing():
    llm = FakeLLM(default_responses(
        BatchSkills=[StructuredOutputError("bad json")],
        BriefNarrative=[StructuredOutputError("bad json")]), tool_turns=[search_turn()])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")
    brief = result["brief"]
    assert brief.summary and brief.recommendations.top_skills  # dictionary fallback found SQL etc.
    assert any("dictionary matching" in a for a in brief.run_notes.assumptions)
    assert brief.run_notes.llm_usage.failed_calls == 2  # the skill batch and the brief prose


# --- LLM usage accounting ------------------------------------------------------

def test_llm_usage_totals_across_full_run_with_fallback():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn(pages=(1, 2))], fallback_for={"SearchPlan"})
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(80), count=209)), "Data Analyst, Bangalore")
    usage = result["brief"].run_notes.llm_usage
    answered = sum(llm.calls.values()) + llm.tool_calls_made  # one answer per scripted call
    assert answered == 1 + 1 + 2 + llm.calls["BatchSkills"] + 1  # assess, plan, two search turns, batches, brief
    assert usage.calls == answered + 1  # plus the failed primary call before the fallback
    assert usage.calls_by_model == {"fake-llm": answered, "fake-fallback": 1}
    assert (usage.fallback_calls, usage.failed_calls, usage.calls_without_token_usage) == (1, 1, 1)
    assert (usage.input_tokens, usage.output_tokens) == (100 * answered, 20 * answered)
    assert usage.seconds == 0.5 * usage.calls
    assert "- LLM calls:" in result["brief_markdown"]


def test_llm_usage_is_null_when_provider_reports_none():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn()], usage=None)
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")
    usage = result["brief"].run_notes.llm_usage
    assert usage.calls > 0 and usage.calls_without_token_usage == usage.calls
    assert usage.input_tokens is None and usage.output_tokens is None
    assert "tokens unknown in / unknown out" in result["brief_markdown"]


def test_skills_hallucinated_by_model_are_not_counted():
    llm = FakeLLM(default_responses(), tool_turns=[search_turn()])
    result, _ = run(make_graph(llm, FakeJobsClient(synthetic_postings(40), count=40)), "Data Analyst, Bangalore")
    skills = [s.skill for s in result["stats"].skills.top]
    assert "Kubernetes" not in skills and "PostgreSQL" in skills


# --- Long-term memory --------------------------------------------------------------

def test_currency_preference_remembered_across_threads():
    store = InMemoryStore()
    first = FakeLLM(default_responses(RequestAssessment=[assessment(currency="USD")]), tool_turns=[search_turn()])
    run(make_graph(first, FakeJobsClient(synthetic_postings(40)), store=store), "Data Analyst, Bangalore in USD",
        thread="run1")
    second = FakeLLM(default_responses(), tool_turns=[search_turn()])
    result, _ = run(make_graph(second, FakeJobsClient(synthetic_postings(40)), store=store),
                    "Data Analyst, Bangalore", thread="run2")
    assert result["request"].currency == "USD" and result["currency_source"] == "memory"


# --- Mixed salary formats, end to end --------------------------------------------

def test_mixed_salary_periods_annualise_exclude_predicted_and_pass_the_guard():
    """USD ceilings (config.PERIOD_CEILINGS): below 200 hourly x 2,080; below 15,000 monthly x 12."""
    advertised = [(40, 60), (30, 30), (8_000, 10_000), (90_000, 110_000), (120_000, 140_000), (80_000, 80_000)]
    raws = [synthetic_raw_posting(i, title="Software Engineer", salary=s, location="Austin, Texas")
            for i, s in enumerate(advertised)]
    max_only = synthetic_raw_posting(6, title="Software Engineer", salary=(0, 150_000), location="Austin, Texas")
    del max_only["salary_min"]  # only salary_max present: used as the value
    raws.append(max_only)
    raws += [synthetic_raw_posting(i, title="Software Engineer", salary=s, predicted=True, location="Austin, Texas")
             for i, s in ((7, (95_000, 95_000)), (8, (25, 25)))]
    raws += [synthetic_raw_posting(i, title="Software Engineer", location="Austin, Texas") for i in range(9, 40)]

    # annual values: 104,000 (50/h), 62,400 (30/h), 108,000 (9,000/month), 100,000, 130,000, 80,000, 150,000.
    # 7 values (< 8, so no outlier filter); inclusive quartiles: 90,000 / 104,000 / 119,000.
    narrative = BriefNarrative(
        summary="Median advertised pay is 104,000 USD from 7 postings, middle 50% 90,000 USD to 119,000 USD.",
        recommended_title="Software Engineer", outlook_reason="Demand is moderate.")
    llm = FakeLLM(default_responses(
        RequestAssessment=[assessment("Software Engineer", "Austin", "us")],
        SearchPlan=[plan("Software Engineer", "Austin", "us")],
        BriefNarrative=[narrative]), tool_turns=[search_turn("Software Engineer", "Austin", "us")])
    result, _ = run(make_graph(llm, FakeJobsClient(raws, count=40)), "Software Engineer, Austin")

    comp = result["stats"].compensation
    assert comp.currency == "USD" and comp.converted_from is None
    assert comp.advertised_count == 7 and comp.predicted_excluded == 2 and comp.outliers_removed == 0
    assert comp.period_inferences == {"hourly": 2, "monthly": 1, "annual": 4}
    assert (comp.p25, comp.median, comp.p75) == (90_000, 104_000, 119_000)
    assert comp.disclosure_share == 0.175  # 7 / 40
    assert sorted(comp.evidence_posting_ids) == [f"syn-{i}" for i in range(7)]  # no predicted, no missing

    brief = result["brief"]
    assert (brief.recommendations.salary_band.low, brief.recommendations.salary_band.high) == (90_000, 119_000)
    assert brief.summary == narrative.summary and llm.calls["BriefNarrative"] == 1  # accepted first time
    facts = build_facts(result, result["stats"])
    assert "median 104,000 USD, middle 50% 90,000 USD to 119,000 USD, from 7 postings" in facts
    assert untraced_numbers(f"{brief.summary} {brief.hiring_outlook.reason}", facts) == []
    assert any("2 salaries read as hourly" in a for a in brief.run_notes.assumptions)
