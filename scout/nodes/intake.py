"""Intake, clarification (interrupt 1) and search planning with optional review (interrupt 2)."""

from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from scout import config, prompts
from scout.llm import StructuredOutputError
from scout.nodes.deps import Deps
from scout.schemas import (
    ClarificationExchange,
    ClarificationQuestion,
    HiringRequest,
    RequestAssessment,
    SearchPlan,
    UserPreferences,
)
from scout.state import ScoutState

NO_ANSWER = "(no answer)"


def assess_request(state: ScoutState, deps: Deps) -> dict:
    """LLM turns the request (plus any answers so far) into fields and a clear/unclear verdict.

    This node also generates the questions. Keeping the LLM call here, and not in
    ask_clarification, matters: the interrupting node re-runs from the top on resume.
    """
    rounds = state.get("clarification_rounds", 0)
    context = [f"Hiring request: {state['raw_request']}"]
    if state.get("clarifications"):
        answered = "\n".join(f"- Q: {c.question}\n  A: {c.answer}" for c in state["clarifications"])
        context.append(f"Clarification answers so far:\n{answered}")
    if rounds >= config.MAX_CLARIFICATION_ROUNDS:
        context.append("No more questions may be asked. Set is_clear = true and record your interpretation in assumptions.")

    notes: list[str] = []
    try:
        assessment, model, calls = deps.llm.structured(
            RequestAssessment,
            [SystemMessage(prompts.ASSESS_SYSTEM), HumanMessage("\n\n".join(context))],
        )
    except StructuredOutputError as exc:
        assessment, model = _rule_based_assessment(state["raw_request"], rounds), "rule-based fallback"
        calls = exc.calls
        notes.append(f"Request assessment fell back to rules after LLM failure: {str(exc)[:200]}")

    assessment.questions = assessment.questions[:config.MAX_QUESTIONS_PER_ROUND]
    request = assessment.request.model_copy(update={"country_code": assessment.request.country_code.lower().strip()})

    # Long-term memory: a remembered currency applies only when the user named none.
    prefs = state.get("preferences") or UserPreferences()
    if request.currency:
        currency_source = "user"
    elif prefs.currency:
        request = request.model_copy(update={"currency": prefs.currency})
        currency_source = "memory"
        notes.append(f"Currency {prefs.currency} taken from your saved preference.")
    else:
        currency_source = "local"

    if assessment.is_clear or rounds >= config.MAX_CLARIFICATION_ROUNDS:
        notes.extend(assessment.assumptions)
    return {
        "assessment": assessment.model_copy(update={"request": request}),
        "request": request,
        "currency_source": currency_source,
        "models_used": [model],
        "llm_calls": calls,
        "assumptions": notes,
    }


def ask_clarification(state: ScoutState) -> dict:
    """Pause the graph and wait for the user's answers.

    interrupt() is the first call with an effect in this node. On resume LangGraph
    re-runs the node from the start and interrupt() returns the resume value.
    """
    questions = state["assessment"].questions
    round_number = state.get("clarification_rounds", 0) + 1
    reply = interrupt({
        "type": "clarification",
        "round": round_number,
        "questions": [q.model_dump() for q in questions],
    })
    answers = parse_answers(reply, questions)
    return {
        "clarifications": [ClarificationExchange(round=round_number, question=q.question, answer=a)
                           for q, a in zip(questions, answers)],
        "clarification_rounds": round_number,
    }


def parse_answers(reply, questions: list[ClarificationQuestion]) -> list[str]:
    """Accept a list, a dict keyed by index or question text, or one string."""
    def clean(value) -> str:
        text = str(value).strip() if value is not None else ""
        return text or NO_ANSWER

    if isinstance(reply, list):
        return [clean(reply[i]) if i < len(reply) else NO_ANSWER for i in range(len(questions))]
    if isinstance(reply, dict):
        return [clean(reply.get(q.question, reply.get(str(i), reply.get(i))))
                for i, q in enumerate(questions)]
    return [clean(reply)] + [NO_ANSWER] * (len(questions) - 1)


def plan_search(state: ScoutState, deps: Deps) -> dict:
    request = state["request"]
    notes: list[str] = []
    try:
        plan, model, calls = deps.llm.structured(
            SearchPlan,
            [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(request.model_dump_json())],
        )
    except StructuredOutputError as exc:
        plan, model = _rule_based_plan(request), "rule-based fallback"
        calls = exc.calls
        notes.append(f"Search plan fell back to rules after LLM failure: {str(exc)[:200]}")

    variants = list(dict.fromkeys(t.strip() for t in plan.title_variants if t.strip()))[:4] or [request.role]
    plan = plan.model_copy(update={"title_variants": variants, "country_code": request.country_code,
                                   "work_mode": request.work_mode})
    return {
        "search_plan": plan,
        "relevance_titles": list(dict.fromkeys([request.role, *variants])),
        "models_used": [model],
        "llm_calls": calls,
        "assumptions": notes,
    }


def review_plan(state: ScoutState, live_calls_left: Callable[[], int] | None = None) -> dict:
    """Optional second pause: the user approves or edits the plan before any API call.

    The payload carries the remaining live Adzuna calls (None when unknown) and the
    most search calls this run may make, so the UI can warn and offer cache-only.
    A search call can use more than one live call when Adzuna errors trigger retries.

    Resume with {"action": "approve"} or {"action": "edit", "plan": {...fields to change}}.
    Add "cache_only": true when the caller switched the search to cached data only.
    """
    plan = state["search_plan"]
    left = live_calls_left() if live_calls_left else None
    decision = interrupt({
        "type": "plan_review",
        "plan": plan.model_dump(),
        "live_calls_left": left,
        "max_search_calls": config.MAX_SEARCH_CALLS_PER_RUN,
        "budget_short": left is not None and left < config.MAX_SEARCH_CALLS_PER_RUN,
    })
    cache_note = " Search limited to cached data." if isinstance(decision, dict) and decision.get("cache_only") else ""
    if not isinstance(decision, dict) or decision.get("action") != "edit":
        return {"plan_feedback": "Plan approved without changes." + cache_note}

    edits = decision.get("plan") or {}
    try:
        edited = SearchPlan.model_validate({**plan.model_dump(), **edits})
    except ValidationError as exc:
        return {"plan_feedback": f"Edit rejected ({exc.error_count()} invalid fields); original plan kept.{cache_note}"}
    changed = sorted(k for k in edits if plan.model_dump().get(k) != edited.model_dump().get(k))
    return {
        "search_plan": edited,
        "relevance_titles": list(dict.fromkeys([state["request"].role, *edited.title_variants])),
        "plan_feedback": f"User edited: {', '.join(changed) or 'nothing'}.{cache_note}",
    }


def _rule_based_assessment(raw_request: str, rounds: int) -> RequestAssessment:
    """Used only when every LLM attempt failed. Never guesses a country."""
    role, _, location = (part.strip() for part in raw_request.partition(","))
    questions = [ClarificationQuestion(topic="location", question="Which city and country should I search?")]
    return RequestAssessment(
        request=HiringRequest(role=role or raw_request, location=location, country_code=""),
        is_clear=rounds >= config.MAX_CLARIFICATION_ROUNDS,
        ambiguities=["Could not interpret the request automatically."],
        questions=questions,
        assumptions=["Request parsed by splitting on the first comma."],
    )


def _rule_based_plan(request: HiringRequest) -> SearchPlan:
    return SearchPlan(
        title_variants=[request.role],
        country_code=request.country_code,
        location=request.location,
        max_days_old=config.DEFAULT_MAX_DAYS_OLD,
        target_postings=config.DEFAULT_TARGET_POSTINGS,
        rationale="Fallback plan: the requested title only.",
    )
