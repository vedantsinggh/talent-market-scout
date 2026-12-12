"""Router functions for the graph's conditional edges.

Each router only reads state and returns the name of the next node (or a list
of Send objects). No side effects, so each one is unit-testable on its own.
"""

from langchain_core.messages import AIMessage
from langgraph.types import Send

from scout import config
from scout.state import ScoutState


def route_after_assessment(state: ScoutState) -> str:
    """Decision 1: is the request clear enough to search?"""
    assessment = state["assessment"]
    rounds_left = state.get("clarification_rounds", 0) < config.MAX_CLARIFICATION_ROUNDS
    if not assessment.is_clear and assessment.questions and rounds_left:
        return "ask_clarification"
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("require_plan_approval") else "call_search_model"


def route_after_search_model(state: ScoutState) -> str:
    """Keep looping while the model asks for tool calls; the node already trimmed them to budget."""
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "run_search_tools"
    return "collect_postings"


def route_after_collect(state: ScoutState) -> str | list[Send]:
    """Decision 2: enough relevant postings? If not, broaden (at most twice).

    With enough postings, or retries used up, fan out one Send per batch of
    postings so skill extraction runs in parallel.
    """
    postings = state.get("postings", [])
    enough = len(postings) >= config.MIN_RELEVANT_POSTINGS
    budget_left = state.get("search_calls_made", 0) < config.MAX_SEARCH_CALLS_PER_RUN
    can_broaden = state.get("broaden_attempts", 0) < config.MAX_BROADEN_ATTEMPTS and budget_left

    if not enough and can_broaden:
        return "broaden_search"
    if not postings:
        return "compute_market_stats"  # nothing to extract; the brief reports the gap
    size = config.SKILL_BATCH_SIZE
    return [
        Send("extract_skills_batch", {
            "batch_index": i // size,
            "role": state["request"].role,
            "postings": postings[i:i + size],
        })
        for i in range(0, len(postings), size)
    ]
