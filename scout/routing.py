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
    """Fan out one Send per batch of postings not read yet, so they are read in parallel.

    After a broadened search only the new postings are sent; earlier extractions are
    kept by the operator.add reducer. With nothing new, go straight to selection.
    """
    read = {e.posting_id for e in state.get("skill_extractions", [])}
    new = [p for p in state.get("fetched_postings", []) if p.id not in read]
    if not new:
        return "select_relevant_postings"
    size = config.SKILL_BATCH_SIZE
    return [
        Send("extract_skills_batch", {
            "batch_index": i // size,
            "role": state["request"].role,
            "relevance_titles": state["relevance_titles"],
            "postings": new[i:i + size],
        })
        for i in range(0, len(new), size)
    ]


def route_after_selection(state: ScoutState) -> str:
    """Decision 2: enough on-role postings? If not, broaden (at most twice)."""
    enough = len(state.get("postings", [])) >= config.MIN_RELEVANT_POSTINGS
    budget_left = state.get("search_calls_made", 0) < config.MAX_SEARCH_CALLS_PER_RUN
    can_broaden = state.get("broaden_attempts", 0) < config.MAX_BROADEN_ATTEMPTS and budget_left
    if not enough and can_broaden:
        return "broaden_search"
    return "compute_market_stats"
