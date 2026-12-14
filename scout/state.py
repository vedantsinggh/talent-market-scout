"""Graph state. docs/ARCHITECTURE.md has the field-by-field table.

Most fields are overwritten by the node that owns them. Some use reducers:
- messages: add_messages, so the search loop's AI and tool messages accumulate.
- clarifications, skill_extractions, models_used, llm_calls, assumptions: operator.add,
  so parallel Send branches and repeated clarify rounds append instead of overwriting.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import (
    ClarificationExchange,
    HiringRequest,
    JobPosting,
    LLMCall,
    MarketBrief,
    MarketStats,
    PostingSkills,
    RequestAssessment,
    SearchPlan,
    UserPreferences,
)


class ScoutState(TypedDict, total=False):
    # Input
    raw_request: str
    user_id: str
    require_plan_approval: bool

    # Intake and clarification
    preferences: UserPreferences
    request: HiringRequest
    currency_source: str  # "user", "memory" or "local"
    assessment: RequestAssessment
    clarifications: Annotated[list[ClarificationExchange], operator.add]
    clarification_rounds: int

    # Search
    search_plan: SearchPlan
    relevance_titles: list[str]
    plan_feedback: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    search_calls_made: int
    attempt_calls: int
    attempt_model_turns: int
    broaden_attempts: int
    fetched_postings: list[JobPosting]  # every unique posting fetched, on-role or not
    repost_copies: dict[str, int]  # kept posting id -> reposts collapsed into it
    postings: list[JobPosting]  # on-role postings only; set by select_relevant_postings
    api_total_matches: int
    duplicates_removed: int  # reposts of on-role postings
    queries_run: list[str]
    live_api_calls: int
    cached_api_calls: int
    search_errors: list[str]
    relevance_notes: list[str]  # rebuilt on each selection, so overwrite
    postings_off_role: int

    # Analysis and output
    skill_extractions: Annotated[list[PostingSkills], operator.add]
    skill_fallback_batches: Annotated[list[int], operator.add]
    stats: MarketStats
    brief: MarketBrief
    brief_markdown: str
    models_used: Annotated[list[str], operator.add]
    llm_calls: Annotated[list[LLMCall], operator.add]  # one record per LLM invocation
    assumptions: Annotated[list[str], operator.add]


class SkillBatchInput(TypedDict):
    """Payload each Send branch receives instead of the full state."""

    batch_index: int
    role: str
    relevance_titles: list[str]  # title rule, used only if the LLM call fails
    postings: list[JobPosting]
