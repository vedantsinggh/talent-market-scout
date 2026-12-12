"""Parallel skill extraction (one Send branch per batch) and deterministic statistics."""

from langchain_core.messages import HumanMessage, SystemMessage

from scout import prompts
from scout.analysis import compute_market_stats
from scout.llm import StructuredOutputError
from scout.nodes.deps import Deps
from scout.schemas import BatchSkills, PostingSkills
from scout.skills import dictionary_skills
from scout.state import ScoutState, SkillBatchInput


def extract_skills_batch(payload: SkillBatchInput, deps: Deps) -> dict:
    """Runs once per batch, in parallel. Receives only its batch, not the whole state.

    Results merge through the operator.add reducer on skill_extractions.
    """
    postings = payload["postings"]
    listing = "\n".join(f"[{p.id}] {p.title} :: {p.description}" for p in postings)
    try:
        result, model, calls = deps.llm.structured(
            BatchSkills,
            [SystemMessage(prompts.SKILLS_SYSTEM.format(role=payload["role"])), HumanMessage(listing)],
        )
        return {"skill_extractions": result.postings, "models_used": [model], "llm_calls": calls}
    except StructuredOutputError as exc:
        fallback = [PostingSkills(posting_id=p.id, is_relevant=True,
                                  skills=sorted(dictionary_skills(f"{p.title} {p.description}")))
                    for p in postings]
        return {
            "skill_extractions": fallback,
            "skill_fallback_batches": [payload["batch_index"]],
            "llm_calls": exc.calls,
            "assumptions": [f"Skill batch {payload['batch_index']} used dictionary matching "
                            f"after LLM failure: {str(exc)[:160]}"],
        }


def compute_market_stats_node(state: ScoutState, deps: Deps) -> dict:
    request = state["request"]
    plan = state["search_plan"]
    stats, notes = compute_market_stats(
        postings=state.get("postings", []),
        extractions=state.get("skill_extractions", []),
        fallback_batches=len(state.get("skill_fallback_batches", [])),
        matched_total=state.get("api_total_matches", 0),
        duplicates_removed=state.get("duplicates_removed", 0),
        role=request.role,
        location=request.location,
        seniority=request.seniority,
        requested_currency=request.currency,
        max_days_old=plan.max_days_old,
        broaden_attempts=state.get("broaden_attempts", 0),
        as_of=deps.now(),
    )
    if stats.skills.ungrounded_dropped:
        notes.append(f"{stats.skills.ungrounded_dropped} LLM-extracted skills were dropped because "
                     f"their wording was not in the posting text.")
    if stats.skills.llm_marked_irrelevant:
        notes.append(f"The LLM judged {stats.skills.llm_marked_irrelevant} kept postings to be a different "
                     f"role; they stay in the counts because the title filter decides relevance.")
    return {"stats": stats, "assumptions": notes}
