"""Parallel skill and relevance extraction (one Send branch per batch), on-role selection,
and deterministic statistics."""

from langchain_core.messages import HumanMessage, SystemMessage

from scout import prompts
from scout.analysis import compute_market_stats
from scout.llm import StructuredOutputError
from scout.nodes.deps import Deps
from scout.schemas import BatchSkills, PostingSkills
from scout.normalize import is_relevant
from scout.skills import dictionary_skills
from scout.state import ScoutState, SkillBatchInput


def extract_skills_batch(payload: SkillBatchInput, deps: Deps) -> dict:
    """Runs once per batch, in parallel. Receives only its batch, not the whole state.

    The LLM lists each posting's skills and marks it on-role or not. Results merge
    through the operator.add reducer on skill_extractions.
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
        fallback = [PostingSkills(posting_id=p.id, is_relevant=is_relevant(p.title, payload["relevance_titles"]),
                                  skills=sorted(dictionary_skills(f"{p.title} {p.description}")))
                    for p in postings]
        return {
            "skill_extractions": fallback,
            "skill_fallback_batches": [payload["batch_index"]],
            "llm_calls": exc.calls,
            "assumptions": [f"Skill batch {payload['batch_index']} used dictionary matching and the title rule "
                            f"after LLM failure: {str(exc)[:160]}"],
        }


def select_relevant_postings(state: ScoutState) -> dict:
    """Keep the postings the LLM marked on-role. Pure Python; runs after every extraction round.

    A posting the LLM skipped (no extraction returned for its id) falls back to the
    title rule, so a dropped id neither silently counts nor silently disappears.
    """
    verdicts = {e.posting_id: e.is_relevant for e in state.get("skill_extractions", [])}
    titles = state["relevance_titles"]
    fetched = state.get("fetched_postings", [])
    on_role, off_role, unjudged = [], [], 0
    for posting in fetched:
        verdict = verdicts.get(posting.id)
        if verdict is None:
            unjudged += 1
            verdict = is_relevant(posting.title, titles)
        (on_role if verdict else off_role).append(posting)

    copies = state.get("repost_copies", {})
    notes = []
    if off_role:
        examples = "; ".join(dict.fromkeys(p.title for p in off_role[:5]))
        notes.append(f"{len(off_role)} of {len(fetched)} fetched postings were judged a different role and "
                     f"left out (e.g. {examples}).")
    if unjudged:
        notes.append(f"{unjudged} postings got no relevance verdict from the LLM; the title rule decided them.")
    return {
        "postings": on_role,
        "postings_off_role": len(off_role),
        "duplicates_removed": sum(copies.get(p.id, 0) for p in on_role),
        "relevance_notes": notes,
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
    if stats.skills.job_title_dropped:
        notes.append(f"{stats.skills.job_title_dropped} LLM-extracted skills were job titles "
                     f"(e.g. \"Senior Software Engineer\") and were dropped.")
    return {"stats": stats, "assumptions": notes}
