"""The tool-calling search loop, posting collection and the broadening step."""

import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scout import config, prompts
from scout.nodes.deps import Deps
from scout.normalize import SENIORITY_WORDS, dedupe, is_relevant, normalize_posting
from scout.schemas import JobPosting, SearchPlan
from scout.state import ScoutState


def plan_text(plan: SearchPlan) -> str:
    return (f"- title variants: {plan.title_variants}\n- country_code: {plan.country_code}\n"
            f"- location: '{plan.location}'\n- max_days_old: {plan.max_days_old}\n"
            f"- target postings: {plan.target_postings}\n- work_mode: {plan.work_mode}")


def with_work_mode(keywords: str, work_mode: str) -> str:
    """Adzuna has no work-mode filter. For remote, require the word in the ad via 'what'.

    Other modes are left unfiltered (see config.REMOTE_SEARCH_KEYWORD).
    """
    word = config.REMOTE_SEARCH_KEYWORD
    if work_mode != "remote" or word in keywords.lower().split():
        return keywords
    return f"{keywords} {word}"


def call_search_model(state: ScoutState, deps: Deps) -> dict:
    """The model decides which search_jobs calls to make. The graph enforces the budget."""
    plan = state["search_plan"]
    attempt_calls = state.get("attempt_calls", 0)
    total_calls = state.get("search_calls_made", 0)
    turns = state.get("attempt_model_turns", 0)
    remaining = min(config.MAX_SEARCH_CALLS_PER_ATTEMPT - attempt_calls,
                    config.MAX_SEARCH_CALLS_PER_RUN - total_calls)
    if remaining <= 0 or turns >= config.MAX_SEARCH_MODEL_TURNS_PER_ATTEMPT:
        return {}  # router sees no new tool calls and moves on to collect_postings

    new_messages = []
    if not state.get("messages"):
        new_messages.append(HumanMessage(f"Start searching. Target: {plan.target_postings} postings."))
    history = list(state.get("messages", [])) + new_messages
    system = SystemMessage(prompts.SEARCH_SYSTEM.format(budget=remaining, plan=plan_text(plan)))

    notes: list[str] = []
    try:
        reply, model, llm_calls = deps.llm.invoke_with_tools([deps.search_tool], [system, *history])
    except Exception as exc:
        llm_calls = getattr(exc, "calls", [])
        if attempt_calls:
            return {"messages": new_messages, "llm_calls": llm_calls,
                    "assumptions": [f"Search model failed mid-attempt ({type(exc).__name__}); kept results so far."]}
        reply = _plan_driven_calls(plan, remaining)
        model = "plan-driven fallback"
        notes.append(f"Search model failed ({type(exc).__name__}); ran one query per plan title instead.")

    calls = reply.tool_calls[:remaining]
    if len(reply.tool_calls) > remaining:
        notes.append(f"Model requested {len(reply.tool_calls)} searches; {remaining} allowed by budget.")
    # Enforced here, not left to the model, so a remote request always searches for remote ads.
    calls = [_apply_work_mode(c, plan.work_mode) for c in calls]
    if calls != reply.tool_calls:
        reply = reply.model_copy(update={"tool_calls": calls})
    if plan.work_mode == "remote" and calls:
        notes.append(f"Work mode is remote: '{config.REMOTE_SEARCH_KEYWORD}' added to the search keywords.")
    return {
        "messages": [*new_messages, reply],
        "attempt_calls": attempt_calls + len(calls),
        "search_calls_made": total_calls + len(calls),
        "attempt_model_turns": turns + 1,
        "models_used": [model],
        "llm_calls": llm_calls,
        "assumptions": notes,
    }


def _apply_work_mode(call: dict, work_mode: str) -> dict:
    keywords = call["args"].get("keywords")
    if call["name"] != "search_jobs" or not isinstance(keywords, str):
        return call  # malformed calls are reported by the tool, not repaired here
    return {**call, "args": {**call["args"], "keywords": with_work_mode(keywords, work_mode)}}


def _plan_driven_calls(plan: SearchPlan, limit: int) -> AIMessage:
    """Fallback when the model is unavailable: one call per title variant, built from the plan."""
    calls = [{
        "name": "search_jobs",
        "args": {"keywords": title, "location": plan.location, "country_code": plan.country_code,
                 "max_days_old": plan.max_days_old, "page": 1},
        "id": f"fallback_{uuid.uuid4().hex[:8]}",
        "type": "tool_call",
    } for title in plan.title_variants[:limit]]
    return AIMessage(content="", tool_calls=calls, name="plan_driven_fallback")


def collect_postings(state: ScoutState) -> dict:
    """Rebuild the posting set from every tool result so far. Pure Python and idempotent."""
    plan = state["search_plan"]
    fetched: dict[str, JobPosting] = {}
    errors, queries, notes = [], [], []
    live = cached = matched_here = 0

    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage):
            continue
        artifact = message.artifact
        if not isinstance(artifact, dict):  # tool raised before returning, e.g. invalid arguments
            errors.append(f"search_jobs call failed: {str(message.content)[:200]}")
            continue
        q = artifact["query"]
        queries.append(f"'{q['keywords']}' in '{q['location'] or q['country_code']}' "
                       f"page {q['page']}, {q['max_days_old']} days")
        if artifact["error"]:
            errors.append(f"{queries[-1]}: {artifact['error']}")
            continue
        if artifact["from_cache"]:
            cached += 1
        else:
            live += 1
        if q["location"] == plan.location:
            matched_here = max(matched_here, artifact["count"])
        for raw in artifact["results"]:
            posting = normalize_posting(raw, q["country_code"].lower(), q["keywords"])
            if posting:
                fetched.setdefault(posting.id, posting)  # same ad found by two queries

    relevant = [p for p in fetched.values() if is_relevant(p.title, state["relevance_titles"])]
    if len(relevant) < len(fetched):
        notes.append(f"{len(fetched) - len(relevant)} of {len(fetched)} fetched postings dropped: "
                     f"title did not match {state['relevance_titles']}.")
    unique, reposts = dedupe(relevant)
    return {
        "postings": unique,
        "duplicates_removed": reposts,
        "api_total_matches": matched_here,
        "queries_run": queries,
        "live_api_calls": live,
        "cached_api_calls": cached,
        "search_errors": errors,
        "collection_notes": notes,
    }


def broaden_search(state: ScoutState) -> dict:
    """Deterministic ladder, so a reviewer can predict what a retry does.

    Attempt 1: drop seniority from titles, widen the posting window.
    Attempt 2: search the whole country, widen the window again.
    """
    attempt = state.get("broaden_attempts", 0) + 1
    plan = state["search_plan"]
    request = state["request"]
    days = max(plan.max_days_old, config.BROADEN_MAX_DAYS_OLD[attempt - 1])

    if attempt == 1:
        titles = list(dict.fromkeys([_strip_seniority(t) for t in plan.title_variants] + [request.role]))
        new_plan = plan.model_copy(update={"title_variants": titles, "max_days_old": days})
        changes = f"seniority words removed from titles, window extended to {days} days"
    else:
        new_plan = plan.model_copy(update={"location": "", "max_days_old": days})
        changes = (f"location widened from '{plan.location}' to the whole country, window extended to {days} days"
                   if plan.location else f"window extended to {days} days")

    instruction = prompts.BROADEN_INSTRUCTION.format(
        attempt=attempt + 1, found=len(state.get("postings", [])),
        needed=config.MIN_RELEVANT_POSTINGS, changes=changes, plan=plan_text(new_plan))
    return {
        "search_plan": new_plan,
        "broaden_attempts": attempt,
        "attempt_calls": 0,
        "attempt_model_turns": 0,
        "messages": [HumanMessage(instruction)],
        "assumptions": [f"Broadened search {attempt}/{config.MAX_BROADEN_ATTEMPTS}: {changes}."],
    }


def _strip_seniority(title: str) -> str:
    words = [w for w in title.split() if w.lower().strip(".,") not in SENIORITY_WORDS]
    return " ".join(words) or title
