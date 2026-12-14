"""Brief assembly: the LLM writes three prose fields; Python supplies every number."""

from collections import Counter

from langchain_core.messages import HumanMessage, SystemMessage

from scout import config, prompts
from scout.analysis import pct
from scout.guard import untraced_numbers
from scout.llm import StructuredOutputError
from scout.nodes.deps import Deps
from scout.render import brief_to_markdown
from scout.schemas import (
    BriefNarrative,
    HiringOutlook,
    LLMCall,
    LLMUsageSummary,
    MarketBrief,
    MarketRecommendation,
    MarketStats,
    RunNotes,
)
from scout.state import ScoutState

TOP_SKILLS_IN_RECOMMENDATION = 5


def build_facts(state: ScoutState, stats: MarketStats) -> str:
    request = state["request"]
    signals = stats.outlook_signals
    lines = [
        f"Role: {request.role}. Location: {request.location or 'whole country'} ({request.country_code}).",
        f"Requested work mode: {request.work_mode}."
        + (f" {stats.remote.searched_with_remote_keyword} of {stats.demand.analysed} analysed postings came from "
           f"searches that required '{config.REMOTE_SEARCH_KEYWORD}', so the remote share describes that filtered "
           f"search, not the whole market." if stats.remote.searched_with_remote_keyword else ""),
        *[f"- [{i.confidence}] {i.finding}" for i in stats.insights],
        f"Outlook label: {stats.outlook_label} ({stats.outlook_confidence} confidence). Rule applied: {stats.outlook_rule}.",
        f"Outlook signals: {signals['matched_total']} matched postings, {signals['distinct_employers']} distinct "
        f"employers, repost rate {pct(float(signals['repost_rate']))}"
        + (f", seniority {signals['seniority']}." if signals["seniority"] != "any" else "."),
        "Candidate titles: " + "; ".join(f"{t.employer} ({t.postings} postings)" for t in stats.title_candidates),
        "Outlook is a demand-side proxy: the job board shows employer demand, not candidate supply.",
    ]
    return "\n".join(lines)


def write_brief(state: ScoutState, deps: Deps) -> dict:
    stats = state["stats"]
    request = state["request"]
    facts = build_facts(state, stats)
    candidates = [t.employer for t in stats.title_candidates] or [request.role]
    notes: list[str] = []
    models: list[str] = []
    calls: list[LLMCall] = []

    narrative = None
    messages = [SystemMessage(prompts.BRIEF_SYSTEM.format(facts=facts)),
                HumanMessage("Write the summary, recommended_title and outlook_reason.")]
    for _ in range(2):  # one guarded retry
        try:
            narrative, model, new_calls = deps.llm.structured(BriefNarrative, messages)
            models.append(model)
            calls.extend(new_calls)
        except StructuredOutputError as exc:
            calls.extend(exc.calls)
            notes.append(f"Brief prose fell back to a template after LLM failure: {str(exc)[:160]}")
            narrative = None
            break
        bad = untraced_numbers(f"{narrative.summary} {narrative.outlook_reason}", facts)
        if not bad:
            break
        messages = messages + [HumanMessage(
            f"These numbers are not in the facts: {bad}. Rewrite using only numbers that appear in the facts.")]
        narrative = None
    if narrative is None and not notes:
        notes.append("LLM prose cited numbers not found in the computed facts twice; a template was used.")

    summary = narrative.summary if narrative else _template_summary(stats)
    reason = narrative.outlook_reason if narrative else f"Rule applied: {stats.outlook_rule}."
    title = narrative.recommended_title if narrative else candidates[0]
    if title not in candidates:
        notes.append(f"Model suggested title '{title}', which is not an observed title; used '{candidates[0]}'.")
        title = candidates[0]

    brief = MarketBrief(
        role=request.role,
        location=request.location or f"all of {request.country_code.upper()}",
        summary=summary,
        insights=stats.insights,
        recommendations=MarketRecommendation(
            job_title=title,
            salary_band=stats.salary_band,
            top_skills=[s.skill for s in _recommendable_skills(stats)],
            notes=_recommendation_notes(stats),
        ),
        hiring_outlook=HiringOutlook(label=stats.outlook_label, reason=reason,
                                     confidence=stats.outlook_confidence, signals=stats.outlook_signals),
        run_notes=_run_notes(state, stats, notes, models, calls, deps),
    )
    return {"brief": brief, "brief_markdown": brief_to_markdown(brief), "models_used": models,
            "llm_calls": calls, "assumptions": notes}


def _template_summary(stats: MarketStats) -> str:
    by_id = {i.id: i.finding for i in stats.insights}
    parts = [by_id.get("demand_volume", ""), by_id.get("pay_range", "")]
    return " ".join(p for p in parts if p)


def _recommendable_skills(stats: MarketStats) -> list:
    """Top skills named by enough distinct employers to lead a job description with."""
    eligible = [s for s in stats.skills.top if s.employers >= config.RECOMMEND_SKILL_MIN_EMPLOYERS]
    return eligible[:TOP_SKILLS_IN_RECOMMENDATION]


def _recommendation_notes(stats: MarketStats) -> list[str]:
    notes = []
    comp = stats.compensation
    if stats.salary_band is None:
        notes.append(f"No salary band: only {comp.advertised_count} postings advertise pay.")
    elif comp.advertised_count < 30:
        notes.append(f"Salary band rests on {comp.advertised_count} advertised salaries; validate before quoting.")
    floor = config.RECOMMEND_SKILL_MIN_EMPLOYERS
    recommended = _recommendable_skills(stats)
    if not recommended:
        notes.append(f"No skill recommendation: no skill is named by {floor} or more employers.")
    elif len(recommended) < TOP_SKILLS_IN_RECOMMENDATION:
        notes.append(f"Only {len(recommended)} skills are named by {floor} or more employers; "
                     f"skills from fewer employers are left out of the recommendation.")
    analysed = stats.demand.analysed
    if analysed:
        notes.append(f"{stats.skills.postings_with_skills} of {analysed} postings name any skill in their "
                     f"500-character Adzuna snippet; skill shares are lower bounds.")
    return notes


def _run_notes(state: ScoutState, stats: MarketStats, brief_notes: list[str],
               brief_models: list[str], brief_calls: list[LLMCall], deps: Deps) -> RunNotes:
    assumptions = [*state.get("assumptions", []), *state.get("relevance_notes", []), *brief_notes]
    return RunNotes(
        original_request=state["raw_request"],
        interpreted_request=state["request"],
        questions_and_answers=state.get("clarifications", []),
        search_plan=state.get("search_plan"),
        plan_feedback=state.get("plan_feedback"),
        queries_run=state.get("queries_run", []),
        live_api_calls=state.get("live_api_calls", 0),
        cached_api_calls=state.get("cached_api_calls", 0),
        matched_total=stats.demand.matched_total,
        postings_fetched=len(state.get("fetched_postings", [])),
        postings_off_role=state.get("postings_off_role", 0),
        postings_analysed=stats.demand.analysed,
        duplicates_removed=stats.demand.duplicates_removed,
        broaden_attempts=state.get("broaden_attempts", 0),
        insufficient_evidence=any(i.id == "coverage" for i in stats.insights),
        errors=state.get("search_errors", []),
        assumptions=list(dict.fromkeys(assumptions)),
        models_used=list(dict.fromkeys([*state.get("models_used", []), *brief_models])),
        llm_usage=_llm_usage([*state.get("llm_calls", []), *brief_calls]),
        generated_at=deps.now(),
    )


def _llm_usage(calls: list[LLMCall]) -> LLMUsageSummary:
    """Token totals sum only the calls that reported usage, and stay None when none did."""
    def total(field: str) -> int | None:
        values = [getattr(c, field) for c in calls if getattr(c, field) is not None]
        return sum(values) if values else None

    return LLMUsageSummary(
        calls=len(calls),
        calls_by_model=dict(Counter(c.model for c in calls)),
        fallback_calls=sum(c.is_fallback for c in calls),
        failed_calls=sum(not c.ok for c in calls),
        calls_without_token_usage=sum(c.input_tokens is None and c.output_tokens is None for c in calls),
        input_tokens=total("input_tokens"),
        output_tokens=total("output_tokens"),
        seconds=round(sum(c.seconds for c in calls), 3),
    )
