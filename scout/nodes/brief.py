"""Brief assembly: the LLM writes three prose fields; Python supplies every number."""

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

    narrative = None
    messages = [SystemMessage(prompts.BRIEF_SYSTEM.format(facts=facts)),
                HumanMessage("Write the summary, recommended_title and outlook_reason.")]
    for _ in range(2):  # one guarded retry
        try:
            narrative, model = deps.llm.structured(BriefNarrative, messages)
            models.append(model)
        except StructuredOutputError as exc:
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
            top_skills=[s.skill for s in stats.skills.top[:TOP_SKILLS_IN_RECOMMENDATION]],
            notes=_recommendation_notes(stats),
        ),
        hiring_outlook=HiringOutlook(label=stats.outlook_label, reason=reason,
                                     confidence=stats.outlook_confidence, signals=stats.outlook_signals),
        run_notes=_run_notes(state, stats, notes, models, deps),
    )
    return {"brief": brief, "brief_markdown": brief_to_markdown(brief), "models_used": models, "assumptions": notes}


def _template_summary(stats: MarketStats) -> str:
    by_id = {i.id: i.finding for i in stats.insights}
    parts = [by_id.get("demand_volume", ""), by_id.get("pay_range", "")]
    return " ".join(p for p in parts if p)


def _recommendation_notes(stats: MarketStats) -> list[str]:
    notes = []
    comp = stats.compensation
    if stats.salary_band is None:
        notes.append(f"No salary band: only {comp.advertised_count} postings advertise pay.")
    elif comp.advertised_count < 30:
        notes.append(f"Salary band rests on {comp.advertised_count} advertised salaries; validate before quoting.")
    notes.append("Skill shares come from 500-character ad snippets and understate how often skills are required.")
    return notes


def _run_notes(state: ScoutState, stats: MarketStats, brief_notes: list[str],
               brief_models: list[str], deps: Deps) -> RunNotes:
    assumptions = [*state.get("assumptions", []), *state.get("collection_notes", []), *brief_notes]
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
        postings_analysed=stats.demand.analysed,
        duplicates_removed=stats.demand.duplicates_removed,
        broaden_attempts=state.get("broaden_attempts", 0),
        insufficient_evidence=any(i.id == "coverage" for i in stats.insights),
        errors=state.get("search_errors", []),
        assumptions=list(dict.fromkeys(assumptions)),
        models_used=list(dict.fromkeys([*state.get("models_used", []), *brief_models])),
        generated_at=deps.now(),
    )
