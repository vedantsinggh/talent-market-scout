"""MarketBrief -> Markdown. Rendered from the validated model, so JSON and Markdown cannot disagree."""

from scout.analysis import fmt_money
from scout.schemas import MarketBrief


def brief_to_markdown(brief: MarketBrief) -> str:
    notes = brief.run_notes
    rec = brief.recommendations
    lines = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        brief.summary,
        "",
        f"**Hiring outlook: {brief.hiring_outlook.label}** ({brief.hiring_outlook.confidence} confidence). "
        f"{brief.hiring_outlook.reason}",
        "",
        "## Insights",
        "",
        "| Confidence | Finding | Postings |",
        "|---|---|---|",
    ]
    lines += [f"| {i.confidence} | {i.finding} | {i.supporting_postings} |" for i in brief.insights]

    lines += ["", "## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        band = rec.salary_band
        lines.append(f"- **Salary band:** {fmt_money(band.low, band.currency)} to "
                     f"{fmt_money(band.high, band.currency)} per year ({band.basis})")
    else:
        lines.append("- **Salary band:** not enough advertised salaries to recommend one")
    lines.append(f"- **Lead the job description with:** {', '.join(rec.top_skills) or 'no skills reliably identified'}")
    lines += [f"- {note}" for note in rec.notes]

    lines += ["", "## Run notes", "",
              f"- Request: \"{notes.original_request}\" -> {notes.interpreted_request.role}, "
              f"{notes.interpreted_request.location or 'whole country'} ({notes.interpreted_request.country_code}), "
              f"work mode: {notes.interpreted_request.work_mode}"]
    if notes.questions_and_answers:
        lines.append("- Clarifying questions:")
        lines += [f"  - (round {qa.round}) {qa.question} -> *{qa.answer}*" for qa in notes.questions_and_answers]
    else:
        lines.append("- Clarifying questions: none needed")
    if notes.plan_feedback:
        lines.append(f"- Plan review: {notes.plan_feedback}")
    lines += [
        f"- Queries: {'; '.join(notes.queries_run) or 'none'}",
        f"- Adzuna calls: {notes.live_api_calls} live, {notes.cached_api_calls} from cache",
        f"- Postings: {notes.matched_total} matched, {notes.postings_fetched} fetched, "
        f"{notes.postings_off_role} judged a different role, {notes.postings_analysed} analysed, "
        f"{notes.duplicates_removed} duplicates removed, {notes.broaden_attempts} broadened searches",
        f"- Evidence sufficient: {'no' if notes.insufficient_evidence else 'yes'}",
    ]
    if notes.errors:
        lines.append("- Errors:")
        lines += [f"  - {e}" for e in notes.errors]
    if notes.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes.assumptions]
    usage = notes.llm_usage
    tokens_in, tokens_out = ("unknown" if n is None else n for n in (usage.input_tokens, usage.output_tokens))
    lines += [f"- Models: {', '.join(notes.models_used)}",
              f"- LLM calls: {usage.calls} ({usage.fallback_calls} fallback, {usage.failed_calls} failed), "
              f"tokens {tokens_in} in / {tokens_out} out, {usage.seconds:.1f}s",
              f"- Generated: {notes.generated_at:%Y-%m-%d %H:%M} UTC",
              f"- Data source: {notes.data_source}", ""]
    return "\n".join(lines)
