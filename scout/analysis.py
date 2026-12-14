"""Deterministic market statistics. No LLM calls in this module.

Every number in the brief is produced here, and every insight records the
postings behind it and the calculation used.
"""

import re
import statistics
from collections import Counter
from datetime import datetime

from scout import config
from scout.normalize import normalize_company
from scout.schemas import (
    CompensationStats,
    Confidence,
    DemandStats,
    EmployerCount,
    JobPosting,
    MarketInsight,
    MarketStats,
    NormalizedSalary,
    PostingSkills,
    RemoteStats,
    SalaryBand,
    SkillCount,
    SkillStats,
)
from scout.skills import check_skill


# --- Formatting (shared with the number guard via the facts text) -----------

def fmt_int(value: float) -> str:
    return f"{round(value):,}"


def fmt_money(value: float, currency: str) -> str:
    return f"{fmt_int(value)} {currency}"


def pct(share: float) -> str:
    return f"{round(share * 100)}%"


# --- Demand ----------------------------------------------------------------

def compute_demand(postings: list[JobPosting], matched_total: int,
                   duplicates_removed: int, as_of: datetime) -> DemandStats:
    analysed = len(postings)
    ages = [(as_of - p.created).total_seconds() / 86400 for p in postings]
    employers = Counter(normalize_company(p.company) for p in postings)
    display_name = {normalize_company(p.company): p.company for p in postings}
    top = [EmployerCount(employer=display_name[k], postings=n)
           for k, n in employers.most_common(config.TOP_EMPLOYERS)]
    seen = analysed + duplicates_removed
    return DemandStats(
        matched_total=max(matched_total, analysed),
        analysed=analysed,
        duplicates_removed=duplicates_removed,
        repost_rate=round(duplicates_removed / seen, 3) if seen else 0.0,
        distinct_employers=len(employers),
        posted_last_short=sum(a <= config.RECENT_DAYS_SHORT for a in ages),
        posted_last_long=sum(a <= config.RECENT_DAYS_LONG for a in ages),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        top_employers=top,
    )


# --- Compensation ------------------------------------------------------------

def parse_fx_rates(spec: str) -> dict[tuple[str, str], float]:
    """'INR:USD=0.0112,GBP:USD=1.27' -> {('INR','USD'): 0.0112, ...}."""
    rates = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        pair, _, rate = item.partition("=")
        source, _, target = pair.partition(":")
        try:
            rates[(source.upper(), target.upper())] = float(rate)
        except ValueError:
            continue
    return rates


def infer_annual(value: float, currency: str) -> tuple[float, str]:
    """Adzuna gives no pay period. Small values are read as hourly or monthly."""
    ceilings = config.PERIOD_CEILINGS.get(currency)
    if ceilings is None:
        return value, "annual"
    hourly_ceiling, monthly_ceiling = ceilings
    if value < hourly_ceiling:
        return value * config.HOURS_PER_YEAR, "hourly"
    if value < monthly_ceiling:
        return value * 12, "monthly"
    return value, "annual"


def normalize_salaries(postings: list[JobPosting]) -> tuple[list[NormalizedSalary], int]:
    """Advertised salaries only. Returns (salaries, number of predicted salaries excluded)."""
    salaries, predicted = [], 0
    for p in postings:
        if p.salary_min is None and p.salary_max is None:
            continue
        if p.salary_is_predicted:
            predicted += 1
            continue
        low = p.salary_min if p.salary_min is not None else p.salary_max
        high = p.salary_max if p.salary_max is not None else p.salary_min
        if not low or low <= 0:
            continue
        annual, period = infer_annual((low + high) / 2, p.currency)
        salaries.append(NormalizedSalary(posting_id=p.id, annual_value=annual,
                                         currency=p.currency, inferred_period=period))
    return salaries, predicted


def remove_outliers(salaries: list[NormalizedSalary]) -> tuple[list[NormalizedSalary], int]:
    """Tukey fences; skipped for small samples, where 'outlier' is not meaningful."""
    if len(salaries) < config.MIN_SALARIES_FOR_OUTLIER_FILTER:
        return salaries, 0
    q1, _, q3 = statistics.quantiles([s.annual_value for s in salaries], n=4, method="inclusive")
    spread = q3 - q1
    low, high = q1 - config.TUKEY_FENCE * spread, q3 + config.TUKEY_FENCE * spread
    kept = [s for s in salaries if low <= s.annual_value <= high]
    return kept, len(salaries) - len(kept)


def compute_compensation(postings: list[JobPosting], requested_currency: str | None,
                         fx_rates: dict[tuple[str, str], float]) -> tuple[CompensationStats, list[str]]:
    assumptions: list[str] = []
    salaries, predicted = normalize_salaries(postings)

    currencies = Counter(s.currency for s in salaries)
    local = currencies.most_common(1)[0][0] if currencies else (postings[0].currency if postings else "UNKNOWN")
    if len(currencies) > 1:
        dropped = sum(n for c, n in currencies.items() if c != local)
        assumptions.append(f"Dropped {dropped} salaries not in {local}.")
        salaries = [s for s in salaries if s.currency == local]

    salaries, outliers = remove_outliers(salaries)
    periods = Counter(s.inferred_period for s in salaries)
    for period in ("hourly", "monthly"):
        if periods.get(period):
            assumptions.append(f"{periods[period]} salaries read as {period} pay and annualised "
                               f"(value below the {local} {period} ceiling in config).")
    if predicted:
        assumptions.append(f"{predicted} salaries were Adzuna estimates (salary_is_predicted=1) and were excluded.")

    values = [s.annual_value for s in salaries]
    p25 = median = p75 = None
    if len(values) >= config.MIN_SALARIES_FOR_RANGE:
        p25, median, p75 = (round(v) for v in statistics.quantiles(values, n=4, method="inclusive"))

    currency, converted_from, rate = local, None, None
    if requested_currency and requested_currency.upper() != local:
        target = requested_currency.upper()
        rate = fx_rates.get((local, target))
        if rate is None:
            assumptions.append(f"Requested {target}, but no {local}->{target} rate is configured "
                               f"(SCOUT_FX_RATES); pay is shown in {local}.")
        else:
            p25, median, p75 = (round(v * rate) if v is not None else None for v in (p25, median, p75))
            currency, converted_from = target, local
            assumptions.append(f"Converted {local} to {target} at the configured rate {rate}.")

    stats = CompensationStats(
        currency=currency,
        advertised_count=len(values),
        predicted_excluded=predicted,
        disclosure_share=round(len(values) / len(postings), 3) if postings else 0.0,
        outliers_removed=outliers,
        p25=p25, median=median, p75=p75,
        period_inferences=dict(periods),
        converted_from=converted_from,
        fx_rate=rate if converted_from else None,
        evidence_posting_ids=[s.posting_id for s in salaries],
    )
    return stats, assumptions


# --- Skills ------------------------------------------------------------------

def compute_skills(postings: list[JobPosting], extractions: list[PostingSkills],
                   fallback_batches: int) -> SkillStats:
    by_id = {p.id: p for p in postings}
    skill_postings: dict[str, set[str]] = {}
    display: dict[str, str] = {}  # case-folded key -> first spelling seen
    ungrounded = 0
    employer_named = 0
    irrelevant = 0
    seen_ids: set[str] = set()
    for extraction in extractions:
        posting = by_id.get(extraction.posting_id)
        if posting is None or posting.id in seen_ids:
            continue  # unknown id from the model, or a duplicate extraction
        seen_ids.add(posting.id)
        irrelevant += not extraction.is_relevant
        for raw_skill in extraction.skills:
            verdict, name = check_skill(raw_skill, posting.title, posting.description, posting.company)
            ungrounded += verdict == "ungrounded"
            employer_named += verdict == "employer_name"
            if verdict != "kept":
                continue
            key = name.lower()
            display.setdefault(key, name)
            skill_postings.setdefault(key, set()).add(posting.id)

    analysed = len(postings)

    def employers(ids: set[str]) -> int:
        return len({normalize_company(by_id[i].company) for i in ids})

    # Rank by distinct employers first: one employer posting 12 ads with the same
    # boilerplate ("the Search AI company") should not top the skills list.
    ranked = sorted(skill_postings.items(), key=lambda kv: (-employers(kv[1]), -len(kv[1]), kv[0]))
    top = [SkillCount(skill=display[skill], postings=len(ids), employers=employers(ids),
                      share=round(len(ids) / analysed, 3), evidence_posting_ids=sorted(ids))
           for skill, ids in ranked[:config.TOP_SKILLS]]
    with_skills = len({pid for ids in skill_postings.values() for pid in ids})
    return SkillStats(top=top, postings_with_skills=with_skills, ungrounded_dropped=ungrounded,
                      employer_name_dropped=employer_named, fallback_batches=fallback_batches,
                      llm_marked_irrelevant=irrelevant)


# --- Work mode ---------------------------------------------------------------

REMOTE_MENTION = re.compile(r"\b(?:remote|work[\s-]+from[\s-]+home|hybrid)\b", re.I)


def mentions_remote(text: str) -> bool:
    """Whole-word match, so 'remotely' and 'hybridization' do not count."""
    return REMOTE_MENTION.search(text) is not None


def compute_remote(postings: list[JobPosting]) -> RemoteStats:
    """Lower bound: Adzuna snippets stop at 500 characters, and work mode is often stated later."""
    ids = [p.id for p in postings if mentions_remote(f"{p.title} {p.description}")]
    keyword = re.compile(rf"\b{re.escape(config.REMOTE_SEARCH_KEYWORD)}\b", re.I)
    return RemoteStats(
        mentions=len(ids),
        share=round(len(ids) / len(postings), 3) if postings else 0.0,
        searched_with_remote_keyword=sum(bool(keyword.search(p.search_keywords)) for p in postings),
        evidence_posting_ids=ids,
    )


# --- Confidence ---------------------------------------------------------------

def demand_confidence(d: DemandStats) -> Confidence:
    if d.analysed >= config.DEMAND_HIGH_ANALYSED and d.matched_total >= config.DEMAND_HIGH_MATCHED:
        return "High"
    if d.analysed >= config.DEMAND_MEDIUM_ANALYSED:
        return "Medium"
    return "Low"


def pay_confidence(c: CompensationStats) -> Confidence:
    if c.advertised_count >= config.PAY_HIGH_COUNT and c.disclosure_share >= config.PAY_HIGH_DISCLOSURE:
        return "High"
    if c.advertised_count >= config.PAY_MEDIUM_COUNT:
        return "Medium"
    return "Low"


def skill_confidence(s: SkillCount, analysed: int) -> Confidence:
    """Capped at Medium: Adzuna returns only a 500-character snippet of each ad."""
    if (s.share >= config.SKILL_MEDIUM_SHARE and analysed >= config.SKILL_MEDIUM_ANALYSED
            and s.employers >= config.SKILL_MEDIUM_EMPLOYERS):
        return "Medium"
    return "Low"


def remote_confidence(d: DemandStats) -> Confidence:
    """Capped at Medium, like skills: truncated snippets undercount mentions."""
    return "Low" if demand_confidence(d) == "Low" else "Medium"


# --- Hiring outlook -----------------------------------------------------------

def decide_outlook(d: DemandStats, seniority: str) -> tuple[str, str, dict]:
    """Demand-side proxy: Adzuna has no candidate-supply data."""
    signals = {
        "matched_total": d.matched_total,
        "distinct_employers": d.distinct_employers,
        "repost_rate": d.repost_rate,
        "seniority": seniority,
    }
    competitive = (d.matched_total >= config.COMPETITIVE_MATCHES
                   and d.distinct_employers >= config.COMPETITIVE_EMPLOYERS)
    if competitive and (d.repost_rate >= config.HARD_TO_FILL_REPOST_RATE or seniority in config.SENIOR_LEVELS):
        return ("Hard to fill",
                f"matched >= {config.COMPETITIVE_MATCHES} and employers >= {config.COMPETITIVE_EMPLOYERS}, "
                f"plus repost rate >= {pct(config.HARD_TO_FILL_REPOST_RATE)} or senior level", signals)
    if competitive:
        return ("Competitive",
                f"matched >= {config.COMPETITIVE_MATCHES} and employers >= {config.COMPETITIVE_EMPLOYERS}", signals)
    return ("Favourable",
            f"matched < {config.COMPETITIVE_MATCHES} or employers < {config.COMPETITIVE_EMPLOYERS}", signals)


def outlook_confidence(d: DemandStats) -> Confidence:
    """Never High: supply is not observed, so the label is a proxy."""
    return "Low" if demand_confidence(d) == "Low" else "Medium"


# --- Insights -----------------------------------------------------------------

def _ids(ids: list[str]) -> list[str]:
    return ids[:config.EVIDENCE_IDS_PER_INSIGHT]


def build_insights(postings: list[JobPosting], d: DemandStats, c: CompensationStats, s: SkillStats,
                   r: RemoteStats, role: str, location: str, max_days_old: int, insufficient: bool,
                   broaden_attempts: int) -> list[MarketInsight]:
    all_ids = [p.id for p in postings]
    insights: list[MarketInsight] = []
    dconf = demand_confidence(d)

    if insufficient:
        insights.append(MarketInsight(
            id="coverage", dimension="coverage", confidence="Low",
            finding=(f"Only {d.analysed} relevant postings were found after {broaden_attempts} broadened "
                     f"searches, below the target of {config.MIN_RELEVANT_POSTINGS}; treat all findings as directional."),
            supporting_postings=d.analysed, evidence_posting_ids=_ids(all_ids),
            calculation="count of unique relevant postings vs MIN_RELEVANT_POSTINGS"))

    insights.append(MarketInsight(
        id="demand_volume", dimension="demand", confidence=dconf,
        finding=(f"{fmt_int(d.matched_total)} postings matched on Adzuna for {role} in {location} "
                 f"(last {max_days_old} days); {d.analysed} unique relevant postings were analysed "
                 f"after removing {d.duplicates_removed} duplicate{'s' if d.duplicates_removed != 1 else ''}."),
        supporting_postings=d.analysed, evidence_posting_ids=_ids(all_ids),
        calculation="matched = max Adzuna 'count' across queries; analysed = relevant postings after dedupe"))

    if d.analysed:
        recent_share = d.posted_last_short / d.analysed
        insights.append(MarketInsight(
            id="demand_recency", dimension="demand", confidence=dconf,
            finding=(f"{d.posted_last_short} of {d.analysed} postings ({pct(recent_share)}) were posted in the "
                     f"last {config.RECENT_DAYS_SHORT} days; median posting age is {d.median_age_days} days."),
            supporting_postings=d.analysed, evidence_posting_ids=_ids(all_ids),
            calculation="age = generation time - 'created'; share with age <= 7 days"))

    if d.top_employers:
        names = ", ".join(f"{e.employer} ({e.postings})" for e in d.top_employers)
        top_keys = {normalize_company(e.employer) for e in d.top_employers}
        top_ids = [p.id for p in postings if normalize_company(p.company) in top_keys]
        insights.append(MarketInsight(
            id="demand_employers", dimension="demand", confidence=dconf,
            finding=f"Top hiring employers: {names}; {d.distinct_employers} distinct employers in total.",
            supporting_postings=len(top_ids), evidence_posting_ids=_ids(top_ids),
            calculation="postings per employer after normalising company names"))

    pconf = pay_confidence(c)
    if c.median is not None:
        finding = (f"Advertised annual pay: median {fmt_money(c.median, c.currency)}, middle 50% "
                   f"{fmt_money(c.p25, c.currency)} to {fmt_money(c.p75, c.currency)}, from {c.advertised_count} "
                   f"postings ({pct(c.disclosure_share)} of analysed postings disclose pay).")
    else:
        finding = (f"Only {c.advertised_count} of {d.analysed} postings ({pct(c.disclosure_share)}) advertise pay, "
                   f"fewer than {config.MIN_SALARIES_FOR_RANGE} needed for a range.")
    insights.append(MarketInsight(
        id="pay_range", dimension="compensation", confidence=pconf, finding=finding,
        supporting_postings=c.advertised_count, evidence_posting_ids=_ids(c.evidence_posting_ids),
        calculation="midpoint of salary_min/max per posting, annualised, Tukey outliers removed, "
                    "quartiles with statistics.quantiles(method='inclusive')",
        assumptions=[f"{c.predicted_excluded} Adzuna-estimated salaries excluded"] if c.predicted_excluded else []))

    for i, skill in enumerate(s.top[:5], start=1):
        insights.append(MarketInsight(
            id=f"skill_{i}", dimension="skills", confidence=skill_confidence(skill, d.analysed),
            finding=(f"{skill.skill} is mentioned in {skill.postings} of {d.analysed} postings ({pct(skill.share)}) "
                     f"from {skill.employers} employer{'s' if skill.employers != 1 else ''}."),
            supporting_postings=skill.postings, evidence_posting_ids=_ids(skill.evidence_posting_ids),
            calculation="postings whose title or snippet mentions the skill (aliases merged), counted once each; "
                        "ranked by distinct employers, then postings",
            assumptions=["Adzuna snippets are 500 characters, so skill shares are lower bounds"]))

    if d.analysed:
        notes = ["Adzuna snippets are 500 characters, so the share is a lower bound"]
        if r.searched_with_remote_keyword:
            notes.append(f"{r.searched_with_remote_keyword} postings came from searches that required "
                         f"'{config.REMOTE_SEARCH_KEYWORD}', so the share describes the filtered search, "
                         f"not the whole market")
        insights.append(MarketInsight(
            id="remote_share", dimension="work_mode", confidence=remote_confidence(d),
            finding=(f"{r.mentions} of {d.analysed} postings ({pct(r.share)}) mention remote, work from home "
                     f"or hybrid work in the title or snippet."),
            supporting_postings=r.mentions, evidence_posting_ids=_ids(r.evidence_posting_ids),
            calculation="postings whose title or snippet contains the whole word remote or hybrid, or "
                        "work from home, case-insensitive (REMOTE_MENTION), counted once each",
            assumptions=notes))
    return insights


def title_candidates(postings: list[JobPosting], limit: int = 5) -> list[EmployerCount]:
    counts = Counter(p.title for p in postings)
    return [EmployerCount(employer=title, postings=n) for title, n in counts.most_common(limit)]


def compute_market_stats(postings: list[JobPosting], extractions: list[PostingSkills], fallback_batches: int,
                         matched_total: int, duplicates_removed: int, role: str, location: str,
                         seniority: str, requested_currency: str | None, max_days_old: int,
                         broaden_attempts: int, as_of: datetime) -> tuple[MarketStats, list[str]]:
    demand = compute_demand(postings, matched_total, duplicates_removed, as_of)
    compensation, assumptions = compute_compensation(postings, requested_currency, parse_fx_rates(config.FX_RATES_ENV))
    skills = compute_skills(postings, extractions, fallback_batches)
    remote = compute_remote(postings)
    insufficient = demand.analysed < config.MIN_RELEVANT_POSTINGS
    label, rule, signals = decide_outlook(demand, seniority)

    band = None
    if compensation.p25 is not None:
        band = SalaryBand(currency=compensation.currency, low=compensation.p25, high=compensation.p75,
                          basis=f"middle 50% of {compensation.advertised_count} advertised salaries")

    stats = MarketStats(
        demand=demand, compensation=compensation, skills=skills, remote=remote,
        insights=build_insights(postings, demand, compensation, skills, remote, role, location or "the whole country",
                                max_days_old, insufficient, broaden_attempts),
        outlook_label=label, outlook_confidence=outlook_confidence(demand),
        outlook_signals=signals, outlook_rule=rule, salary_band=band,
        title_candidates=title_candidates(postings),
    )
    return stats, assumptions
