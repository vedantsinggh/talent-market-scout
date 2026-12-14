"""Pydantic models: what the LLM must return, what the graph stores, and the final brief.

Models the LLM fills: RequestAssessment, SearchPlan, BatchSkills, BriefNarrative.
Everything else is built by Python code.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "principal", "any"]
WorkMode = Literal["onsite", "remote", "hybrid", "any"]
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


# --- Intake and clarification ------------------------------------------------

class HiringRequest(BaseModel):
    role: str = Field(description="Specific occupation as a job board would title it, e.g. 'Software Engineer'.")
    location: str = Field(description="City or region to search. Empty string means the whole country.")
    country_code: str = Field(description="Two-letter lowercase Adzuna country code, e.g. 'in', 'us', 'gb'.")
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str | None = Field(default=None, description="ISO currency the user asked for, if any.")


class ClarificationQuestion(BaseModel):
    topic: Literal["role", "location", "seniority", "work_mode", "currency", "other"]
    question: str
    options: list[str] = Field(default_factory=list, description="2-4 short suggested answers.")


class RequestAssessment(BaseModel):
    request: HiringRequest
    is_clear: bool = Field(description="True when role and location are specific enough to search.")
    ambiguities: list[str] = Field(default_factory=list)
    questions: list[ClarificationQuestion] = Field(default_factory=list, description="At most 3 questions.")
    assumptions: list[str] = Field(default_factory=list, description="Defaults you chose instead of asking.")


class ClarificationExchange(BaseModel):
    round: int
    question: str
    answer: str


class UserPreferences(BaseModel):
    currency: str | None = None


# --- Search ------------------------------------------------------------------

class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job titles employers use for this role.")
    country_code: str
    location: str = Field(description="Adzuna 'where' value; empty string for whole country.")
    max_days_old: int = Field(ge=1, le=365)
    target_postings: int = Field(ge=10, le=500)
    rationale: str = Field(description="One sentence on why these titles and this location.")
    # Copied from the request by plan_search. Adzuna has no work-mode filter, so only
    # "remote" changes the search: the word is appended to the keywords.
    work_mode: WorkMode = "any"


class JobPosting(BaseModel):
    """One Adzuna result after normalisation. Raw API fields keep their meaning."""

    id: str
    title: str
    company: str
    location: str
    created: datetime
    description: str  # Adzuna returns a 500-character snippet, not the full ad
    redirect_url: str
    category: str | None = None
    contract_time: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False  # True = Adzuna's estimate, not advertised pay
    currency: str
    search_keywords: str  # query that found this posting


# --- Analysis ----------------------------------------------------------------

class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Skills written in the posting text, copied as worded.")
    is_relevant: bool = Field(description="True if the posting is this role or a close variant of it; "
                                          "false if it is a different occupation.")


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class NormalizedSalary(BaseModel):
    posting_id: str
    annual_value: float
    currency: str
    inferred_period: Literal["annual", "monthly", "hourly"]


class EmployerCount(BaseModel):
    employer: str
    postings: int


class DemandStats(BaseModel):
    matched_total: int  # Adzuna 'count': all matches, not records analysed
    analysed: int
    duplicates_removed: int
    repost_rate: float
    distinct_employers: int
    posted_last_short: int
    posted_last_long: int
    median_age_days: float | None
    top_employers: list[EmployerCount]


class CompensationStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    advertised_count: int
    predicted_excluded: int
    disclosure_share: float
    outliers_removed: int
    p25: float | None
    median: float | None
    p75: float | None
    period_inferences: dict[str, int]
    converted_from: str | None = None
    fx_rate: float | None = None
    evidence_posting_ids: list[str]


class SkillCount(BaseModel):
    skill: str
    postings: int
    employers: int  # distinct employers; guards against one employer's boilerplate
    share: float
    evidence_posting_ids: list[str]


class SkillStats(BaseModel):
    top: list[SkillCount]
    postings_with_skills: int
    ungrounded_dropped: int  # LLM skills not found in the posting text
    employer_name_dropped: int = 0  # skills that were the employer's own name ("dbt" at "dbt Labs")
    job_title_dropped: int = 0  # job titles returned as skills ("Senior Software Engineer")
    fallback_batches: int  # batches handled by dictionary matching after LLM failure


class RemoteStats(BaseModel):
    """Postings whose title or snippet mentions remote, work from home or hybrid work."""

    mentions: int
    share: float
    searched_with_remote_keyword: int  # postings found by a query that already required 'remote'
    evidence_posting_ids: list[str]


class MarketInsight(BaseModel):
    id: str
    dimension: Literal["demand", "compensation", "skills", "work_mode", "coverage"]
    finding: str
    confidence: Confidence
    supporting_postings: int
    evidence_posting_ids: list[str]
    calculation: str
    assumptions: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float
    high: float
    basis: str


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str
    confidence: Confidence
    signals: dict[str, float | int | str]


class MarketStats(BaseModel):
    demand: DemandStats
    compensation: CompensationStats
    skills: SkillStats
    remote: RemoteStats
    insights: list[MarketInsight]
    outlook_label: OutlookLabel
    outlook_confidence: Confidence
    outlook_signals: dict[str, float | int | str]
    outlook_rule: str
    salary_band: SalaryBand | None
    title_candidates: list[EmployerCount]  # reused shape: (title, postings)


# --- LLM usage ---------------------------------------------------------------

class LLMCall(BaseModel):
    """One model invocation. Token counts are None when the provider reported no usage."""

    purpose: str  # schema name for structured output, "search_tools" for the tool-calling turn
    model: str
    ok: bool
    is_fallback: bool
    attempt: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float


class LLMUsageSummary(BaseModel):
    """Totals over every LLM call in the run. Token totals cover only the calls that
    reported usage; they are null when no call did."""

    calls: int
    calls_by_model: dict[str, int]
    fallback_calls: int
    failed_calls: int
    calls_without_token_usage: int
    input_tokens: int | None
    output_tokens: int | None
    seconds: float


# --- Brief -------------------------------------------------------------------

class BriefNarrative(BaseModel):
    """The only prose the LLM writes. Numbers must come from the supplied facts."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    recommended_title: str = Field(description="One of the candidate titles, copied exactly.")
    outlook_reason: str = Field(description="One sentence explaining the given outlook label.")


class MarketRecommendation(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    top_skills: list[str]
    notes: list[str]


class RunNotes(BaseModel):
    original_request: str
    interpreted_request: HiringRequest
    questions_and_answers: list[ClarificationExchange]
    search_plan: SearchPlan | None
    plan_feedback: str | None
    queries_run: list[str]
    live_api_calls: int
    cached_api_calls: int
    matched_total: int
    postings_fetched: int = 0  # unique postings fetched, before the on-role check
    postings_off_role: int = 0  # fetched postings the LLM judged a different role
    postings_analysed: int
    duplicates_removed: int
    broaden_attempts: int
    insufficient_evidence: bool
    errors: list[str]
    assumptions: list[str]
    models_used: list[str]
    llm_usage: LLMUsageSummary
    data_source: str = "The Adzuna API (https://developer.adzuna.com)"
    generated_at: datetime


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[MarketInsight]
    recommendations: MarketRecommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
