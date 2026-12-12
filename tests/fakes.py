"""Test doubles. All job data here is SYNTHETIC: generated to mimic the shape of
real Adzuna responses (fields observed live on 2026-12-12), never real postings."""

import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from scout.adzuna import AdzunaError, SearchResult
from scout.llm import LLMError
from scout.schemas import (
    BatchSkills,
    BriefNarrative,
    HiringRequest,
    LLMCall,
    PostingSkills,
    RequestAssessment,
    SearchPlan,
)

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
SYNTHETIC_COMPANIES = [f"Synthetic Co {i}" for i in range(1, 26)]


def synthetic_raw_posting(i: int, title: str = "Data Analyst", company: str | None = None,
                          salary: tuple[float, float] | None = None, predicted: bool = False,
                          days_old: int | None = None, location: str = "Bangalore, Karnataka",
                          description: str | None = None) -> dict:
    raw = {
        "id": f"syn-{i}",
        "title": title,
        "company": {"display_name": company or SYNTHETIC_COMPANIES[i % len(SYNTHETIC_COMPANIES)]},
        "location": {"display_name": location, "area": ["India", "Karnataka", "Bangalore"]},
        "created": (NOW - timedelta(days=days_old if days_old is not None else i % 30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": description or f"We need SQL and Python with Postgres experience. Excel a plus. Ref {i}.",
        "redirect_url": f"https://example.invalid/job/{i}",
        "category": {"label": "IT Jobs"},
        "salary_is_predicted": "1" if predicted else "0",
    }
    if salary:  # real API omits salary keys entirely when there is no salary
        raw["salary_min"], raw["salary_max"] = salary
    return raw


def synthetic_postings(n: int, start: int = 0, **kwargs) -> list[dict]:
    return [synthetic_raw_posting(start + i, salary=(800_000 + 10_000 * (i % 20), 1_200_000 + 10_000 * (i % 20))
                                  if i % 3 == 0 else None, **kwargs) for i in range(n)]


class FakeJobsClient:
    """Stands in for AdzunaClient. pages: {page_number: [raw postings]}."""

    def __init__(self, postings: list[dict] | None = None, count: int | None = None,
                 error: Exception | None = None):
        self.postings = postings or []
        self.count = count if count is not None else len(self.postings)
        self.error = error
        self.calls: list[dict] = []

    def search(self, country, keywords, location, max_days_old, page) -> SearchResult:
        self.calls.append({"country": country, "keywords": keywords, "location": location,
                           "max_days_old": max_days_old, "page": page})
        if self.error:
            raise self.error
        start = (page - 1) * 50
        return SearchResult(self.count, self.postings[start:start + 50], from_cache=False)


def assessment(role="Data Analyst", location="Bangalore", country="in", clear=True,
               questions=None, currency=None, work_mode="any") -> RequestAssessment:
    return RequestAssessment(
        request=HiringRequest(role=role, location=location, country_code=country, currency=currency,
                              work_mode=work_mode),
        is_clear=clear,
        ambiguities=[] if clear else ["role is ambiguous"],
        questions=questions or [],
    )


def plan(role="Data Analyst", location="Bangalore", country="in") -> SearchPlan:
    return SearchPlan(title_variants=[role], country_code=country, location=location,
                      max_days_old=30, target_postings=100, rationale="test")


def search_turn(keywords="Data Analyst", location="Bangalore", country="in", pages=(1,)) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "search_jobs",
        "args": {"keywords": keywords, "location": location, "country_code": country, "max_days_old": 30, "page": p},
        "id": f"call_{keywords}_{p}", "type": "tool_call"} for p in pages])


def skills_from_listing(messages) -> BatchSkills:
    """Return the skills actually written in each posting line, plus one invented skill."""
    listing = messages[-1].content
    out = []
    for posting_id, text in re.findall(r"\[(\S+)\] (.*)", listing):
        found = [s for s in ("SQL", "Python", "Postgres", "Excel") if s.lower() in text.lower()]
        out.append(PostingSkills(posting_id=posting_id, skills=found + ["Kubernetes"], is_relevant=True))
    return BatchSkills(postings=out)


FAKE_USAGE = {"input_tokens": 100, "output_tokens": 20}


class FakeLLM:
    """Scripted LLM. responses maps schema name -> list (consumed in order) or callable(messages).
    An Exception in the list is raised. tool_turns works the same for the tool-calling model.

    Every call returns LLMCall records like the real LLM. usage is the token count each
    successful call reports (None: the provider reported none). Purposes in fallback_for
    (schema names, or "search_tools") record a failed primary call before the fallback
    model answers. A scripted LLMError carries one failed primary record."""

    primary_name = "fake-llm"
    fallback_name = "fake-fallback"

    def __init__(self, responses: dict | None = None, tool_turns=None, usage: dict | None = FAKE_USAGE,
                 fallback_for: frozenset[str] = frozenset()):
        self.responses = responses or {}
        self.tool_turns = tool_turns if tool_turns is not None else []
        self.usage = usage
        self.fallback_for = fallback_for
        self.calls: dict[str, int] = defaultdict(int)
        self.tool_calls_made = 0

    def _record(self, purpose: str, model: str, ok: bool) -> LLMCall:
        usage = (self.usage or {}) if ok else {}
        return LLMCall(purpose=purpose, model=model, ok=ok, is_fallback=model == self.fallback_name, attempt=1,
                       input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                       seconds=0.5)

    def _finish(self, purpose: str, out):
        if isinstance(out, Exception):
            if isinstance(out, LLMError):
                out.calls = [self._record(purpose, self.primary_name, False)]
            raise out
        if purpose in self.fallback_for:
            return out, self.fallback_name, [self._record(purpose, self.primary_name, False),
                                             self._record(purpose, self.fallback_name, True)]
        return out, self.primary_name, [self._record(purpose, self.primary_name, True)]

    def structured(self, schema, messages):
        self.calls[schema.__name__] += 1
        handler = self.responses[schema.__name__]
        out = handler(messages) if callable(handler) else handler.pop(0) if len(handler) > 1 else handler[0]
        return self._finish(schema.__name__, out)

    def invoke_with_tools(self, tools, messages):
        self.tool_calls_made += 1
        turns = self.tool_turns
        out = turns(messages) if callable(turns) else (turns.pop(0) if turns else AIMessage(content="done"))
        return self._finish("search_tools", out)


def default_responses(**overrides) -> dict:
    responses = {
        "RequestAssessment": [assessment()],
        "SearchPlan": [plan()],
        "BatchSkills": skills_from_listing,
        "BriefNarrative": [BriefNarrative(summary="Demand is steady for this role.",
                                          recommended_title="Data Analyst",
                                          outlook_reason="Signals point to moderate demand.")],
    }
    responses.update(overrides)
    return responses


__all__ = ["AdzunaError"]
