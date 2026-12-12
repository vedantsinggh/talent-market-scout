"""The jobs API as a LangChain tool.

The tool returns two things (response_format="content_and_artifact"):
- content: a short text summary the model reads to decide its next call;
- artifact: the raw postings, which the graph keeps and the model never sees.
Errors come back as content starting with "ERROR:" instead of raising, so the
model can react (try another query, or stop) and the run continues.
"""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from scout import config
from scout.adzuna import AdzunaClient, AdzunaError, CallBudgetExceeded

SAMPLE_TITLES_SHOWN = 8


class SearchJobsInput(BaseModel):
    keywords: str = Field(description="Job title or keywords, e.g. 'data analyst'.")
    location: str = Field(description="City or region, e.g. 'Bangalore'. Empty string searches the whole country.")
    country_code: str = Field(description="Two-letter lowercase Adzuna country code, e.g. 'in', 'us', 'gb'.")
    max_days_old: int = Field(default=config.DEFAULT_MAX_DAYS_OLD, ge=1, le=365,
                              description="Only postings created within this many days.")
    page: int = Field(default=1, ge=1, le=10, description="1-based results page; each page holds up to 50 postings.")


def make_search_tool(client: AdzunaClient) -> BaseTool:
    @tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
    def search_jobs(keywords: str, location: str, country_code: str,
                    max_days_old: int = config.DEFAULT_MAX_DAYS_OLD, page: int = 1):
        """Search real job postings on the Adzuna job board. Returns how many postings
        match and sample titles. Use one call per job title variant; ask for page 2
        only when page 1 was full and more postings match."""
        query = {"keywords": keywords, "location": location, "country_code": country_code,
                 "max_days_old": max_days_old, "page": page}
        country = country_code.lower().strip()
        if country not in config.COUNTRY_CURRENCY:
            error = f"Adzuna has no site for country code '{country_code}'"
            return f"ERROR: {error}. Supported: {', '.join(sorted(config.COUNTRY_CURRENCY))}.", \
                _artifact(query, error=error)
        try:
            result = client.search(country, keywords, location, max_days_old, page)
        except CallBudgetExceeded as exc:
            return f"ERROR: search budget exhausted ({exc}). Stop searching.", _artifact(query, error=str(exc))
        except AdzunaError as exc:
            return f"ERROR: {exc}", _artifact(query, error=str(exc))

        titles = [r.get("title", "") for r in result.results[:SAMPLE_TITLES_SHOWN]]
        content = (f"{result.count} postings match '{keywords}' in '{location or country}'. "
                   f"Page {page} returned {len(result.results)}. Sample titles: {titles}")
        return content, _artifact(query, count=result.count, results=result.results, from_cache=result.from_cache)

    return search_jobs


def _artifact(query: dict, count: int = 0, results: list | None = None,
              from_cache: bool = False, error: str | None = None) -> dict:
    return {"query": query, "count": count, "results": results or [], "from_cache": from_cache, "error": error}
