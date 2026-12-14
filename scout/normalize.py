"""Raw Adzuna dicts -> JobPosting, the title rule (fallback relevance check), and duplicate removal."""

import re
from datetime import datetime

from scout import config
from scout.schemas import JobPosting

SENIORITY_WORDS = {
    "intern", "junior", "jr", "mid", "senior", "sr", "lead", "principal", "staff",
    "head", "associate", "entry", "level", "i", "ii", "iii", "iv",
}
STOPWORDS = {"and", "or", "of", "the", "a", "an", "for", "to", "in", "with", "-", "&"}
DESCRIPTION_FINGERPRINT_CHARS = 200  # snippets are 500 chars; 200 ignores trailing truncation noise
COMPANY_SUFFIXES = re.compile(
    r"\b(private|pvt|limited|ltd|inc|llc|llp|corp|corporation|co|company|gmbh|plc)\b\.?", re.I
)


def normalize_posting(raw: dict, country_code: str, search_keywords: str) -> JobPosting | None:
    """Return None for records missing the fields every later step needs."""
    if not raw.get("id") or not raw.get("title") or not raw.get("created"):
        return None
    return JobPosting(
        id=str(raw["id"]),
        title=_clean(raw["title"]),
        company=_clean((raw.get("company") or {}).get("display_name") or "Unknown employer"),
        location=_clean((raw.get("location") or {}).get("display_name") or ""),
        created=datetime.fromisoformat(raw["created"].replace("Z", "+00:00")),
        description=_clean(raw.get("description") or ""),
        redirect_url=raw.get("redirect_url") or "",
        category=(raw.get("category") or {}).get("label"),
        contract_time=raw.get("contract_time"),
        # Salary keys are absent (not null) when the ad has no salary: observed live.
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        # Adzuna sends "0"/"1" strings; "1" marks its own estimate.
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        currency=config.COUNTRY_CURRENCY.get(country_code, "UNKNOWN"),
        search_keywords=search_keywords,
    )


def core_tokens(title: str) -> set[str]:
    """Words that define the occupation: 'Senior Data Analyst II' -> {'data', 'analyst'}."""
    tokens = re.findall(r"[a-z0-9+#.]+", title.lower())
    return {t for t in tokens if t not in SENIORITY_WORDS and t not in STOPWORDS}


def is_relevant(posting_title: str, reference_titles: list[str]) -> bool:
    """Relevant when every core word of at least one reference title is in the posting title.

    'Data Analyst' matches 'Senior Data Analyst - SQL' but not 'Data Engineer'.
    """
    posting = core_tokens(posting_title)
    return any(ref and ref <= posting for ref in (core_tokens(t) for t in reference_titles))


def dedupe(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Collapse reposts and multi-location copies of one vacancy.

    Live data (2026-12-12, US sample): repeated ads share title, employer and the
    exact description text but differ in id and location (one employer posted the
    same job in 3 cities). Same title and employer with a different description
    were separate openings. So the key is title + employer + description
    fingerprint; location is deliberately not part of it. The earliest is kept.
    """
    unique, _ = dedupe_with_copies(postings)
    return unique, len(postings) - len(unique)


def dedupe_with_copies(postings: list[JobPosting]) -> tuple[list[JobPosting], dict[str, int]]:
    """dedupe(), plus how many reposts collapsed into each kept posting (keyed by its id).

    Relevance is judged after deduplication, so the per-posting counts let the
    repost rate count only the reposts of postings that turn out to be on-role.
    """
    kept: dict[tuple[str, str, str], JobPosting] = {}
    copies: dict[str, int] = {}
    for posting in sorted(postings, key=lambda p: p.created):
        key = (_key_text(posting.title), normalize_company(posting.company),
               _key_text(posting.description)[:DESCRIPTION_FINGERPRINT_CHARS])
        first = kept.setdefault(key, posting)
        if first is not posting:
            copies[first.id] = copies.get(first.id, 0) + 1
    return list(kept.values()), copies


def normalize_company(name: str) -> str:
    return _key_text(COMPANY_SUFFIXES.sub(" ", name))


def _key_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9+#]+", text.lower()))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _to_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
