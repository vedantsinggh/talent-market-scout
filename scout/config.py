"""Central configuration: model names, API limits, graph limits and analysis thresholds.

Thresholds are judgment calls, not industry standards. docs/ANALYSIS.md explains each one.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- LLM -------------------------------------------------------------------
PRIMARY_MODEL = os.getenv("SCOUT_PRIMARY_MODEL", "gemini-3.5-flash")
FALLBACK_MODEL = os.getenv("SCOUT_FALLBACK_MODEL", "gemini-3.5-flash-lite")
LLM_TIMEOUT_SECONDS = 90
LLM_TRANSPORT_RETRIES = 2  # retries inside the SDK for network/5xx errors
STRUCTURED_OUTPUT_ATTEMPTS = 2  # validation retries per model before falling back
# Client-side request spacing per model. Gemini's free tier allows 5 requests/minute
# per model (observed as HTTP 429 on 2026-12-12). 0 disables the limiter (paid tier).
LLM_REQUESTS_PER_MINUTE = float(os.getenv("SCOUT_LLM_RPM", "5"))

# --- Adzuna ----------------------------------------------------------------
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE = 50  # verified live: larger values are capped at 50
ADZUNA_TIMEOUT_SECONDS = 20
ADZUNA_MAX_ATTEMPTS = 3  # first try + 2 retries on 429 / 5xx / timeout
ADZUNA_BACKOFF_SECONDS = 1.5  # doubled after each failed attempt
ADZUNA_CACHE_DIR = PROJECT_ROOT / ".cache" / "adzuna"
ADZUNA_CACHE_TTL_HOURS = 24
ADZUNA_CALL_LOG = PROJECT_ROOT / ".cache" / "adzuna_calls.log"
# Hard stop on live HTTP calls across all runs, to protect the free-tier quota.
ADZUNA_LIVE_CALL_LIMIT = int(os.getenv("ADZUNA_LIVE_CALL_LIMIT", "20"))

# --- Persistence -----------------------------------------------------------
# SQLite file for checkpoints (paused runs) and the Store (preferences), so both
# survive a restart. Empty = in memory, lost on exit. Suggested: .cache/scout.sqlite
# (relative paths resolve against the project root).
SCOUT_DB_PATH = os.getenv("SCOUT_DB_PATH", "")

# Adzuna country sites and the currency their salaries are published in.
# "in" and "us" were verified with live calls; the rest come from Adzuna's site list.
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

# Optional FX rates for showing pay in a currency other than the posting's.
# Format: "INR:USD=0.0112,GBP:USD=1.27". No rates are bundled: an invented rate
# would be an untraceable number. Without a rate, pay stays in local currency.
FX_RATES_ENV = os.getenv("SCOUT_FX_RATES", "")

# --- Graph limits ----------------------------------------------------------
MAX_CLARIFICATION_ROUNDS = 2
MAX_QUESTIONS_PER_ROUND = 3
MAX_BROADEN_ATTEMPTS = 2
MIN_RELEVANT_POSTINGS = 30  # below this, quartiles and shares swing on single postings
DEFAULT_TARGET_POSTINGS = 100
DEFAULT_MAX_DAYS_OLD = 30
MAX_SEARCH_CALLS_PER_ATTEMPT = 4
MAX_SEARCH_CALLS_PER_RUN = 8
MAX_SEARCH_MODEL_TURNS_PER_ATTEMPT = 4  # stops a model that keeps calling tools
SKILL_BATCH_SIZE = 40  # postings per LLM extraction call (500-char snippets ~ 6k tokens)

# --- Analysis thresholds ---------------------------------------------------
RECENT_DAYS_SHORT = 7
RECENT_DAYS_LONG = 14
TOP_EMPLOYERS = 5
TOP_SKILLS = 10
EVIDENCE_IDS_PER_INSIGHT = 10  # ids stored per insight; the full set stays in stats

# Adzuna has no work-mode field. For a remote request this word is appended to the
# 'what' keywords, so Adzuna requires it somewhere in the ad. Onsite, hybrid and any
# are not filtered: onsite is the unstated default in most ads, and requiring
# "hybrid" would drop every hybrid role whose ad does not use that exact word.
REMOTE_SEARCH_KEYWORD = "remote"

MIN_SALARIES_FOR_RANGE = 5
MIN_SALARIES_FOR_OUTLIER_FILTER = 8
TUKEY_FENCE = 1.5
HOURS_PER_YEAR = 2080  # 40 h x 52 weeks

# A value below the hourly ceiling is read as hourly pay; below the monthly
# ceiling as monthly; otherwise annual. Adzuna gives no period field.
PERIOD_CEILINGS = {  # currency: (hourly_ceiling, monthly_ceiling)
    "USD": (200, 15_000), "GBP": (150, 12_000), "EUR": (150, 12_000),
    "AUD": (250, 20_000), "CAD": (250, 20_000), "NZD": (250, 20_000),
    "SGD": (250, 20_000), "CHF": (250, 20_000),
    "INR": (2_000, 150_000),
}

# Confidence thresholds (see docs/ANALYSIS.md)
DEMAND_HIGH_ANALYSED = 50
DEMAND_HIGH_MATCHED = 100
DEMAND_MEDIUM_ANALYSED = 15
PAY_HIGH_COUNT = 30
PAY_HIGH_DISCLOSURE = 0.30
PAY_MEDIUM_COUNT = 10
SKILL_MEDIUM_SHARE = 0.20
SKILL_MEDIUM_ANALYSED = 30
SKILL_MEDIUM_EMPLOYERS = 5  # one employer's repeated boilerplate must not look like a market trend
RECOMMEND_SKILL_MIN_EMPLOYERS = 3  # a skill led with in a job description must come from several employers

# Hiring outlook (demand-side proxy)
COMPETITIVE_MATCHES = 200
COMPETITIVE_EMPLOYERS = 15
HARD_TO_FILL_REPOST_RATE = 0.20
SENIOR_LEVELS = {"senior", "lead", "principal"}

# Broadening ladder: posting window (days) used on broaden attempt 1 and 2
BROADEN_MAX_DAYS_OLD = (60, 90)
