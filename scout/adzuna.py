"""Adzuna search client: retries, on-disk cache and a hard cap on live calls.

Observed live (2026-12-12): a transient 503 came back with an HTML body, so
error handling never assumes the body is JSON.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import httpx

from scout import config

log = logging.getLogger(__name__)
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class AdzunaError(RuntimeError):
    pass


class CallBudgetExceeded(AdzunaError):
    pass


def live_calls_used(call_log: Path = config.ADZUNA_CALL_LOG) -> int:
    """Live HTTP calls recorded in the persistent log, across all runs."""
    if not call_log.exists():
        return 0
    return sum(1 for line in call_log.read_text().splitlines() if line.strip())


def live_calls_left(call_log: Path = config.ADZUNA_CALL_LOG,
                    limit: int = config.ADZUNA_LIVE_CALL_LIMIT) -> int:
    return max(0, limit - live_calls_used(call_log))


@dataclass
class SearchResult:
    count: int
    results: list[dict]
    from_cache: bool


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        http: httpx.Client | None = None,
        cache_dir: Path | None = config.ADZUNA_CACHE_DIR,
        call_log: Path = config.ADZUNA_CALL_LOG,
        live_call_limit: int = config.ADZUNA_LIVE_CALL_LIMIT,
        sleep: Callable[[float], None] = time.sleep,
        cache_only: bool = False,
    ):
        if not app_id or not app_key:
            raise AdzunaError("ADZUNA_APP_ID and ADZUNA_APP_KEY must be set in .env or Streamlit secrets")
        self._credentials = {"app_id": app_id, "app_key": app_key}
        self._http = http or httpx.Client(timeout=config.ADZUNA_TIMEOUT_SECONDS)
        self._cache_dir = cache_dir
        self._call_log = call_log
        self._live_call_limit = live_call_limit
        self._sleep = sleep
        self.cache_only = cache_only  # serve cached responses only; never make an HTTP call

    def search(self, country: str, keywords: str, location: str,
               max_days_old: int, page: int) -> SearchResult:
        params = {
            "what": keywords,
            "results_per_page": config.ADZUNA_RESULTS_PER_PAGE,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if location:
            params["where"] = location
        cache_key = {"country": country, "page": page, **params}

        cached = self._read_cache(cache_key)
        if cached is not None:
            return SearchResult(cached.get("count", 0), cached.get("results", []), from_cache=True)
        if self.cache_only:
            raise AdzunaError("cache-only mode: no cached response for this query, and no live call was made")

        url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
        body = self._get_with_retries(url, {**self._credentials, **params})
        self._write_cache(cache_key, body)
        return SearchResult(body.get("count", 0), body.get("results", []), from_cache=False)

    def live_calls_used(self) -> int:
        return live_calls_used(self._call_log)

    def live_calls_left(self) -> int:
        return live_calls_left(self._call_log, self._live_call_limit)

    # --- internals ---------------------------------------------------------

    def _get_with_retries(self, url: str, params: dict) -> dict:
        delay = config.ADZUNA_BACKOFF_SECONDS
        last_problem = "no attempt made"
        for attempt in range(1, config.ADZUNA_MAX_ATTEMPTS + 1):
            self._count_live_call(url)
            try:
                response = self._http.get(url, params=params)
            except httpx.TimeoutException:
                last_problem = "timeout"
            except httpx.TransportError as exc:
                last_problem = f"network error ({type(exc).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError:
                        raise AdzunaError("Adzuna returned HTTP 200 with a non-JSON body")
                last_problem = f"HTTP {response.status_code}"
                if response.status_code not in RETRYABLE_STATUS:
                    raise AdzunaError(f"Adzuna rejected the request: {last_problem} {_short_body(response)}")
            log.warning("Adzuna attempt %d/%d failed: %s", attempt, config.ADZUNA_MAX_ATTEMPTS, last_problem)
            if attempt < config.ADZUNA_MAX_ATTEMPTS:
                self._sleep(delay)
                delay *= 2
        raise AdzunaError(f"Adzuna unavailable after {config.ADZUNA_MAX_ATTEMPTS} attempts ({last_problem})")

    def _count_live_call(self, url: str) -> None:
        if self.live_calls_left() <= 0:
            raise CallBudgetExceeded(
                f"live call limit of {self._live_call_limit} reached (ADZUNA_LIVE_CALL_LIMIT)"
            )
        self._call_log.parent.mkdir(parents=True, exist_ok=True)
        with self._call_log.open("a") as f:
            f.write(f"{datetime.now().isoformat()} {url}\n")

    def _cache_path(self, key: dict) -> Path | None:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
        return self._cache_dir / f"{digest}.json"

    def _read_cache(self, key: dict) -> dict | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        if age > timedelta(hours=config.ADZUNA_CACHE_TTL_HOURS):
            return None
        return json.loads(path.read_text())

    def _write_cache(self, key: dict, body: dict) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body))


def _short_body(response: httpx.Response) -> str:
    text = response.text.strip().replace("\n", " ")
    return "(HTML error page)" if text.startswith("<") else text[:200]
