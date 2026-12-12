"""Adzuna client retries/budget/cache and the LangChain tool. HTTP is mocked; no live calls."""

import httpx
import pytest

from scout.adzuna import AdzunaClient, AdzunaError, CallBudgetExceeded, live_calls_left
from scout.tools import make_search_tool
from tests.fakes import FakeJobsClient, synthetic_postings

OK_BODY = {"count": 2, "mean": 1, "results": synthetic_postings(2)}


def client_with(responses, tmp_path, limit=20, cache_only=False):
    """responses: list of httpx.Response or exceptions, returned in order."""
    queue = list(responses)

    def handler(request):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return AdzunaClient("id", "key", http=http, cache_dir=tmp_path / "cache",
                        call_log=tmp_path / "calls.log", live_call_limit=limit, sleep=lambda s: None,
                        cache_only=cache_only)


def test_retries_503_html_then_succeeds(tmp_path):
    client = client_with([httpx.Response(503, text="<!DOCTYPE html><title>Uh oh</title>"),
                          httpx.Response(200, json=OK_BODY)], tmp_path)
    result = client.search("in", "data analyst", "Bangalore", 30, 1)
    assert result.count == 2 and len(result.results) == 2
    assert client.live_calls_used() == 2


def test_gives_up_after_repeated_429(tmp_path):
    client = client_with([httpx.Response(429, text="slow down")] * 3, tmp_path)
    with pytest.raises(AdzunaError, match="after 3 attempts"):
        client.search("in", "x", "", 30, 1)


def test_timeout_is_retried(tmp_path):
    client = client_with([httpx.ReadTimeout("t"), httpx.Response(200, json=OK_BODY)], tmp_path)
    assert client.search("in", "x", "", 30, 1).count == 2


def test_auth_error_not_retried(tmp_path):
    client = client_with([httpx.Response(401, text="bad key")], tmp_path)
    with pytest.raises(AdzunaError, match="HTTP 401"):
        client.search("in", "x", "", 30, 1)
    assert client.live_calls_used() == 1


def test_cache_hit_makes_no_http_call(tmp_path):
    client = client_with([httpx.Response(200, json=OK_BODY)], tmp_path)
    client.search("in", "x", "Pune", 30, 1)
    second = client.search("in", "x", "Pune", 30, 1)  # queue is empty: an HTTP call would fail
    assert second.from_cache and client.live_calls_used() == 1


def test_live_call_limit_blocks_before_request(tmp_path):
    client = client_with([], tmp_path, limit=0)
    with pytest.raises(CallBudgetExceeded):
        client.search("in", "x", "", 30, 1)


def test_live_calls_left_counts_down_from_persistent_log(tmp_path):
    (tmp_path / "calls.log").write_text("2026-12-11T10:00:00 url\n2026-12-11T10:01:00 url\n")
    client = client_with([httpx.Response(200, json=OK_BODY)], tmp_path, limit=5)
    assert client.live_calls_left() == 3
    client.search("in", "x", "", 30, 1)
    assert client.live_calls_left() == 2
    assert live_calls_left(tmp_path / "calls.log", limit=5) == 2  # same count without a client
    assert live_calls_left(tmp_path / "calls.log", limit=1) == 0  # never negative


def test_cache_only_serves_cache_and_never_calls_http(tmp_path):
    client_with([httpx.Response(200, json=OK_BODY)], tmp_path).search("in", "x", "Pune", 30, 1)  # fills cache
    offline = client_with([], tmp_path, cache_only=True)  # empty queue: any HTTP call would fail
    assert offline.search("in", "x", "Pune", 30, 1).from_cache
    with pytest.raises(AdzunaError, match="cache-only"):
        offline.search("in", "x", "Delhi", 30, 1)
    assert offline.live_calls_used() == 1  # only the call that filled the cache


def test_tool_reports_exhausted_budget_as_error_text(tmp_path):
    message = make_search_tool(client_with([], tmp_path, limit=0)).invoke(tool_call())
    assert message.content.startswith("ERROR: search budget exhausted") and message.artifact["error"]


def test_tool_reports_cache_miss_in_cache_only_mode_as_error_text(tmp_path):
    message = make_search_tool(client_with([], tmp_path, cache_only=True)).invoke(tool_call())
    assert message.content.startswith("ERROR") and "cache-only" in message.content


def tool_call(**args):
    base = {"keywords": "data analyst", "location": "Bangalore", "country_code": "in", "max_days_old": 30, "page": 1}
    return {"name": "search_jobs", "args": {**base, **args}, "id": "call_1", "type": "tool_call"}


def test_tool_returns_summary_to_model_and_postings_as_artifact():
    tool = make_search_tool(FakeJobsClient(synthetic_postings(3), count=120))
    message = tool.invoke(tool_call())
    assert "120 postings match" in message.content
    assert len(message.artifact["results"]) == 3
    assert "syn-0" not in message.content  # raw postings never go to the model


def test_tool_reports_unsupported_country_without_calling_api():
    client = FakeJobsClient()
    message = make_search_tool(client).invoke(tool_call(country_code="ng"))
    assert message.content.startswith("ERROR") and client.calls == []


def test_tool_turns_api_failure_into_error_text():
    tool = make_search_tool(FakeJobsClient(error=AdzunaError("Adzuna unavailable after 3 attempts (HTTP 503)")))
    message = tool.invoke(tool_call())
    assert message.content.startswith("ERROR") and message.artifact["error"]


def test_tool_schema_rejects_invalid_args():
    tool = make_search_tool(FakeJobsClient())
    with pytest.raises(Exception):
        tool.invoke(tool_call(page=0))
