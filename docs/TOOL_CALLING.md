# Tool calling

How the jobs API is exposed to the model and how API failures are contained.

`search_jobs` ([`scout/tools.py`](../scout/tools.py)) is a LangChain `@tool`:
- It has a Pydantic argument schema: page 1 to 10, window 1 to 365 days.
- It is bound to Gemini with `bind_tools`.
- It uses `response_format="content_and_artifact"`. The model reads a short summary ("1033 postings match... sample titles..."). The raw postings travel in `ToolMessage.artifact`, which only `collect_postings` reads, so postings never go back into the model's context.

The model chooses keywords, location and pages. For example, in a run on 2026-12-12, after seeing that "Software Engineer" matched 1,033 postings, it asked for page 2 rather than trying a variant. The graph owns the budget and the stopping rule.

API failures never raise out of the tool:
- The Adzuna client retries 429, 5xx and timeouts with exponential backoff, 3 attempts in total. It never assumes an error body is JSON: a live 503 came back as an HTML page.
- On final failure the tool returns `ERROR: ...`. The model can try something else, and the error appears in the brief's run notes.
- Responses are cached on disk for 24 h, keyed by query.
- `ADZUNA_LIVE_CALL_LIMIT` hard-stops live calls across runs, to protect the free quota.
- Cache-only mode (`--cache-only`, or the sidebar checkbox) serves cached responses and never makes an HTTP call. A cache miss returns `ERROR: cache-only mode: ...` to the model.
- For remote requests, the graph adds `remote` to every search's keywords in code, whatever the model chose. Adzuna has no work-mode field, so on-site and hybrid requests are not filtered.
