# Talent Market Scout: write-up

## Architecture

The agent is a 13-node LangGraph `StateGraph` over a `TypedDict` state. Values inside the state are Pydantic models. I split the work along one line: **the LLM handles language, Python handles numbers.**
- Gemini interprets the request, drafts the search plan, chooses search calls, extracts skills from ad snippets, and writes three prose fields.
- Python normalises and deduplicates postings and computes every count, percentile, share, confidence tag and the outlook label.

That split is what makes "every number traces back to real postings" enforceable rather than hoped for. Each insight carries its supporting-posting count, evidence ids and calculation. A guard rejects LLM prose containing any number absent from the computed facts.

The two required decisions are conditional edges with small, side-effect-free routers:
- **Clarify or skip:** `route_after_assessment`.
- **Enough postings or broaden:** `route_after_collect`. Up to two deterministic broadening steps (drop seniority and widen the window; then the whole country). With enough postings, the same router returns `Send` objects that fan skill extraction out in parallel batches of 40.

The search step is a real tool loop. `search_jobs` is a `@tool` bound to the model. The model emits `tool_calls`, `ToolNode` runs them, and the model sees short summaries and decides whether to page further or stop. Raw postings travel as the tool's artifact and never re-enter the model's context. The graph, not the model, owns the call budget and the stopping rule.

## Human in the loop

`ask_clarification` pauses with `interrupt()` and a payload of 1 to 3 questions. The `InMemorySaver` checkpointer stores the state under the run's `thread_id`. `Command(resume=answers)` on the same thread re-runs that node from its first line, and this time `interrupt()` returns the answers.

Because the node re-runs, the LLM call that writes the questions lives in the preceding node, `assess_request`. The clarify node has no side effects before the pause. A test checks that the question-writing call runs exactly once per round.

Answers loop back to `assess_request`, so a vague answer gets one sharper follow-up. After two rounds the agent proceeds and states its interpretation in the run notes.

An optional second pause, `review_plan`, lets the user approve or edit the search plan before any API call. In the Streamlit UI the compiled graph and checkpointer are cached per process, and the browser session keeps only the `thread_id`. A Store remembers an explicitly stated currency per user across runs.

## Failure modes (honest)

- **Skills are the weakest dimension.** Adzuna returns 500-character snippets, often company boilerplate, so skill shares are lower bounds and skill confidence is capped at Medium.
  - Grounding removes invented skills, and ranking by distinct employers stops one employer's template from dominating. Before that fix, "AI" topped the Austin list because of one employer's 12 ads.
  - A 30-posting labelled set measures it: precision 0.67 and recall 0.33 at first, 0.87 and 0.41 after fixes the eval pointed to (employer names counted as skills, a Unicode-hyphen grounding bug). Half the snippets name no skill at all, so recall is capped by the data. The set is small and was used to tune the prompt, so the figures are optimistic.
  - Extraction still varies between runs on the same postings.
- **Pay data is often sparse.** 6 of 62 Bangalore postings advertised pay. The brief reports that instead of falling back on Adzuna's predicted salaries, which made up 69 of the 89 Austin postings. Pay periods are inferred by value thresholds because Adzuna has no period field.
- **The outlook is a demand-side proxy.** The job board shows employer demand, not candidate supply, and the rules (volume, employer count, reposts, seniority) are my own thresholds.
- **Relevance is a title rule.** It misses unconventional titles and depends on the plan's variants. Deduplication can merge two genuine openings whose text is identical.
- **Gemini's free tier was a real constraint:** 5 requests/minute and 20 requests/day for `gemini-3.5-flash`. I added a client-side rate limiter and a fallback model for every LLM step, including the tool-calling turn. The first version lacked that fallback and silently degraded to plan-driven queries. The samples were produced with `gemini-3.5-flash-lite`.

## What's next

- Fetch full ad text from `redirect_url` where the site's terms allow it, to fix skill coverage and separate required from preferred skills.
- Move persistence from SQLite (now opt-in via `SCOUT_DB_PATH`) to Postgres for a multi-user deployment.
- Add a second data source (e.g. Jooble) to estimate coverage, and use cross-source agreement as an input to confidence.
- Compare with earlier runs for the same role and location to show demand and pay trends, and calibrate the outlook thresholds against actual time-to-fill data.
- Grow the skill eval set beyond 30 postings, with a second labeller, and keep a held-out split that the prompt is never tuned on.
