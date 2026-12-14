# Talent Market Scout: write-up

## Architecture

A 14-node LangGraph `StateGraph` over a `TypedDict` state holding Pydantic models. The split: **the LLM handles language, Python handles numbers.** Gemini interprets the request, drafts the search plan, chooses search calls, reads each posting for skills and an on-role verdict, and writes three prose fields. Python deduplicates postings and computes every count, percentile, share, confidence tag and the outlook label. Each insight carries its posting count, evidence ids and calculation, and a guard rejects LLM prose containing any number absent from the computed facts.

```mermaid
flowchart TD
    A[assess_request] -.->|unclear| C[["ask_clarification: interrupt()"]]
    C --> A
    A -.->|clear| P[plan_search]
    P -.->|review on| R[["review_plan: interrupt()"]]
    P -.-> M[call_search_model]
    R --> M
    M <-->|"search_jobs @tool"| T[run_search_tools]
    M --> K[collect_postings]
    K -.->|"Send per 40 unread"| X[extract_skills_batch]
    X --> S[select_relevant_postings]
    K -.-> S
    S -.->|"under 30 on-role, max 2x"| B[broaden_search]
    B --> M
    S -.->|enough| Q[compute_market_stats] --> W[write_brief]
```

Both required decisions are conditional edges with side-effect-free routers:
- **Clarify or skip:** `route_after_assessment`.
- **Enough postings or broaden:** `route_after_selection` counts postings the LLM judged on-role (the title rule decides only if the LLM fails), with up to two deterministic broadening steps (drop seniority and widen the window; then the whole country). Each broaden sends only new postings to the LLM.

What makes it checkable: skill extraction is scored against 30 hand-labelled postings (the model was chosen on that score), every fetched posting and its on-role verdict is saved with the samples, and 32 failure cases each map to a test (103 offline tests). The README's "What it does beyond the minimum" table links each claim to its proof.

Search is a real tool loop: `search_jobs` is a `@tool` bound to the model, `ToolNode` runs its `tool_calls`, and the model sees short summaries to decide whether to page further. Raw postings travel as the tool's artifact and never re-enter the model's context. The graph owns the call budget and stopping rule.

## Human in the loop

`ask_clarification` pauses with `interrupt()` and 1 to 3 questions; the checkpointer stores state under the `thread_id`, and `Command(resume=answers)` re-runs the node so `interrupt()` returns the answers. Because the node re-runs, the question-writing LLM call lives in the preceding `assess_request`; a test checks it runs once per round. Answers loop back to `assess_request`, so a vague answer gets one sharper follow-up; after two rounds the agent proceeds and states its interpretation. A second pause, `review_plan`, lets the user approve or edit the plan before any API call. A Store remembers a stated currency per user across runs.

## Failure modes

- **Skills are the weakest dimension.** Adzuna returns 500-character snippets, often boilerplate, so skill shares are lower bounds and confidence is capped at Medium. On a 30-posting labelled set, precision/recall went from 0.67/0.33 to 0.87/0.41 after fixes the eval found. Half the snippets name no skill, and the set was used for tuning, so the figures are optimistic.
- **Pay data is sparse.** 2 of 47 on-role Bangalore postings advertised pay. The brief says so rather than using Adzuna's predicted salaries. Pay periods are inferred by value thresholds.
- **The outlook is a demand-side proxy** with my own thresholds; the job board shows employer demand, not candidate supply.
- **Relevance is the LLM's call.** It reads the snippet, so it kept a "Consultant - Environmental" ad that was really a data analyst role, which a title rule misses. The first prompt also counted engineering managers and directors as engineers; a stricter prompt fixed that, but borderline titles still flip between runs ("Senior Finance Operations Specialist" did). Every verdict is in `samples/*/postings.json`. Deduplication can merge genuine openings with identical text.
- **Gemini's free tier** (5 requests/minute, 20/day) forced a client-side rate limiter and a fallback model for every LLM step. Samples use `gemini-3.5-flash` (billing enabled).

## What's next

- Fetch full ad text from `redirect_url` where terms allow, to fix skill coverage.
- Move persistence from opt-in SQLite to Postgres for multi-user deployment.
- Add a second source (e.g. Jooble) and use cross-source agreement in confidence.
- Track trends across runs and calibrate outlook thresholds against time-to-fill data.
- Grow the skill eval set with a second labeller and a held-out split.
