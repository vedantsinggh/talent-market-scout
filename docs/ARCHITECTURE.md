# Architecture

How the graph is wired, what each node owns, and which part of the brief comes from the LLM versus Python.

## The graph

All wiring is in [`scout/graph.py`](../scout/graph.py). Routers are in [`scout/routing.py`](../scout/routing.py). Dashed edges are conditional.

![Compiled graph](graph.png)

`graph.png` is drawn from `graph.get_graph()`, so it matches the compiled wiring. Blue nodes call the LLM. Yellow nodes pause with `interrupt()`. `scripts/export_graph.py` also writes the Mermaid text (`graph.mmd`). The hand-written diagram below adds the edge conditions.

```mermaid
flowchart TD
    START([start]) --> load_preferences
    load_preferences --> assess_request
    assess_request -.->|unclear and rounds left| ask_clarification
    assess_request -.->|clear, or 2 rounds used| plan_search
    ask_clarification -->|"interrupt(); resume with answers"| assess_request
    plan_search -.->|plan approval on| review_plan
    plan_search -.->|approval off| call_search_model
    review_plan -->|"interrupt(); approve or edit"| call_search_model
    call_search_model -.->|tool_calls| run_search_tools
    run_search_tools --> call_search_model
    call_search_model -.->|no tool_calls / budget spent| collect_postings
    collect_postings -.->|"Send per batch of unread postings"| extract_skills_batch
    collect_postings -.->|nothing new to read| select_relevant_postings
    extract_skills_batch -->|skills + on-role verdict| select_relevant_postings
    select_relevant_postings -.->|too few on-role and broaden attempts < 2| broaden_search
    broaden_search --> call_search_model
    select_relevant_postings -.->|enough, or retries used| compute_market_stats
    compute_market_stats --> write_brief
    write_brief --> save_preferences
    save_preferences --> END([end])
```

The two required decisions:

1. **Is the request clear?** `route_after_assessment` reads the `RequestAssessment` written by `assess_request`. If it's unclear and rounds remain, the graph goes to `ask_clarification`, which calls `interrupt()`. After the user answers, the graph goes back to `assess_request`, not forward. A vague answer ("not sure") therefore gets one sharper follow-up question. After `MAX_CLARIFICATION_ROUNDS = 2`, the agent proceeds and records its interpretation as an assumption.
2. **Are there enough relevant postings?** Relevance is judged by the LLM before it is counted:
   - `route_after_collect` fans out one `Send` per batch of 40 postings not read yet. Each `extract_skills_batch` branch lists the posting's skills and marks it on-role or not, so "BI Analyst" can count for "Data Analyst" while "Data Entry Operator" does not.
   - `select_relevant_postings` keeps the on-role postings. If an LLM batch fails, or the model skips a posting, the title rule decides instead (every core word of the role or a plan variant must be in the title).
   - `route_after_selection` compares on-role postings with `MIN_RELEVANT_POSTINGS = 30`. Below that, it goes to `broaden_search`, at most twice. Attempt 1 drops seniority words and widens the window to 60 days. Attempt 2 searches the whole country over 90 days. After a broaden, only the new postings are sent to the LLM.
   - A run that ends short of the target gets a Low-confidence "coverage" insight at the top of the brief.

### Why these nodes are separate

Each node has one reason to exist and is testable on its own:

- **`assess_request` and `ask_clarification` are separate because of how `interrupt()` resumes.** On resume, LangGraph re-runs the interrupted node from its first line. If the LLM call that writes the questions lived in the same node, it would run again, cost a request, and could produce different questions. `ask_clarification` therefore has no side effects before `interrupt()`.
- **`call_search_model` and `run_search_tools` form the standard tool loop.** The model's `AIMessage.tool_calls` are executed by `ToolNode`, and the resulting `ToolMessage`s go back to the model. The loop ends when the model stops asking, or when the graph's call budget runs out (`MAX_SEARCH_CALLS_PER_ATTEMPT = 4`, `MAX_SEARCH_CALLS_PER_RUN = 8`).
- **`collect_postings` is pure Python and rebuilds the fetched set from every tool result so far.** Re-running it after a broaden step gives the same result plus the new postings.
- **`select_relevant_postings` is separate from extraction** because it must run after every parallel branch has merged, and again after each broaden. It is pure Python, so decision 2 reads a count, not an LLM reply.
- **`compute_market_stats` contains no LLM call.** That is where every number in the brief is computed.

### Why the LLM extracts skills but not demand or pay

The brief asks for analysis on three dimensions: demand, pay and skills. The LLM handles only the dimension that needs language understanding:

- **Skills need reading.** Ad text names the same skill many ways, and duties are mixed with requirements. The LLM reads each batch of postings and proposes skills. Python keeps a skill only if its wording appears in that posting, then counts it.
- **Demand and pay are arithmetic.** Counts, recency, employer concentration and salary percentiles come from structured fields. An LLM adds no understanding there. It can miscount or invent a figure, and a reviewer cannot check its working.
- **The LLM still interprets all three dimensions.** `write_brief` gets the computed facts for demand, pay and skills. It writes the summary, the outlook reason and the title choice. The number guard checks that prose.

This split is why every number in the brief has a `calculation` string and evidence ids.

## State

`ScoutState` is a `TypedDict` ([`scout/state.py`](../scout/state.py)). Values inside it are Pydantic models from [`scout/schemas.py`](../scout/schemas.py). Most fields are overwritten by the node that owns them. Fields marked *append* use a reducer.

| Field | Written by | Purpose |
|---|---|---|
| `raw_request`, `user_id`, `require_plan_approval` | caller | Input. `user_id` keys the long-term Store. |
| `preferences` | `load_preferences` | Currency remembered from earlier runs. |
| `request` | `assess_request` | Role, location, Adzuna country code, seniority, work mode, currency. |
| `currency_source` | `assess_request` | `user` / `memory` / `local`. Only `user` currencies are saved back. |
| `assessment` | `assess_request` | `is_clear`, ambiguities, 1 to 3 questions. Read by router 1. |
| `clarifications` *(append)* | `ask_clarification` | Q&A per round. Goes into run notes. |
| `clarification_rounds` | `ask_clarification` | Bounds the clarify loop. |
| `search_plan` | `plan_search`, `review_plan`, `broaden_search` | Title variants, country, location, window, target count. |
| `relevance_titles` | `plan_search`, `review_plan` | Title rule used when the LLM gives no relevance verdict. |
| `plan_feedback` | `review_plan` | What the user changed, if anything. |
| `messages` *(add_messages)* | search loop | The model's tool calls and the tool results. Only the search loop uses messages. |
| `search_calls_made`, `attempt_calls`, `attempt_model_turns` | `call_search_model` | Budget counters. Per-attempt counters reset on broaden. |
| `broaden_attempts` | `broaden_search` | 0 to 2. Read by router 2. |
| `fetched_postings`, `repost_copies` | `collect_postings` | Every normalised, deduplicated posting fetched, on-role or not, and the reposts collapsed into each. |
| `api_total_matches` | `collect_postings` | Adzuna's `count`: total matches, as opposed to postings analysed. |
| `queries_run`, `live_api_calls`, `cached_api_calls`, `search_errors` | `collect_postings` | Run notes. Rebuilt on every collect, so overwritten. |
| `skill_extractions` *(append)* | `extract_skills_batch` | Skills and on-role verdict per posting. Parallel `Send` branches merge here. |
| `skill_fallback_batches` *(append)* | `extract_skills_batch` | Batches handled by dictionary matching after an LLM failure. |
| `postings`, `postings_off_role`, `duplicates_removed`, `relevance_notes` | `select_relevant_postings` | On-role postings (the only ones analysed), how many were judged a different role, and reposts of on-role postings. Read by router 2. |
| `stats` | `compute_market_stats` | `MarketStats`: the only source of numbers in the brief. |
| `brief`, `brief_markdown` | `write_brief` | Final `MarketBrief` and its Markdown rendering. |
| `models_used`, `assumptions` *(append)* | any node | Run notes. |

## Where the numbers come from

| Brief part | Produced by |
|---|---|
| Every count, share, percentile, posting count, evidence id | `scout/analysis.py` (Python) |
| Confidence tags, hiring outlook label | Rules in `scout/analysis.py`, thresholds in `scout/config.py` |
| Summary, outlook reason, choice of title from observed titles | Gemini, given only the computed facts |
| Run notes, including LLM usage | Assembled from state |

- **Number guard** ([`scout/guard.py`](../scout/guard.py)): every number in the LLM's prose must appear in the facts text it was given. On a violation the model gets one retry with the offending numbers listed, then a template sentence built from the insights is used instead.
- **Recommended title:** the model's suggestion must be one of the five most common observed titles.
- **Evidence:** every insight carries `supporting_postings`, up to 10 `evidence_posting_ids` (Adzuna ids), and a `calculation` string. The UI's evidence panel links each id to the original ad.

Method details and threshold reasoning are in [`docs/ANALYSIS.md`](ANALYSIS.md). In short:
- **Pay** uses only advertised salaries: Adzuna's own estimates (`salary_is_predicted = "1"`) are excluded and counted. Each posting's midpoint is annualised when it looks hourly or monthly. Tukey-fence outliers are dropped. The brief reports median, P25 and P75, but only when at least 5 salaries exist.
- **Duplicates** are keyed on title + employer + description fingerprint, not location: live data showed the same ad copied across three cities under different ids.
- **Remote share** counts postings whose title or snippet mentions remote, hybrid or work from home. It is a lower bound because snippets are cut at 500 characters. When the search itself required "remote", the brief says the share describes that filtered search, not the market.
- **LLM usage:** every LLM call is recorded with its purpose, model, attempt, fallback flag, latency and tokens from `usage_metadata`. The run notes report totals and calls per model. Token totals are null, not 0, when the provider reports no usage.
- **Skills** proposed by the LLM are kept only if their wording appears in that posting's text and is neither the employer's own name ("dbt" at "dbt Labs") nor a job title ("Senior Software Engineer"). Aliases are merged (Postgres = PostgreSQL), each skill counts once per posting, and skills are ranked by number of distinct employers so one employer's boilerplate can't top the list.
- **Skill recommendation:** "Lead the job description with" lists only skills named by at least 3 distinct employers (`RECOMMEND_SKILL_MIN_EMPLOYERS`). The brief says how many skills qualified and how many postings name any skill at all.
