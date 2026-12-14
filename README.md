# Talent Market Scout

A LangGraph agent that turns a hiring request such as "Data Analyst, Bangalore" into a short market brief: how many postings are open, what they pay, which skills employers ask for, and how hard the role is likely to be to hire. It asks clarifying questions when the request is ambiguous ("Engineer, Texas"), searches real postings through the Adzuna API with model-driven tool calls, computes every statistic in Python, and outputs JSON plus Markdown.

The design rule behind most decisions: **the LLM never produces a number.** Python computes counts, shares and percentiles from the postings. The LLM interprets the request, chooses search queries, extracts skills from ad text, and writes three short prose fields. A check rejects any prose that contains a number not present in the computed facts.

## Quick start

Requires Python 3.12+ (developed on 3.14).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ADZUNA_APP_ID, ADZUNA_APP_KEY, GOOGLE_API_KEY
```

- Adzuna key: free at <https://developer.adzuna.com>.
- Gemini key: <https://aistudio.google.com/apikey>. On the free tier keep `SCOUT_LLM_RPM=5`. Daily quota is small (20 requests/day per model was observed for `gemini-3.5-flash`), and one run uses about 7 to 9 requests. With billing enabled, set `SCOUT_LLM_RPM=0`.

```bash
# Command line: questions are asked with input()
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas" --approve-plan --save out/engineer_texas
python -m scout.cli "Data Analyst, Bangalore" --cache-only   # no live Adzuna calls
python -m scout.cli --thread <id>   # resume a paused run (needs SCOUT_DB_PATH to survive a restart)

# Web UI
streamlit run app.py

# Tests: no network; fake LLM and synthetic postings
python -m pytest -q

# Regenerate docs/graph.png from the compiled graph (local Graphviz, no API calls)
python scripts/export_graph.py

# Score skill extraction against 30 labelled postings (offline, from saved predictions)
python -m scripts.eval_skills
python -m scripts.eval_skills --predict   # one live LLM call, refreshes eval/skills_predictions.json
```

- **Persistence:** set `SCOUT_DB_PATH=.cache/scout.sqlite` to keep paused runs and remembered preferences in SQLite across restarts. Leave it empty to keep everything in memory.

## The graph

All wiring is in [`scout/graph.py`](scout/graph.py). Routers are in [`scout/routing.py`](scout/routing.py). Dashed edges are conditional.

![Compiled graph](docs/graph.png)

`docs/graph.png` is drawn from `graph.get_graph()`, so it matches the compiled wiring. Blue nodes call the LLM. Yellow nodes pause with `interrupt()`. `scripts/export_graph.py` also writes the Mermaid text (`docs/graph.mmd`). The hand-written diagram below adds the edge conditions.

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
    collect_postings -.->|too few and broaden attempts < 2| broaden_search
    broaden_search --> call_search_model
    collect_postings -.->|"enough, or retries used: Send per batch"| extract_skills_batch
    collect_postings -.->|zero postings| compute_market_stats
    extract_skills_batch --> compute_market_stats
    compute_market_stats --> write_brief
    write_brief --> save_preferences
    save_preferences --> END([end])
```

The two required decisions:

1. **Is the request clear?** `route_after_assessment` reads the `RequestAssessment` written by `assess_request`. If it's unclear and rounds remain, the graph goes to `ask_clarification`, which calls `interrupt()`. After the user answers, the graph goes back to `assess_request`, not forward. A vague answer ("not sure") therefore gets one sharper follow-up question. After `MAX_CLARIFICATION_ROUNDS = 2`, the agent proceeds and records its interpretation as an assumption.
2. **Are there enough relevant postings?** `route_after_collect` compares unique relevant postings with `MIN_RELEVANT_POSTINGS = 30`:
   - Below that, it goes to `broaden_search`, at most twice. Attempt 1 drops seniority words and widens the window to 60 days. Attempt 2 searches the whole country over 90 days.
   - With enough postings, or with retries used up, it fans out one `Send` per batch of 40 postings for parallel skill extraction.
   - A run that ends short of the target gets a Low-confidence "coverage" insight at the top of the brief.

### Why these nodes are separate

Each node has one reason to exist and is testable on its own:

- **`assess_request` and `ask_clarification` are separate because of how `interrupt()` resumes.** On resume, LangGraph re-runs the interrupted node from its first line. If the LLM call that writes the questions lived in the same node, it would run again, cost a request, and could produce different questions. `ask_clarification` therefore has no side effects before `interrupt()`.
- **`call_search_model` and `run_search_tools` form the standard tool loop.** The model's `AIMessage.tool_calls` are executed by `ToolNode`, and the resulting `ToolMessage`s go back to the model. The loop ends when the model stops asking, or when the graph's call budget runs out (`MAX_SEARCH_CALLS_PER_ATTEMPT = 4`, `MAX_SEARCH_CALLS_PER_RUN = 8`).
- **`collect_postings` is pure Python and rebuilds the posting set from every tool result so far.** Re-running it after a broaden step gives the same result plus the new postings.
- **`compute_market_stats` contains no LLM call.** That is where every number in the brief is computed.

### Why the LLM extracts skills but not demand or pay

The brief asks for analysis on three dimensions: demand, pay and skills. The LLM handles only the dimension that needs language understanding:

- **Skills need reading.** Ad text names the same skill many ways, and duties are mixed with requirements. The LLM reads each batch of postings and proposes skills. Python keeps a skill only if its wording appears in that posting, then counts it.
- **Demand and pay are arithmetic.** Counts, recency, employer concentration and salary percentiles come from structured fields. An LLM adds no understanding there. It can miscount or invent a figure, and a reviewer cannot check its working.
- **The LLM still interprets all three dimensions.** `write_brief` gets the computed facts for demand, pay and skills. It writes the summary, the outlook reason and the title choice. The number guard checks that prose.

This split is why every number in the brief has a `calculation` string and evidence ids.

## State

`ScoutState` is a `TypedDict` ([`scout/state.py`](scout/state.py)). Values inside it are Pydantic models from [`scout/schemas.py`](scout/schemas.py). Most fields are overwritten by the node that owns them. Fields marked *append* use a reducer.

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
| `relevance_titles` | `plan_search`, `review_plan` | Titles a posting must match to count as relevant. |
| `plan_feedback` | `review_plan` | What the user changed, if anything. |
| `messages` *(add_messages)* | search loop | The model's tool calls and the tool results. Only the search loop uses messages. |
| `search_calls_made`, `attempt_calls`, `attempt_model_turns` | `call_search_model` | Budget counters. Per-attempt counters reset on broaden. |
| `broaden_attempts` | `broaden_search` | 0 to 2. Read by router 2. |
| `postings` | `collect_postings` | Normalised, relevant, deduplicated `JobPosting`s. |
| `api_total_matches` | `collect_postings` | Adzuna's `count`: total matches, as opposed to postings analysed. |
| `duplicates_removed`, `queries_run`, `live_api_calls`, `cached_api_calls`, `search_errors`, `collection_notes` | `collect_postings` | Run notes. Rebuilt on every collect, so overwritten. |
| `skill_extractions` *(append)* | `extract_skills_batch` | Parallel `Send` branches merge here. |
| `skill_fallback_batches` *(append)* | `extract_skills_batch` | Batches handled by dictionary matching after an LLM failure. |
| `stats` | `compute_market_stats` | `MarketStats`: the only source of numbers in the brief. |
| `brief`, `brief_markdown` | `write_brief` | Final `MarketBrief` and its Markdown rendering. |
| `models_used`, `assumptions` *(append)* | any node | Run notes. |

## Human in the loop

- **Pausing:** `ask_clarification` calls `interrupt({"type": "clarification", "questions": [...]})`. The run stops, and the checkpointer stores the state under the run's `thread_id`.
- **Resuming:** the caller resumes with `graph.invoke(Command(resume=answers), {"configurable": {"thread_id": same_id}})`. LangGraph reloads that checkpoint and re-runs `ask_clarification` from the top. This time `interrupt()` returns `answers`, and the node writes them to `clarifications`.
- **The checkpointer** is an `InMemorySaver` by default. With `SCOUT_DB_PATH` set, it is a `SqliteSaver`, so a paused run survives a restart. `python -m scout.cli --thread <id>` resumes it. The Pydantic state classes are registered in the serializer allowlist of both savers. Without that, LangGraph warns that a future version will refuse to load them.
- **Second pause (optional):** with `require_plan_approval=True` (`--approve-plan`, or the sidebar checkbox), `review_plan` pauses before any API call. Resume with `{"action": "approve"}` or `{"action": "edit", "plan": {...}}`. Invalid edits are rejected by `SearchPlan` validation, the original plan is kept, and the rejection is recorded.
- **Budget before spending:** the plan-review payload includes `live_calls_left` (Adzuna calls left under `ADZUNA_LIVE_CALL_LIMIT`), `max_search_calls` and `budget_short`. When the budget is short, the UI and CLI warn and offer to approve with cached data only. The CLI prints the budget at start even without plan review, and the sidebar always shows it.
- **In the web UI,** the compiled graph, checkpointer and Store are created once per server process (`st.cache_resource`). The browser session holds only its `thread_id`. Each Streamlit rerun reads `graph.get_state(config).interrupts` to decide whether to show questions, the plan editor, or the brief.
- **Long-term memory (stretch):** a currency the user names explicitly ("... in USD") is saved to the LangGraph Store under `("preferences", user_id)`. The next run for that user applies it when no currency is named, and the brief records the source. By default the Store is in memory and lasts until the process exits. With `SCOUT_DB_PATH` set, it is a `SqliteStore` and survives restarts.

## Tool calling

`search_jobs` ([`scout/tools.py`](scout/tools.py)) is a LangChain `@tool`:
- It has a Pydantic argument schema: page 1 to 10, window 1 to 365 days.
- It is bound to Gemini with `bind_tools`.
- It uses `response_format="content_and_artifact"`. The model reads a short summary ("1033 postings match... sample titles..."). The raw postings travel in `ToolMessage.artifact`, which only `collect_postings` reads, so postings never go back into the model's context.

The model chooses keywords, location and pages. For example, after seeing that "Software Engineer" matched 1,033 postings, it asked for page 2 rather than trying a variant. The graph owns the budget and the stopping rule.

API failures never raise out of the tool:
- The Adzuna client retries 429, 5xx and timeouts with exponential backoff, 3 attempts in total. It never assumes an error body is JSON: a live 503 came back as an HTML page.
- On final failure the tool returns `ERROR: ...`. The model can try something else, and the error appears in the brief's run notes.
- Responses are cached on disk for 24 h, keyed by query.
- `ADZUNA_LIVE_CALL_LIMIT` hard-stops live calls across runs, to protect the free quota.
- Cache-only mode (`--cache-only`, or the sidebar checkbox) serves cached responses and never makes an HTTP call. A cache miss returns `ERROR: cache-only mode: ...` to the model.
- For remote requests, the graph adds `remote` to every search's keywords in code, whatever the model chose. Adzuna has no work-mode field, so on-site and hybrid requests are not filtered.

## Where the numbers come from

| Brief part | Produced by |
|---|---|
| Every count, share, percentile, posting count, evidence id | `scout/analysis.py` (Python) |
| Confidence tags, hiring outlook label | Rules in `scout/analysis.py`, thresholds in `scout/config.py` |
| Summary, outlook reason, choice of title from observed titles | Gemini, given only the computed facts |
| Run notes, including LLM usage | Assembled from state |

- **Number guard** ([`scout/guard.py`](scout/guard.py)): every number in the LLM's prose must appear in the facts text it was given. On a violation the model gets one retry with the offending numbers listed, then a template sentence built from the insights is used instead.
- **Recommended title:** the model's suggestion must be one of the five most common observed titles.
- **Evidence:** every insight carries `supporting_postings`, up to 10 `evidence_posting_ids` (Adzuna ids), and a `calculation` string. The UI's evidence panel links each id to the original ad.

Method details and threshold reasoning are in [`docs/ANALYSIS.md`](docs/ANALYSIS.md). In short:
- **Pay** uses only advertised salaries: Adzuna's own estimates (`salary_is_predicted = "1"`) are excluded and counted. Each posting's midpoint is annualised when it looks hourly or monthly. Tukey-fence outliers are dropped. The brief reports median, P25 and P75, but only when at least 5 salaries exist.
- **Duplicates** are keyed on title + employer + description fingerprint, not location: live data showed the same ad copied across three cities under different ids.
- **Remote share** counts postings whose title or snippet mentions remote, hybrid or work from home. It is a lower bound because snippets are cut at 500 characters. When the search itself required "remote", the brief says the share describes that filtered search, not the market.
- **LLM usage:** every LLM call is recorded with its purpose, model, attempt, fallback flag, latency and tokens from `usage_metadata`. The run notes report totals and calls per model. Token totals are null, not 0, when the provider reports no usage.
- **Skills** proposed by the LLM are kept only if their wording appears in that posting's text and is not the employer's own name ("dbt" at "dbt Labs"). Aliases are merged (Postgres = PostgreSQL), each skill counts once per posting, and skills are ranked by number of distinct employers so one employer's boilerplate can't top the list.
- **Skill recommendation:** "Lead the job description with" lists only skills named by at least 3 distinct employers (`RECOMMEND_SKILL_MIN_EMPLOYERS`). The brief says how many skills qualified and how many postings name any skill at all.

## Robustness

| Situation | Behaviour | Test |
|---|---|---|
| Ambiguous request | Pauses with 1 to 3 questions, resumes on the same thread | `test_ambiguous_request_pauses_and_resumes_on_same_thread` |
| Vague answer | Re-assessed. At most 2 rounds, then proceeds with recorded assumptions | `test_vague_answers_stop_after_max_rounds` |
| Few postings | Broadens twice, then a Low-confidence coverage insight | `test_too_few_postings_broadens_twice_then_reports_insufficient_evidence` |
| Adzuna down | Brief with 0 postings, errors listed, no salary band | `test_api_down_still_returns_honest_brief` |
| 429 / 503 HTML / timeout | Retried with backoff, then an error string to the model | `tests/test_adzuna_and_tool.py` |
| More than 200 postings | Split into batches of 40, extracted in parallel via `Send` | `test_more_than_200_postings_are_split_into_parallel_batches` |
| Malformed LLM output | Validation error sent back once, then fallback model, then rule-based or dictionary fallback | `tests/test_llm.py`, `test_structured_output_failure_falls_back_without_crashing` |
| LLM invents a number | Retry, then template | `test_invented_number_in_prose_is_replaced_by_template` |
| LLM invents a skill | Dropped by the grounding check | `test_skills_hallucinated_by_model_are_not_counted` |
| LLM returns the employer's name as a skill | Dropped and counted | `test_skill_that_is_the_employers_name_is_dropped` |
| Unicode hyphens in ad text ("Full‑Stack") | Folded before matching | `test_grounding_folds_unicode_hyphens` |
| Skill named by only one or two employers | Left out of the JD recommendation, with a note | `test_recommendation_leaves_out_skills_from_too_few_employers` |
| Hourly, monthly or missing pay | Annualised with a logged assumption, or excluded | `tests/test_analysis.py` |
| Model asks for too many searches | Trimmed to budget, noted in run notes | `test_tool_calls_trimmed_to_budget` |
| Unsupported country | Tool refuses without an HTTP call; brief explains | `test_tool_reports_unsupported_country_without_calling_api` |
| Hourly, monthly, annual, predicted and missing pay in one run | Annualised, predicted excluded, numbers pass the guard | `test_mixed_salary_periods_annualise_exclude_predicted_and_pass_the_guard` |
| Adzuna budget short | Plan review warns and offers cached data only | `test_plan_review_flags_short_budget_and_records_cache_only_choice`, `test_ui_shows_budget_and_offers_cache_only_when_short` |
| Process restart mid-run | Paused run resumes from SQLite | `test_paused_run_resumes_after_graph_is_rebuilt_on_same_file`, `test_thread_flag_resumes_paused_run_after_restart` |

## Skill extraction eval

The skills dimension is the one an LLM decides, so it is the one measured. [`eval/skills_gold.json`](eval/skills_gold.json) holds 30 cached Adzuna postings (15 Data Analyst in Bangalore, 15 Software Engineer in Austin, sampled with a fixed seed) with gold skills labelled under rules written in the file. [`scripts/eval_skills.py`](scripts/eval_skills.py) runs the production extraction node once over them and scores micro precision and recall on canonical skill names. The script uses the same `check_skill` function as the brief, so it scores what the brief counts.

| Run (`gemini-3.5-flash-lite`, one run each) | Precision | Recall |
|---|---|---|
| Before: original prompt, grounding only | 0.67 | 0.33 |
| After: employer-name filter, prompt changes, Unicode hyphen fix | 0.87 | 0.41 |
| Dictionary fallback (no LLM) | 0.77 | 0.27 |

What the eval found, and the fix for each:
- **Employer names and products counted as skills:** "dbt" from "dbt Labs", "AI software" from a company description. Fixed with the employer-name filter and a prompt rule excluding what the employer builds or sells.
- **Skills in titles and domain methods missed:** "Full Stack", "Ind AS 109". Fixed with a prompt rule. The prompt's examples deliberately differ from the eval set's wording.
- **A grounding bug:** the title "Full‑Stack" uses a Unicode non-breaking hyphen, so a correct skill was dropped. `mentions()` now folds Unicode hyphens.
- **15 of 30 snippets name no skill at all.** This is the main reason recall is low. It is a data limit, not a model limit, and the brief now reports it.

Caveats: 30 postings is a small set, the labels are one person's judgement, and the prompt was revised after seeing errors on this set, so the "after" figure is optimistic. LLM output varies between runs.

## Samples

[`samples/`](samples/) holds two live runs from 2026-12-12. Each has `brief.json`, `brief.md`, and `questions.json` (questions asked and answers given). Both used `gemini-3.5-flash-lite`, because the free-tier daily quota for `gemini-3.5-flash` ran out during development. `scripts/run_samples.py` regenerates them.

- `clear_data_analyst_bangalore`: no pause. 209 matched, 62 analysed. Only 6 of 62 postings advertise pay, so the pay insight is Low confidence.
- `ambiguous_engineer_texas`: paused to ask which kind of engineer and which city, then resumed with "Software engineer" and "Austin". 1,033 matched, 89 analysed, 69 Adzuna-estimated salaries excluded.

## Known limitations

- **Snippets, not full ads.** Adzuna returns the first 500 characters of each description, often company boilerplate. In the eval set, 15 of 30 snippets name no skill at all. Skill shares are lower bounds, and required and preferred skills cannot be told apart. Skill insights are capped at Medium confidence.
- **Sparse pay data in some markets.** In the Bangalore sample about 10% of postings advertise pay. The brief says so instead of using Adzuna's estimated salaries.
- **Pay period is inferred.** Adzuna has no period field. Values below per-currency ceilings are read as hourly or monthly. This is a heuristic and is logged when used.
- **The outlook is demand-side only.** The job board shows employer demand, not candidate supply. "Hard to fill" is a proxy (high volume plus reposts or seniority), and outlook confidence is never High.
- **Relevance is a title rule.** A posting counts if its title contains all core words of the role or a plan variant. Unusual titles are missed, and the plan's variants affect what counts. The LLM's per-posting relevance opinion is reported, not applied.
- **Duplicate detection is heuristic.** Two genuinely separate openings with identical title, employer and description text would be merged.
- **LLM steps are not deterministic.** Skill extraction can differ between runs over the same postings. Counts come only from grounded skills, but which skills surface can vary.
- **Coverage.** One job board, at most 8 search calls per run (up to 400 postings), and only Adzuna's country sites. `in` and `us` were verified live.
- **No currency conversion by default.** Without an explicit `SCOUT_FX_RATES` entry, pay stays in local currency and the brief says so. No exchange rate is bundled, because it would be an untraceable number.
- **Persistence is opt-in.** Without `SCOUT_DB_PATH`, the checkpointer and Store are in memory, and a restart loses paused runs and preferences.
- **Remote share is approximate.** It matches words in 500-character snippets, so it undercounts. It can also match other senses of the words ("remote sensing") or negations ("not remote").
- **The budget check counts search calls, not retries.** One search can use up to 3 live calls when Adzuna returns errors, so a run can need more calls than `budget_short` assumes.

## Data source and terms

Job data comes from **The Adzuna API**. Adzuna's terms allow personal and academic research and evaluating the API on its free tier. Commercial analysis needs a written agreement with Adzuna. This repository is an assessment prototype:
- Samples contain derived statistics and posting ids, not raw API responses.
- The on-disk cache is git-ignored.
- A deployed copy should be password-protected (`SCOUT_APP_PASSWORD`).

## Layout

```
scout/
  graph.py         nodes and edges
  routing.py       conditional-edge functions
  state.py         ScoutState
  schemas.py       Pydantic models (LLM outputs, postings, stats, brief)
  nodes/           intake (+ interrupts), search loop, analysis, brief, memory
  adzuna.py        HTTP client: retries, cache, call cap
  tools.py         search_jobs @tool
  normalize.py     raw -> JobPosting, relevance, dedupe
  skills.py        alias map, grounding, employer-name check, fallback extractor
  analysis.py      all statistics, confidence, outlook
  guard.py         number guard
  llm.py           structured output with retry and fallback model
  prompts.py, config.py, render.py, cli.py
app.py             Streamlit UI
scripts/           run_samples.py, export_graph.py, eval_skills.py
tests/             79 offline tests (fake LLM, synthetic postings, mocked HTTP)
eval/              labelled skill set and saved predictions
samples/           two live runs
docs/              ANALYSIS.md, WRITEUP.md, graph.png
```
