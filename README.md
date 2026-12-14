# Talent Market Scout

A LangGraph agent that turns a hiring request such as "Data Analyst, Bangalore" into a short market brief: how many postings are open, what they pay, which skills employers ask for, and how hard the role is likely to be to hire. It asks clarifying questions when the request is ambiguous ("Engineer, Texas"), searches real postings through the Adzuna API with model-driven tool calls, computes every statistic in Python, and outputs JSON plus Markdown.

The design rule behind most decisions: **the LLM never produces a number.** Python computes counts, shares and percentiles from the postings. The LLM interprets the request, chooses search queries, extracts skills from ad text, and writes three short prose fields. A check rejects any prose that contains a number not present in the computed facts.

## What it does beyond the minimum

A scout can meet the brief by sending postings to an LLM and printing its answer. This one is built so a recruiter can check every claim, and each item below is backed by a test, a measurement or a sample file.

| What | How | Proof |
|---|---|---|
| Numbers cannot be invented | Python computes every count, share and percentile. LLM prose with a number that is not in the computed facts is replaced by a template. | `test_guard_flags_numbers_not_in_facts`, `test_invented_number_in_prose_is_replaced_by_template` |
| Every insight traces to postings | Each insight lists its posting ids and calculation. `samples/*/postings.json` holds every fetched posting with the LLM's on-role verdict, its raw skills and a link to the ad. | `test_sample_evidence_lists_every_fetched_posting_with_its_verdict`, [samples/](samples/) |
| Skill extraction is measured, not assumed | 30 hand-labelled postings. Precision/recall rose from 0.67/0.33 to 0.87/0.41 after the fixes the eval found (grounding, employer-name and job-title checks). | `python -m scripts.eval_skills`, [LLM_DESIGN.md](docs/LLM_DESIGN.md#skill-extraction-eval) |
| The model was chosen by measurement | Four Gemini models were scored on the same eval set; `gemini-3.5-flash` scored highest on precision (0.80) with 0.73 recall. | [LLM_DESIGN.md](docs/LLM_DESIGN.md) |
| Off-role postings are left out | The LLM reads title and snippet and judges whether each posting is the same occupation; managers and neighbouring roles are left out. In the Bangalore sample 52 of 99 fetched postings were off-role. The title rule takes over if the LLM fails. | `test_decision_two_counts_on_role_postings_and_reads_each_posting_once`, `test_llm_failure_falls_back_to_title_rule_for_relevance` |
| Two human checkpoints, not one | Clarifying questions with a follow-up round when an answer is vague, then an optional plan review before any API call. Runs resume after a restart with SQLite. | `test_ambiguous_request_pauses_and_resumes_on_same_thread`, `test_vague_answers_stop_after_max_rounds`, `test_paused_run_resumes_after_graph_is_rebuilt_on_same_file` |
| Real tool calling | `search_jobs` is a `@tool` the model calls; it sees summaries, while raw postings travel as the tool artifact and never return to its context. The graph caps the calls. | `test_postings_arrive_through_model_tool_calls`, `test_tool_calls_trimmed_to_budget` |
| Thin data is said, not hidden | No salary band from fewer than 5 advertised salaries; Adzuna's predicted salaries are excluded; skills need 3 distinct employers to be recommended; every insight has a confidence tag. | `test_predicted_salaries_excluded_and_counted`, `test_recommendation_leaves_out_skills_from_too_few_employers` |
| API quota is protected | 24-hour cache, a live-call cap, a budget check shown at plan review, and a cached-data-only mode. | `test_cache_hit_makes_no_http_call`, `test_plan_review_flags_short_budget_and_records_cache_only_choice` |
| Failures degrade, not crash | Each LLM step retries, then switches to a fallback model, then to a rule. 32 failure cases are mapped to the test that proves each one. | [EDGE_CASES.md](docs/EDGE_CASES.md), `tests/test_failure_paths.py` |

103 offline tests run in about 6 seconds with a fake LLM and mocked HTTP, so they use no API quota.

## Quick start

Requires Python 3.12+ (developed on 3.14).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ADZUNA_APP_ID, ADZUNA_APP_KEY, GOOGLE_API_KEY
```

- Adzuna key: free at <https://developer.adzuna.com>.
- Gemini key: <https://aistudio.google.com/apikey>. On the free tier keep `SCOUT_LLM_RPM=5`. Daily quota is small (20 requests/day per model was observed for `gemini-3.5-flash`), and one run uses about 8 to 15 requests. With billing enabled, set `SCOUT_LLM_RPM=0`. Every setting is listed in [docs/RUNNING.md](docs/RUNNING.md).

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

## Walkthrough

Screenshots from the Streamlit app (`streamlit run app.py`), taken on 2026-12-14.

**A clear request runs straight through.** "Data Analyst, Bangalore" needs no questions. Only 2 postings advertise pay, so the brief shows no salary band and says why.

![Home screen](docs/screenshots/01-home.png)
![Brief for Data Analyst, Bangalore](docs/screenshots/02-clear-brief.png)

Every insight links to the postings behind it:

![Evidence postings](docs/screenshots/03-evidence.png)

**An ambiguous request pauses for questions.** "Engineer, Texas" asks which kind of engineer and which city. The options come from the LLM; "Other" and a free-text box let you answer anything.

![Clarifying questions](docs/screenshots/04-ambiguous-questions.png)

With "Let me review the search plan" ticked, the run pauses again before any Adzuna call. You can approve the plan, or edit the titles, location and age.

![Search plan review](docs/screenshots/06-plan-review.png)

![Brief for Software Engineer, Austin](docs/screenshots/05-ambiguous-brief.png)

Run notes record the original request, the questions and answers, every search made, and what was excluded and why:

![Run notes](docs/screenshots/07-run-notes.png)

## Documentation

| Document | Answers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How is the graph wired? What does each node and state field do? Which numbers come from Python and which text from the LLM? |
| [docs/HUMAN_IN_THE_LOOP.md](docs/HUMAN_IN_THE_LOOP.md) | How do the two pauses work, how does a run resume, and what is remembered across runs? |
| [docs/TOOL_CALLING.md](docs/TOOL_CALLING.md) | How is Adzuna exposed as a `@tool`, and how are API failures and quotas handled? |
| [docs/LLM_DESIGN.md](docs/LLM_DESIGN.md) | What does each LLM step do, what happens when output is malformed, which model and why, and how is skill extraction measured? |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | How are demand, pay, skills, confidence and the outlook computed, and why these thresholds? |
| [docs/EDGE_CASES.md](docs/EDGE_CASES.md) | What does the agent do in each failure case, and which test proves it? |
| [docs/RUNNING.md](docs/RUNNING.md) | Every setting, quotas, persistence, and how to run it for a demo or a deployment. |
| [docs/WRITEUP.md](docs/WRITEUP.md) | One-page summary: architecture, human in the loop, failure modes, what's next. |

## Samples

[`samples/`](samples/) holds two live runs from 2026-12-14 with `gemini-3.5-flash`. `scripts/run_samples.py` regenerates them. Each has:
- `brief.json` and `brief.md`: the brief.
- `questions.json`: the questions asked and the answers given.
- `postings.json`: every fetched posting with the LLM's on-role verdict, its raw skills, and a link to the ad, so each count can be traced to postings.

- `clear_data_analyst_bangalore`: no pause. 202 matched, 99 fetched, 52 judged a different role (data engineers, business analysts, support engineers, product owners), 47 analysed. Only 2 of 47 advertise pay, so there is no salary band.
- `ambiguous_engineer_texas`: paused to ask which kind of engineer and which city, then resumed with "Software engineer" and "Austin". 1,077 matched, 98 fetched, 10 judged a different role (engineering managers and leaders, one building-automation engineer), 88 analysed. 71 Adzuna-estimated salaries were excluded; the band (135,000 to 188,000 USD) rests on 17 advertised salaries. Top skills: AI, C++, backend, Linux, Python.

## Known limitations

- **Snippets, not full ads.** Adzuna returns the first 500 characters of each description, often company boilerplate. In the eval set, 15 of 30 snippets name no skill at all. Skill shares are lower bounds, and required and preferred skills cannot be told apart. Skill insights are capped at Medium confidence.
- **Sparse pay data in some markets.** In the Bangalore sample about 10% of postings advertise pay. The brief says so instead of using Adzuna's estimated salaries.
- **Pay period is inferred.** Adzuna has no period field. Values below per-currency ceilings are read as hourly or monthly. This is a heuristic and is logged when used.
- **The outlook is demand-side only.** The job board shows employer demand, not candidate supply. "Hard to fill" is a proxy (high volume plus reposts or seniority), and outlook confidence is never High.
- **Relevance is the LLM's call.** For a borderline title, the verdict can differ between runs. Off-role postings and example titles are listed in the run notes so a reviewer can check them. Postings that Adzuna's keyword search never returned are not seen at all.
- **Duplicate detection is heuristic.** Two genuinely separate openings with identical title, employer and description text would be merged.
- **LLM steps are not deterministic.** Skill extraction can differ between runs over the same postings. Counts come only from grounded skills, but which skills surface can vary.
- **Coverage.** One job board, at most 8 search calls per run (up to 400 postings), and only Adzuna's country sites. `in` and `us` were verified live.
- **No currency conversion by default.** Without an explicit `SCOUT_FX_RATES` entry, pay stays in local currency and the brief says so. No exchange rate is bundled, because it would be an untraceable number.
- **Persistence is opt-in.** Without `SCOUT_DB_PATH`, the checkpointer and Store are in memory, and a restart loses paused runs and preferences.
- **Remote share is approximate.** It matches words in 500-character snippets, so it undercounts. It can also match other senses of the words ("remote sensing") or negations ("not remote").
- **The budget check counts search calls, not retries.** One search can use up to 3 live calls when Adzuna returns errors, so a run can need more calls than `budget_short` assumes.

## Data source and terms

Job data comes from **The Adzuna API**. Adzuna's terms allow personal and academic research and evaluating the API on its free tier. Commercial analysis needs a written agreement with Adzuna. This repository is an assessment prototype:
- Samples contain derived statistics and, in `postings.json`, posting metadata with links to the original ads. Adzuna's ad text is not republished.
- The on-disk cache is git-ignored.
- A deployed copy should be password-protected (`SCOUT_APP_PASSWORD`).

## Layout

```
scout/
  graph.py         nodes and edges
  routing.py       conditional-edge functions
  state.py         ScoutState
  schemas.py       Pydantic models (LLM outputs, postings, stats, brief)
  nodes/           intake (+ interrupts), search loop, extraction + on-role selection, brief, memory
  adzuna.py        HTTP client: retries, cache, call cap
  tools.py         search_jobs @tool
  normalize.py     raw -> JobPosting, title rule, dedupe
  skills.py        alias map, grounding, employer-name check, fallback extractor
  analysis.py      all statistics, confidence, outlook
  guard.py         number guard
  llm.py           structured output with retry and fallback model
  prompts.py, config.py, render.py, cli.py
app.py             Streamlit UI
scripts/           run_samples.py, export_graph.py, eval_skills.py
tests/             103 offline tests (fake LLM, synthetic postings, mocked HTTP)
eval/              labelled skill set and saved predictions
samples/           two live runs
docs/              design docs (see Documentation above), WRITEUP.md, graph.png
```
