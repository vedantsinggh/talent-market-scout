# LLM design

What each LLM step decides, what it is never allowed to decide, and what happens when its output is wrong.
The rule behind all of it: **the LLM never produces a number.** Every count, share and percentile is computed in Python ([ARCHITECTURE.md](ARCHITECTURE.md#where-the-numbers-come-from)).

## The five LLM steps

| Node | Output schema | Decides | Fallback when every model fails |
|---|---|---|---|
| `assess_request` | `RequestAssessment` | Role, location, country, seniority, work mode, currency; whether to ask; 1 to 3 questions | Split the request on its first comma and ask for the location. Never guesses a country. |
| `plan_search` | `SearchPlan` | 2 to 4 title variants, location, window | One variant: the requested role. |
| `call_search_model` | tool calls (`search_jobs`) | Which searches to run and when to stop | One query per plan title, issued by code. |
| `extract_skills_batch` | `BatchSkills` | Skills written in each posting; whether each posting is on-role | Dictionary skill matching; the title rule decides relevance. |
| `write_brief` | `BriefNarrative` | Summary, outlook reason, choice of title from observed titles | Template sentences built from the computed insights. |

Prompts are in [`scout/prompts.py`](../scout/prompts.py). Each one states what the model decides and what it must not do (for skills: no employer names, no duties, nothing not written in the text).

## Structured output, retries and the fallback model

[`scout/llm.py`](../scout/llm.py) wraps two models, primary and fallback, behind two methods that every node uses:

- **`structured(schema, messages)`** calls `with_structured_output(schema, include_raw=True)`.
  - If the reply does not validate, the validation error is sent back to the model and it gets one more try (`STRUCTURED_OUTPUT_ATTEMPTS = 2`).
  - A provider error (quota, 5xx, timeout) is not retried on the same model, because an immediate retry rarely helps. The SDK already retries transport errors twice (`LLM_TRANSPORT_RETRIES`).
  - After the primary model, the fallback model gets the same treatment. If both fail, the node uses the rule-based fallback in the table above and records it in the run notes.
- **`invoke_with_tools(tools, messages)`** runs one tool-calling turn and moves to the fallback model on a provider error.

Every call, failed or not, is recorded as an `LLMCall`: purpose, model, attempt, fallback flag, seconds, and tokens from `usage_metadata`. The brief's run notes total them. Token counts are null, not 0, when the provider reports none.

## Guards on what the LLM writes

- **Numbers in prose:** every number in `write_brief`'s text must appear in the facts it was given. On a violation the model gets one retry with the offending numbers listed, then a template is used ([`scout/guard.py`](../scout/guard.py)).
- **Skills:** a skill is kept only if its wording appears in that posting's title or snippet and it is not the employer's own name.
- **Relevance:** the on-role verdict decides which postings are analysed. Off-role counts and example titles go into the run notes, so a reviewer can check the verdicts.
- **Recommended title:** must be one of the five most common observed titles.
- **Search:** the graph, not the model, owns the call budget. Extra tool calls are trimmed, and raw postings never re-enter the model's context.

## The relevance check on the samples

The on-role verdict was checked against the samples by comparing it with the title rule, posting by posting (`samples/*/postings.json`).

- **The first prompt was too lenient.** It asked only whether a posting was "a different occupation", and counted "Director, Software Engineering" and six other engineering managers as Software Engineers, and analytics managers as Data Analysts. Their pay would have skewed the salary band. The prompt now asks whether a recruiter would compete for the same candidates, and names people-management roles and neighbouring occupations as off-role.
- **With the stricter prompt the verdicts beat the title rule where they disagree.** "Consultant - Environmental" was kept; its snippet advertises an Environmental Data Analyst. "Software Engineer Analyst" (a building-automation role) and "Data Operation Analyst" (data-pipeline work) were dropped. The title rule gets all three wrong.
- **Verdicts are not fully stable.** "Senior Finance Operations Specialist", whose snippet advertises a Senior Data Analyst, was kept in one run and dropped when the samples were regenerated later the same day with the same prompt. "Data Management Analyst" and "Analyst-Data Science" were judged off-role for "Data Analyst"; a reviewer could argue either way. There is no labelled relevance set yet, so these observations are not a measured accuracy.

## Job titles returned as skills

The first `gemini-3.5-flash` samples listed "Software Engineer", "Senior Software Engineer" and "Staff Software Engineer" among the top skills for Software Engineer, because those words are in the snippets and so pass the grounding check. The prompt now says not to list job titles, and `scout.skills.is_job_title` drops any skill whose last word is an occupation noun ("engineer", "analyst", "developer", "manager", ...). "Backend" or "Data Analytics" are kept. The drop count is in `SkillStats.job_title_dropped` and a run note. The 30-posting skill eval is unchanged by this check.

## Rate limiting

Gemini's free tier allowed 5 requests per minute per model (HTTP 429 observed on 2026-12-12). `SCOUT_LLM_RPM` sets a client-side `InMemoryRateLimiter` per model with a bucket of 1, so parallel `Send` branches queue instead of bursting. With billing enabled, set `SCOUT_LLM_RPM=0` to turn the limiter off.

## Model choice

Primary `gemini-3.5-flash`, fallback `gemini-3.5-flash-lite` (`SCOUT_PRIMARY_MODEL`, `SCOUT_FALLBACK_MODEL`). On 2026-12-14, after billing was enabled, the models available to the key were compared on the skill eval below (one run each, same prompt):

| Model | Precision | Recall |
|---|---|---|
| `gemini-3.5-flash` | 0.80 | 0.73 |
| `gemini-3.8-flash` | 0.75 | 0.55 |
| `gemini-pro-latest` | 0.28 | 0.67 |
| `gemini-3.1-pro-preview` | 0.33 | 0.92 |

The pro models over-extract: they list duties and generic phrases ("data analysis") as skills, about 90 false positives each. `gemini-3.8-flash` scored lower and returned HTTP 503 ("high demand") on its first attempt. Extraction varies between runs, so only the gap to the pro models is clearly real.

## Skill extraction eval

The skills dimension is the one an LLM decides, so it is the one measured. [`eval/skills_gold.json`](../eval/skills_gold.json) holds 30 cached Adzuna postings (15 Data Analyst in Bangalore, 15 Software Engineer in Austin, sampled with a fixed seed) with gold skills labelled under rules written in the file. [`scripts/eval_skills.py`](../scripts/eval_skills.py) runs the production extraction node once over them and scores micro precision and recall on canonical skill names. The script uses the same `check_skill` function as the brief, so it scores what the brief counts.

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
