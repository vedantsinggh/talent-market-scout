# Analysis method and thresholds

All of this is in [`scout/analysis.py`](../scout/analysis.py), with constants in [`scout/config.py`](../scout/config.py). The thresholds are judgment calls, not industry standards. Each one is stated here with its reason, so it can be challenged and changed in one place.

## Inputs and what was observed

The Adzuna fields used: `id`, `title`, `company.display_name`, `location.display_name`, `created`, `description` (a 500-character snippet), `salary_min`, `salary_max`, `salary_is_predicted`, `redirect_url`, plus the top-level `count`.

Live calls on 2026-12-12 showed:
- `results_per_page` is capped at 50.
- Salary keys are absent, not null, when an ad has no salary.
- `salary_is_predicted` is the string `"0"` or `"1"`. Predicted salaries are single values (`min == max`), not ranges.
- Repeated ads share title, employer and description text but have different ids and locations.

## Relevance and duplicates

- **Relevant (on-role) posting:** judged by the LLM while it reads the posting for skills. It is on-role when it is the requested role or a close variant (other seniority, specialisation or wording: "BI Analyst" for "Data Analyst"), and off-role when it is a different occupation ("Data Entry Operator", "Data Engineer"). Only on-role postings are analysed. The run notes give the off-role count with example titles, and `samples/*/postings.json` lists the verdict for every posting.
- **Title rule (fallback):** when an LLM batch fails or skips a posting, a posting is on-role if its title contains every core word (seniority and stop words removed) of the requested role or of one plan title variant. "Senior Data Analyst – SQL" matches "Data Analyst"; "BI Analyst" does not. The title rule was the primary check in the first version; it missed unusual titles before anything read them.
- **Same ad from two queries** (same `id`): kept once, not counted as a duplicate.
- **Duplicate:** same normalised title + normalised employer (legal suffixes such as "Pvt Ltd" and "Inc" removed) + first 200 characters of the normalised description. The earliest `created` is kept. The repost rate counts only reposts of on-role postings. Location is left out on purpose: in the US sample, one employer posted the same text in three cities. Same title and employer with different text were treated as separate openings.

## Demand

| Measure | Calculation |
|---|---|
| Matched | Largest Adzuna `count` among queries at the final location. This counts all matches, not records fetched. |
| Analysed | Unique relevant postings after dedupe. Every other insight uses this base. |
| Recency | Share with `created` within 7 days, and the median age in days at generation time. |
| Top employers | Postings per normalised employer, top 5. |
| Repost rate | duplicates / (analysed + duplicates). Reposting suggests roles stay open. |

## Compensation

1. Only advertised salaries are used. `salary_is_predicted == "1"` values are Adzuna's own estimates: they are excluded and the exclusion count is reported. Using them would make the pay figures depend on Adzuna's salary model, which the brief forbids as a core input.
2. Value per posting: the midpoint of min and max, or whichever one is present.
3. Period: below the hourly ceiling for the currency, read as hourly and multiplied by 2,080 hours (40 h × 52 weeks). Below the monthly ceiling, read as monthly and multiplied by 12. Otherwise annual. Ceilings are per currency in `PERIOD_CEILINGS`, e.g. USD below 200 is hourly and below 15,000 is monthly; INR below 150,000 is monthly. Each use is logged as an assumption.
4. Outliers: with 8 or more salaries, values outside Q1 − 1.5·IQR and Q3 + 1.5·IQR are dropped and counted.
5. Range: P25, median and P75 from `statistics.quantiles(values, n=4, method="inclusive")`, which interpolates linearly. Published only with 5 or more salaries. Below that, the brief reports how many postings disclose pay and gives no range.
6. Disclosure share: advertised salaries / analysed postings.
7. Currency: the country's local currency. If the user asked for another currency, the figures are converted only with a rate supplied in `SCOUT_FX_RATES`, and the rate is recorded.

## Skills

1. The LLM proposes skill strings per posting, in batches of 40 run in parallel via `Send`. A failed batch falls back to dictionary matching over the alias table, skipping short ambiguous aliases such as "R" and "Go".
2. **Grounding:** a proposed skill is kept only if its wording, or an alias of its canonical form, appears as a whole phrase in that posting's title or snippet. The number dropped is reported.
3. **Canonicalisation:** exact alias match first ("postgres" becomes PostgreSQL). Otherwise, the longest known alias contained in the phrase ("SQL queries" becomes SQL, "Power BI Development" becomes Power BI). Unknown skills are counted case-insensitively.
4. **Employer name:** a grounded skill that is the employer's own name ("dbt" at "dbt Labs") is dropped and counted. The skill eval found this error.
   **Job title:** a grounded skill whose last word is an occupation noun ("Senior Software Engineer", "Data Analyst") is dropped and counted. The first Software Engineer sample found this error.
5. Each canonical skill counts once per posting.
6. **Recommendation floor:** the brief's "lead the job description with" list takes only skills named by at least 3 distinct employers. Three is the smallest count that isn't one employer's template plus one coincidence. A thinner list is stated, not padded.

Extraction quality is measured in `eval/` (see [LLM_DESIGN.md](LLM_DESIGN.md#skill-extraction-eval)).
5. **Ranking:** distinct employers first, then postings. One employer posting 12 ads with "the Search AI company" in its boilerplate otherwise put "AI" first for Austin software engineers.

## Work mode

Adzuna has no work-mode field or filter, so the requested work mode is used in two limited ways.

1. **Search:** the plan copies `work_mode` from the request. Only `remote` changes the search: the word "remote" is appended to every query's `what` keywords (enforced in code, not left to the model), so Adzuna requires it somewhere in the ad. `onsite`, `hybrid` and `any` are not filtered: onsite is the unstated default in most ads, and requiring "hybrid" would drop hybrid roles whose ads do not use that word.
2. **Remote share:** postings whose title or snippet contains the whole word "remote" or "hybrid", or "work from home" (case-insensitive, `REMOTE_MENTION`), divided by analysed postings. Limits:
   - Snippets stop at 500 characters and work mode is often stated later in the ad, so the share is a lower bound.
   - Negations and other senses still match ("no remote work", "remote sensing"); "remotely" does not.
   - When the search required "remote", the share describes that filtered search, not the market. The insight and the brief facts say so, with the number of postings affected.

## Confidence

| Dimension | High | Medium | Low | Why |
|---|---|---|---|---|
| Demand | analysed ≥ 50 and matched ≥ 100 | analysed ≥ 15 | otherwise | Below about 15 postings, one employer can be most of the sample. |
| Pay | ≥ 30 advertised and ≥ 30% disclose | ≥ 10 advertised | otherwise | Quartiles from fewer than 10 values move a lot when one value changes. Low disclosure means the sample may not be representative. |
| Skill | never | share ≥ 20%, analysed ≥ 30, ≥ 5 employers | otherwise | Snippets are truncated, so shares are lower bounds. Employer spread separates a trend from one employer's template. |
| Outlook | never | demand not Low | demand Low | No candidate-supply data, so the label is a proxy. |
| Remote share | never | demand not Low | demand Low | Same snippet truncation as skills, so the share is a lower bound. |
| Coverage insight | — | — | always, when analysed < 30 after retries | Tells the reader everything else is directional. |

## Hiring outlook

A demand-pressure proxy built from what the job board shows:

- **Competitive:** matched ≥ 200 (in the search window) and ≥ 15 distinct employers among analysed postings. Many employers are hiring for the same profile.
- **Hard to fill:** Competitive conditions, plus a repost rate ≥ 20% or a requested seniority of senior, lead or principal. Reposts suggest vacancies stay open, and senior pools are smaller.
- **Favourable:** otherwise. Demand is moderate relative to the market.

The LLM writes the one-line reason from the signals it is given. The number guard applies to that line too.
