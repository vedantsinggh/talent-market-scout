# Edge cases and failure handling

Each row is a situation the agent meets, what it does, and the offline test that pins the behaviour. `python -m pytest -q` runs them all without network access.

| Situation | Behaviour | Test |
|---|---|---|
| Ambiguous request | Pauses with 1 to 3 questions, resumes on the same thread | `test_ambiguous_request_pauses_and_resumes_on_same_thread` |
| Vague answer | Re-assessed. At most 2 rounds, then proceeds with recorded assumptions | `test_vague_answers_stop_after_max_rounds` |
| Few postings | Broadens twice, then a Low-confidence coverage insight | `test_too_few_postings_broadens_twice_then_reports_insufficient_evidence` |
| Posting with an unusual title for the role ("BI Analyst" for "Data Analyst") | Read by the LLM and counted if judged on-role | `test_llm_verdict_keeps_unusual_titles_and_drops_other_occupations` |
| Search returns other occupations ("Data Entry Operator") | Judged off-role, left out of every count, listed in run notes with example titles | `test_llm_verdict_keeps_unusual_titles_and_drops_other_occupations` |
| Many postings fetched but few on-role | Decision 2 counts on-role postings only, so the run broadens; each posting is read by the LLM once | `test_decision_two_counts_on_role_postings_and_reads_each_posting_once` |
| LLM batch fails, or skips a posting | The title rule decides relevance for those postings, with a note | `test_llm_failure_falls_back_to_title_rule_for_relevance`, `test_posting_without_a_verdict_is_decided_by_the_title_rule` |
| Reposts of off-role ads | Not counted in the repost rate behind the outlook | `test_repost_count_includes_only_reposts_of_on_role_postings` |
| Adzuna down | Brief with 0 postings, errors listed, no salary band | `test_api_down_still_returns_honest_brief` |
| 429 / 503 HTML / timeout | Retried with backoff, then an error string to the model | `tests/test_adzuna_and_tool.py` |
| More than 200 postings | Split into batches of 40, extracted in parallel via `Send` | `test_more_than_200_postings_are_split_into_parallel_batches` |
| Malformed LLM output | Validation error sent back once, then fallback model, then rule-based or dictionary fallback | `tests/test_llm.py`, `test_structured_output_failure_falls_back_without_crashing` |
| LLM invents a number | Retry, then template | `test_invented_number_in_prose_is_replaced_by_template` |
| LLM invents a skill | Dropped by the grounding check | `test_skills_hallucinated_by_model_are_not_counted` |
| LLM returns the employer's name as a skill | Dropped and counted | `test_skill_that_is_the_employers_name_is_dropped` |
| LLM returns a job title as a skill ("Staff Software Engineer") | Dropped and counted, with a run note | `test_job_title_returned_as_skill_is_dropped` |
| Unicode hyphens in ad text ("Full‑Stack") | Folded before matching | `test_grounding_folds_unicode_hyphens` |
| Skill named by only one or two employers | Left out of the JD recommendation, with a note | `test_recommendation_leaves_out_skills_from_too_few_employers` |
| Hourly, monthly or missing pay | Annualised with a logged assumption, or excluded | `tests/test_analysis.py` |
| Model asks for too many searches | Trimmed to budget, noted in run notes | `test_tool_calls_trimmed_to_budget` |
| Unsupported country | Tool refuses without an HTTP call; brief explains | `test_tool_reports_unsupported_country_without_calling_api` |
| Hourly, monthly, annual, predicted and missing pay in one run | Annualised, predicted excluded, numbers pass the guard | `test_mixed_salary_periods_annualise_exclude_predicted_and_pass_the_guard` |
| Adzuna budget short | Plan review warns and offers cached data only | `test_plan_review_flags_short_budget_and_records_cache_only_choice`, `test_ui_shows_budget_and_offers_cache_only_when_short` |
| Process restart mid-run | Paused run resumes from SQLite | `test_paused_run_resumes_after_graph_is_rebuilt_on_same_file`, `test_thread_flag_resumes_paused_run_after_restart` |
| Request assessment fails | Rule-based parse asks for the location; never guesses a country or searches | `test_assessment_failure_asks_for_location_instead_of_guessing_a_country` |
| Search plan fails | Rule-based plan with the requested title; run finishes | `test_plan_failure_falls_back_to_the_requested_title_and_still_finishes` |
| Search model fails after some searches | Results already fetched are kept | `test_search_model_failure_mid_attempt_keeps_results_already_fetched` |
| Model calls the tool with invalid arguments | `ToolNode` returns the error; it is listed in run notes | `test_tool_call_with_invalid_arguments_is_reported_not_fatal` |
| Answers as a dict, a short list or one free-text reply | Mapped onto the questions; missing answers recorded as "(no answer)" | `test_answers_in_any_shape_map_onto_the_questions` |
| Invalid plan edit (e.g. 0-day window) | Rejected by `SearchPlan` validation; original plan kept and rejection recorded | `test_invalid_plan_edit_is_rejected_and_the_original_plan_kept` |
| Network error, or HTTP 200 with a non-JSON body | Retried, or reported as an Adzuna error | `test_network_error_is_retried`, `test_http_200_with_non_json_body_is_an_error_not_a_crash` |
| Salaries in two currencies, zero salaries, malformed FX settings | Minority currency dropped and reported; zero ignored; bad FX entries skipped | `tests/test_failure_paths.py` |
