"""Deterministic analysis: expected values are computed by hand in each test."""

from scout import analysis, config
from scout.guard import untraced_numbers
from scout.normalize import dedupe, is_relevant, normalize_posting
from scout.schemas import PostingSkills
from scout.skills import canonicalize, check_skill, dictionary_skills, is_grounded
from tests.fakes import NOW, synthetic_raw_posting


def posting(i, **kw):
    return normalize_posting(synthetic_raw_posting(i, **kw), "in", "data analyst")


# --- normalisation -----------------------------------------------------------

def test_missing_salary_keys_become_none_and_predicted_flag_parsed():
    p = posting(1)
    assert p.salary_min is None and p.salary_max is None
    assert posting(2, salary=(10, 20), predicted=True).salary_is_predicted is True
    assert p.currency == "INR"


def test_record_without_title_is_dropped():
    raw = synthetic_raw_posting(1)
    del raw["title"]
    assert normalize_posting(raw, "in", "x") is None


# --- relevance and dedupe ------------------------------------------------------

def test_relevance_requires_all_core_words_of_a_reference_title():
    refs = ["Data Analyst"]
    assert is_relevant("Senior Data Analyst - SQL", refs)
    assert not is_relevant("Data Engineer", refs)
    assert not is_relevant("Data Entry Operator", refs)


def test_dedupe_merges_same_ad_across_locations_and_keeps_distinct_openings():
    text = "Build dashboards in Power BI and SQL for finance."
    a = posting(1, company="Acme Pvt Ltd", days_old=3, location="Pune", description=text)
    b = posting(2, company="ACME Private Limited", days_old=10, location="Mumbai", description=text)
    c = posting(3, company="Acme Pvt Ltd", description="Different team: marketing analytics with Python.")
    unique, removed = dedupe([a, b, c])
    assert removed == 1
    assert {p.id for p in unique} == {"syn-2", "syn-3"}  # syn-2 is the older copy


# --- compensation --------------------------------------------------------------

def test_predicted_salaries_excluded_and_counted():
    ps = [posting(1, salary=(1_000_000, 1_200_000)), posting(2, salary=(900_000, 900_000), predicted=True), posting(3)]
    salaries, predicted = analysis.normalize_salaries(ps)
    assert predicted == 1
    assert [s.annual_value for s in salaries] == [1_100_000]


def test_period_inference_annualises_hourly_and_monthly():
    assert analysis.infer_annual(50, "USD") == (50 * config.HOURS_PER_YEAR, "hourly")
    assert analysis.infer_annual(60_000, "INR") == (720_000, "monthly")
    assert analysis.infer_annual(1_500_000, "INR") == (1_500_000, "annual")


def test_quartiles_match_hand_calculation():
    # midpoints 10..90 lakh in steps of 10 lakh (9 values); inclusive quartiles: 30, 50, 70 lakh
    ps = [posting(i, salary=(v, v)) for i, v in enumerate(range(1_000_000, 10_000_000, 1_000_000))]
    stats, _ = analysis.compute_compensation(ps, None, {})
    assert (stats.p25, stats.median, stats.p75) == (3_000_000, 5_000_000, 7_000_000)
    assert stats.advertised_count == 9 and stats.disclosure_share == 1.0


def test_outlier_removed_with_tukey_fence():
    values = [1_000_000, 1_050_000, 1_100_000, 1_150_000, 1_200_000, 1_250_000, 1_300_000, 1_350_000, 50_000_000]
    ps = [posting(i, salary=(v, v)) for i, v in enumerate(values)]
    stats, _ = analysis.compute_compensation(ps, None, {})
    assert stats.outliers_removed == 1 and stats.advertised_count == 8


def test_too_few_salaries_gives_no_range():
    ps = [posting(i, salary=(1_000_000, 1_000_000)) for i in range(3)] + [posting(9)]
    stats, _ = analysis.compute_compensation(ps, None, {})
    assert stats.median is None and stats.disclosure_share == 0.75


def test_currency_conversion_only_with_configured_rate():
    ps = [posting(i, salary=(1_000_000, 1_000_000)) for i in range(5)]
    stats, notes = analysis.compute_compensation(ps, "USD", {})
    assert stats.currency == "INR" and any("no INR->USD rate" in n for n in notes)
    stats, _ = analysis.compute_compensation(ps, "USD", {("INR", "USD"): 0.01})
    assert stats.currency == "USD" and stats.median == 10_000


# --- skills --------------------------------------------------------------------

def test_aliases_merge_and_grounding_rejects_invented_skills():
    assert canonicalize("postgres") == canonicalize("PostgreSQL") == "PostgreSQL"
    assert canonicalize("Python3") == "Python"
    assert is_grounded("Postgres", "Experience with PostgreSQL required")
    assert not is_grounded("Kubernetes", "SQL and Excel")
    assert not is_grounded("SQL", "MySQL only")  # no substring false positive


def test_skill_counted_once_per_posting():
    p = posting(1, description="SQL, sql, Postgres and PostgreSQL")
    extraction = PostingSkills(posting_id=p.id, skills=["SQL", "sql", "Postgres", "PostgreSQL", "Kubernetes"],
                               is_relevant=True)
    stats = analysis.compute_skills([p], [extraction], fallback_batches=0)
    counts = {s.skill: s.postings for s in stats.top}
    assert counts == {"SQL": 1, "PostgreSQL": 1}
    assert stats.ungrounded_dropped == 1


def test_dictionary_fallback_skips_ambiguous_short_aliases():
    assert dictionary_skills("Go to the office; R&D team uses Python") == {"Python"}


# --- work mode -------------------------------------------------------------------

def test_remote_detector_matches_whole_words_case_insensitively():
    assert analysis.mentions_remote("Fully REMOTE role")
    assert analysis.mentions_remote("Hybrid: 3 days in office")
    assert analysis.mentions_remote("Work from home allowed")
    assert analysis.mentions_remote("work-from-home Fridays")
    assert analysis.mentions_remote("Remote-sensing analyst")  # known false positive, see docs/ANALYSIS.md
    assert not analysis.mentions_remote("Works remotely with clients")
    assert not analysis.mentions_remote("Hybridization lab; office based")


def test_remote_share_insight_counts_title_or_snippet_with_evidence():
    ps = [posting(1, title="Remote Data Analyst"), posting(2, description="Hybrid role, SQL needed."),
          posting(3), posting(4)]
    remote = analysis.compute_remote(ps)
    assert (remote.mentions, remote.share, remote.evidence_posting_ids) == (2, 0.5, ["syn-1", "syn-2"])
    assert remote.searched_with_remote_keyword == 0  # posting() searched "data analyst"

    d = analysis.compute_demand(ps, 4, 0, NOW)
    c, _ = analysis.compute_compensation(ps, None, {})
    s = analysis.compute_skills(ps, [], fallback_batches=0)
    insight = next(i for i in analysis.build_insights(ps, d, c, s, remote, "Data Analyst", "Bangalore", 30,
                                                      True, 0) if i.id == "remote_share")
    assert insight.finding.startswith("2 of 4 postings (50%) mention remote")
    assert insight.supporting_postings == 2 and insight.evidence_posting_ids == ["syn-1", "syn-2"]
    assert insight.confidence == "Low"  # demand confidence is Low with 4 postings
    assert len(insight.assumptions) == 1  # snippet caveat only; no remote keyword in the searches


def test_remote_share_flags_postings_found_by_remote_keyword_search():
    ps = [normalize_posting(synthetic_raw_posting(i), "in", "Data Analyst remote") for i in range(30)]
    remote = analysis.compute_remote(ps)
    d = analysis.compute_demand(ps, 30, 0, NOW)
    c, _ = analysis.compute_compensation(ps, None, {})
    s = analysis.compute_skills(ps, [], fallback_batches=0)
    insight = next(i for i in analysis.build_insights(ps, d, c, s, remote, "Data Analyst", "Bangalore", 30,
                                                      False, 0) if i.id == "remote_share")
    assert remote.searched_with_remote_keyword == 30
    assert insight.confidence == "Medium"  # demand Medium; capped below High like skills
    assert any("filtered search" in a for a in insight.assumptions)


# --- confidence and outlook -------------------------------------------------------

def demand(analysed, matched, employers=20, dups=0):
    ps = [posting(i, company=f"Co {i % employers}") for i in range(analysed)]
    return analysis.compute_demand(ps, matched, dups, NOW)


def test_demand_confidence_thresholds():
    assert analysis.demand_confidence(demand(60, 300)) == "High"
    assert analysis.demand_confidence(demand(60, 80)) == "Medium"
    assert analysis.demand_confidence(demand(10, 300)) == "Low"


def test_outlook_rules():
    assert analysis.decide_outlook(demand(60, 300), "any")[0] == "Competitive"
    assert analysis.decide_outlook(demand(60, 300), "senior")[0] == "Hard to fill"
    assert analysis.decide_outlook(demand(60, 300, dups=20), "any")[0] == "Hard to fill"
    assert analysis.decide_outlook(demand(60, 150), "any")[0] == "Favourable"
    assert analysis.outlook_confidence(demand(60, 300)) == "Medium"  # never High


# --- number guard -------------------------------------------------------------

def test_guard_flags_numbers_not_in_facts():
    facts = "Advertised annual pay: median 1,200,000 INR from 14 postings (28%)."
    assert untraced_numbers("Median pay is 1,200,000 INR across 14 postings.", facts) == []
    assert untraced_numbers("Median pay is about 12 lakh, 30% disclose.", facts) == [12.0, 30.0]


def test_containment_canonicalisation_and_case_folding():
    assert canonicalize("SQL queries") == "SQL"
    assert canonicalize("Power BI Development") == "Power BI"
    assert canonicalize("Artificial Intelligence") == "AI"
    assert canonicalize("Microsoft SQL Server") == "Microsoft SQL Server"
    p1 = posting(1, description="Strong reporting skills")
    p2 = posting(2, description="Reporting for leadership")
    ex = [PostingSkills(posting_id=p1.id, skills=["reporting"], is_relevant=True),
          PostingSkills(posting_id=p2.id, skills=["Reporting"], is_relevant=True)]
    stats = analysis.compute_skills([p1, p2], ex, fallback_batches=0)
    assert [(s.skill, s.postings) for s in stats.top] == [("reporting", 2)]


def test_skills_ranked_by_employer_spread_not_one_employers_boilerplate():
    boiler = [posting(i, company="Elastic", description=f"Elastic, the Search AI company. Ref {i}") for i in range(6)]
    spread = [posting(10 + i, company=f"Co {i}", description="SQL needed") for i in range(3)]
    ex = [PostingSkills(posting_id=p.id, skills=["AI"], is_relevant=True) for p in boiler] + \
         [PostingSkills(posting_id=p.id, skills=["SQL"], is_relevant=True) for p in spread]
    stats = analysis.compute_skills(boiler + spread, ex, fallback_batches=0)
    assert [s.skill for s in stats.top] == ["SQL", "AI"]
    assert stats.top[1].employers == 1


def test_grounding_folds_unicode_hyphens():
    # Real Adzuna title: 'Full\u2011Stack Software Developer' with a non-breaking hyphen
    assert is_grounded("Full-Stack", "Full\u2011Stack Software Developer")
    assert is_grounded("Full\u2011Stack", "Full-Stack engineer")


def test_skill_that_is_the_employers_name_is_dropped():
    assert check_skill("dbt", "Staff Software Engineer", "dbt Labs builds dbt.", "dbt Labs") == ("employer_name", "dbt")
    assert check_skill("dbt", "Analytics Engineer", "Models in dbt.", "Acme") == ("kept", "dbt")
    p = posting(1, company="dbt Labs", description="dbt Labs and Fivetran. Python required.")
    stats = analysis.compute_skills([p], [PostingSkills(posting_id=p.id, skills=["dbt", "Python"], is_relevant=True)],
                                    fallback_batches=0)
    assert [s.skill for s in stats.top] == ["Python"]
    assert stats.employer_name_dropped == 1


def test_job_title_returned_as_skill_is_dropped():
    title = "Senior Software Engineer, Backend"
    text = "Staff Software Engineer working in C++ and Backend services."
    assert check_skill("Senior Software Engineer", title, text, "Acme") == ("job_title", "Senior Software Engineer")
    assert check_skill("Staff Software Engineer", title, text, "Acme")[0] == "job_title"
    assert check_skill("Backend", title, text, "Acme") == ("kept", "Backend")
    assert check_skill("C++", title, text, "Acme")[0] == "kept"
    p = posting(1, title=title, description=text)
    extraction = PostingSkills(posting_id=p.id, skills=["Senior Software Engineer", "C++"], is_relevant=True)
    stats = analysis.compute_skills([p], [extraction], fallback_batches=0)
    assert [s.skill for s in stats.top] == ["C++"]
    assert stats.job_title_dropped == 1


def test_data_analytics_is_a_skill_not_a_title():
    assert check_skill("Data Analytics", "Data Analyst", "Data Analytics and SQL.", "Acme")[0] == "kept"
    assert check_skill("Data Analyst", "Data Analyst", "Data Analytics and SQL.", "Acme")[0] == "job_title"
