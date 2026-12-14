"""On-role selection: the LLM's per-posting verdict decides what is counted, and
decision 2 (enough postings or broaden) is taken on the on-role count."""

import re

from langchain_core.messages import AIMessage, ToolMessage

from scout import config
from scout.llm import StructuredOutputError
from scout.nodes.analyse import select_relevant_postings
from scout.normalize import dedupe_with_copies, normalize_posting
from scout.routing import route_after_collect, route_after_selection
from scout.schemas import BatchSkills, PostingSkills
from tests.fakes import FakeJobsClient, FakeLLM, assessment, default_responses, search_turn, synthetic_raw_posting
from tests.test_graph import make_graph, run

OFF_ROLE_TITLES = ("Data Entry Operator", "Data Engineer")


def judge_by_title(messages) -> BatchSkills:
    """Fake LLM verdict: off-role only for the titles above, so 'BI Analyst' counts as on-role."""
    out = []
    for posting_id, title in re.findall(r"\[(\S+)\] (.*?) ::", messages[-1].content):
        out.append(PostingSkills(posting_id=posting_id, skills=["SQL"], is_relevant=title not in OFF_ROLE_TITLES))
    return BatchSkills(postings=out)


def posting(i, **kw):
    return normalize_posting(synthetic_raw_posting(i, **kw), "in", "data analyst")


def mixed_raws(on_role: int, off_role: int, unusual: int) -> list[dict]:
    raws = [synthetic_raw_posting(i) for i in range(on_role)]
    raws += [synthetic_raw_posting(100 + i, title=OFF_ROLE_TITLES[i % 2]) for i in range(off_role)]
    raws += [synthetic_raw_posting(200 + i, title="BI Analyst") for i in range(unusual)]
    return raws


# --- Full graph ----------------------------------------------------------------------

def test_llm_verdict_keeps_unusual_titles_and_drops_other_occupations():
    llm = FakeLLM(default_responses(BatchSkills=judge_by_title), tool_turns=[search_turn()])
    jobs = FakeJobsClient(mixed_raws(on_role=30, off_role=6, unusual=4), count=40)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    kept_titles = {p.title for p in result["postings"]}
    assert "BI Analyst" in kept_titles  # the old title rule dropped this one before anything read it
    assert not kept_titles & set(OFF_ROLE_TITLES)
    notes = result["brief"].run_notes
    assert (notes.postings_fetched, notes.postings_off_role, notes.postings_analysed) == (40, 6, 34)
    assert any("judged a different role" in a for a in notes.assumptions)
    assert "6 judged a different role, 34 analysed" in result["brief_markdown"]


def test_decision_two_counts_on_role_postings_and_reads_each_posting_once():
    # 40 fetched but only 20 on-role: below MIN_RELEVANT_POSTINGS, so the run broadens.
    # The broadened search returns the same postings, so no posting is sent to the LLM twice.
    llm = FakeLLM(default_responses(BatchSkills=judge_by_title), tool_turns=lambda msgs: (
        search_turn() if not isinstance(msgs[-1], ToolMessage) else AIMessage(content="done")))
    jobs = FakeJobsClient(mixed_raws(on_role=20, off_role=20, unusual=0), count=40)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    assert result["brief"].run_notes.broaden_attempts == config.MAX_BROADEN_ATTEMPTS
    assert result["brief"].run_notes.insufficient_evidence
    read_ids = [e.posting_id for e in result["skill_extractions"]]
    assert len(read_ids) == len(set(read_ids)) == 40
    assert llm.calls["BatchSkills"] == 1  # one batch of 40, never re-read after broadening


def test_llm_failure_falls_back_to_title_rule_for_relevance():
    llm = FakeLLM(default_responses(BatchSkills=[StructuredOutputError("bad json")]), tool_turns=[search_turn()])
    jobs = FakeJobsClient(mixed_raws(on_role=30, off_role=4, unusual=2), count=36)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    kept_titles = {p.title for p in result["postings"]}
    assert kept_titles == {"Data Analyst"}  # the title rule drops both other occupations and 'BI Analyst'
    assert any("title rule" in a for a in result["brief"].run_notes.assumptions)


# --- Selection node --------------------------------------------------------------------

def test_posting_without_a_verdict_is_decided_by_the_title_rule():
    analyst, entry = posting(1), posting(2, title="Data Entry Operator")
    state = {"fetched_postings": [analyst, entry], "relevance_titles": ["Data Analyst"],
             "skill_extractions": [], "repost_copies": {}}
    out = select_relevant_postings(state)
    assert [p.id for p in out["postings"]] == [analyst.id]
    assert out["postings_off_role"] == 1
    assert any("no relevance verdict" in n for n in out["relevance_notes"])


def test_repost_count_includes_only_reposts_of_on_role_postings():
    # Two copies of one analyst ad, three copies of one data-entry ad (same text, other cities).
    text = {"description": "Same advert text for every copy of this vacancy."}
    raws = [synthetic_raw_posting(i, location=f"City {i}", company="Acme", days_old=i, **text) for i in range(2)]
    raws += [synthetic_raw_posting(10 + i, title="Data Entry Operator", company="Acme", days_old=i, **text)
             for i in range(3)]
    unique, copies = dedupe_with_copies([normalize_posting(r, "in", "x") for r in raws])
    assert len(unique) == 2 and sorted(copies.values()) == [1, 2]

    analyst = next(p for p in unique if p.title == "Data Analyst")
    entry = next(p for p in unique if p.title != "Data Analyst")
    state = {"fetched_postings": unique, "relevance_titles": ["Data Analyst"], "repost_copies": copies,
             "skill_extractions": [PostingSkills(posting_id=analyst.id, skills=[], is_relevant=True),
                                   PostingSkills(posting_id=entry.id, skills=[], is_relevant=False)]}
    assert select_relevant_postings(state)["duplicates_removed"] == 1


# --- Routers ---------------------------------------------------------------------------

def test_collect_router_sends_only_postings_not_read_yet():
    fetched = [posting(i) for i in range(config.SKILL_BATCH_SIZE + 5)]
    read = [PostingSkills(posting_id=p.id, skills=[], is_relevant=True) for p in fetched[:5]]
    state = {"fetched_postings": fetched, "skill_extractions": read, "relevance_titles": ["Data Analyst"],
             "request": assessment().request}
    sends = route_after_collect(state)
    sent_ids = [p.id for s in sends for p in s.arg["postings"]]
    assert len(sends) == 1 and sent_ids == [p.id for p in fetched[5:]]
    assert sends[0].arg["relevance_titles"] == ["Data Analyst"]

    state["skill_extractions"] = read + [PostingSkills(posting_id=p.id, skills=[], is_relevant=True)
                                         for p in fetched[5:]]
    assert route_after_collect(state) == "select_relevant_postings"


def test_selection_router_broadens_only_while_short_and_attempts_remain():
    short = {"postings": [posting(i) for i in range(config.MIN_RELEVANT_POSTINGS - 1)], "broaden_attempts": 0}
    assert route_after_selection(short) == "broaden_search"
    assert route_after_selection({**short, "broaden_attempts": config.MAX_BROADEN_ATTEMPTS}) == "compute_market_stats"
    assert route_after_selection({**short, "search_calls_made": config.MAX_SEARCH_CALLS_PER_RUN}) \
        == "compute_market_stats"
    enough = {"postings": [posting(i) for i in range(config.MIN_RELEVANT_POSTINGS)], "broaden_attempts": 0}
    assert route_after_selection(enough) == "compute_market_stats"


# --- Sample evidence -------------------------------------------------------------------

def test_sample_evidence_lists_every_fetched_posting_with_its_verdict():
    from scripts.run_samples import postings_evidence

    llm = FakeLLM(default_responses(BatchSkills=judge_by_title), tool_turns=[search_turn()])
    jobs = FakeJobsClient(mixed_raws(on_role=30, off_role=4, unusual=0), count=34)
    result, _ = run(make_graph(llm, jobs), "Data Analyst, Bangalore")

    rows = postings_evidence(result)
    assert len(rows) == 34 and sum(r["analysed"] for r in rows) == 30
    off = [r for r in rows if not r["analysed"]]
    assert {r["title"] for r in off} <= set(OFF_ROLE_TITLES) and all(r["llm_on_role"] is False for r in off)
    assert all(r["redirect_url"] and r["llm_skills_raw"] == ["SQL"] for r in rows)
    assert all("description" not in r for r in rows)  # Adzuna's ad text is linked, not republished
