"""Eval scoring maths and the employer floor on skill recommendations. No API calls."""

from types import SimpleNamespace

from scout import config
from scout.nodes.brief import _recommendable_skills, _recommendation_notes
from scout.schemas import SkillCount
from scripts.eval_skills import score


def test_eval_score_counts_aliases_once_and_misses_as_false_negatives():
    postings = [{"id": "1", "gold": [["PostgreSQL", "Postgres"], ["SQL"]]},
                {"id": "2", "gold": []}]
    result = score(postings, {"1": ["Postgres", "PostgreSQL", "Kubernetes"], "2": ["AI"]})
    # Postgres and PostgreSQL canonicalise to one skill: one true positive, not two
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    assert result["precision"] == round(1 / 3, 3) and result["recall"] == 0.5


def _stats(employers_per_skill: list[int]):
    top = [SkillCount(skill=f"S{i}", postings=n, employers=n, share=n / 50, evidence_posting_ids=[])
           for i, n in enumerate(employers_per_skill)]
    return SimpleNamespace(skills=SimpleNamespace(top=top, postings_with_skills=20),
                           demand=SimpleNamespace(analysed=50), salary_band=None,
                           compensation=SimpleNamespace(advertised_count=0))


def test_recommendation_leaves_out_skills_from_too_few_employers():
    floor = config.RECOMMEND_SKILL_MIN_EMPLOYERS
    stats = _stats([floor + 2, floor, floor - 1, 1])
    assert [s.skill for s in _recommendable_skills(stats)] == ["S0", "S1"]
    notes = _recommendation_notes(stats)
    assert any("Only 2 skills are named by" in n for n in notes)
    assert any("20 of 50 postings name any skill" in n for n in notes)


def test_no_skill_recommendation_when_no_skill_is_widespread():
    stats = _stats([1, 1])
    assert _recommendable_skills(stats) == []
    assert any(n.startswith("No skill recommendation") for n in _recommendation_notes(stats))
