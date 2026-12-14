"""Regenerate the two runs in samples/ with live Gemini + Adzuna calls.

Clarifying questions are answered from a fixed table keyed by question topic, so
the ambiguous run is reproducible without typing. Each pause and answer is saved,
and postings.json holds every fetched posting with the LLM's on-role verdict and
skills, so each number in the brief can be traced to the postings behind it.

    python -m scripts.run_samples
"""

import json
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_default_graph

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
ANSWERS_BY_TOPIC = {
    "role": "Software engineer",
    "location": "Austin",
    "seniority": "Mid-level",
    "work_mode": "Any",
    "currency": "USD",
    "other": "No preference",
}


def run(request: str, folder: str) -> None:
    graph = build_default_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    pauses = []
    graph_input = {"raw_request": request, "user_id": "samples", "require_plan_approval": False}
    while True:
        graph.invoke(graph_input, config)
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            break
        payload = snapshot.interrupts[0].value
        answers = [ANSWERS_BY_TOPIC.get(q["topic"], "No preference") for q in payload["questions"]]
        pauses.append({"questions": payload["questions"], "answers": answers})
        graph_input = Command(resume=answers)

    out = SAMPLES / folder
    out.mkdir(parents=True, exist_ok=True)
    state = snapshot.values
    (out / "brief.json").write_text(state["brief"].model_dump_json(indent=2))
    (out / "brief.md").write_text(state["brief_markdown"])
    (out / "questions.json").write_text(json.dumps({"request": request, "pauses": pauses}, indent=2))
    (out / "postings.json").write_text(json.dumps(postings_evidence(state), indent=2, ensure_ascii=False) + "\n")
    print(f"{request!r}: {len(pauses)} pause(s), {state['brief'].run_notes.postings_analysed} postings -> {out}")


def postings_evidence(state: dict) -> list[dict]:
    """Every fetched posting, with whether it was analysed and what the LLM read from it.

    The ad snippet is left out: Adzuna's terms cover research use, not republishing
    their ad text, so each row links to the ad (redirect_url) instead. Raw skills are
    the LLM's output before grounding; the brief counts only those whose wording
    appears in the posting text.
    """
    read = {e.posting_id: e for e in state.get("skill_extractions", [])}
    analysed = {p.id for p in state.get("postings", [])}
    rows = []
    for posting in state.get("fetched_postings", []):
        extraction = read.get(posting.id)
        rows.append({
            **posting.model_dump(mode="json", exclude={"description"}),
            "analysed": posting.id in analysed,
            "llm_on_role": extraction.is_relevant if extraction else None,
            "llm_skills_raw": extraction.skills if extraction else [],
        })
    return rows


if __name__ == "__main__":
    run("Data Analyst, Bangalore", "clear_data_analyst_bangalore")
    run("Engineer, Texas", "ambiguous_engineer_texas")
