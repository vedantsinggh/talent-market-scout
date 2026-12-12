"""Regenerate the two runs in samples/ with live Gemini + Adzuna calls.

Clarifying questions are answered from a fixed table keyed by question topic, so
the ambiguous run is reproducible without typing. Each pause and answer is saved.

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
    print(f"{request!r}: {len(pauses)} pause(s), {state['brief'].run_notes.postings_analysed} postings -> {out}")


if __name__ == "__main__":
    run("Data Analyst, Bangalore", "clear_data_analyst_bangalore")
    run("Engineer, Texas", "ambiguous_engineer_texas")
