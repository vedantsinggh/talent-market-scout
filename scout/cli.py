"""Command-line runner. Same graph as the web UI; interrupts are answered with input().

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --approve-plan --save samples/engineer_texas
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_default_graph


def ask_clarifications(payload: dict) -> list[str]:
    print(f"\nThe agent needs clarification (round {payload['round']}):")
    answers = []
    for i, q in enumerate(payload["questions"], start=1):
        options = f"  [{' / '.join(q['options'])}]" if q.get("options") else ""
        answers.append(input(f"  {i}. {q['question']}{options}\n     > "))
    return answers


def review_plan(payload: dict) -> dict:
    print("\nProposed search plan:")
    print(json.dumps(payload["plan"], indent=2))
    choice = input("Approve? [Y/n, or paste JSON with fields to change] > ").strip()
    if not choice or choice.lower() in {"y", "yes"}:
        return {"action": "approve"}
    try:
        return {"action": "edit", "plan": json.loads(choice)}
    except json.JSONDecodeError:
        print("Not valid JSON; approving the original plan.")
        return {"action": "approve"}


def run(request: str, approve_plan: bool, user_id: str, save_dir: Path | None) -> dict:
    graph = build_default_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    transcript: list[dict] = []
    next_input = {"raw_request": request, "user_id": user_id, "require_plan_approval": approve_plan}

    while True:
        for update in graph.stream(next_input, config, stream_mode="updates"):
            for node in update:
                if node != "__interrupt__":
                    print(f"  done: {node}")
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            break
        payload = snapshot.interrupts[0].value
        if payload["type"] == "clarification":
            answer = ask_clarifications(payload)
        else:
            answer = review_plan(payload)
        transcript.append({"pause": payload, "resume": answer})
        next_input = Command(resume=answer)

    state = snapshot.values
    print("\n" + state["brief_markdown"])
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "brief.json").write_text(state["brief"].model_dump_json(indent=2))
        (save_dir / "brief.md").write_text(state["brief_markdown"])
        (save_dir / "interaction.json").write_text(json.dumps(
            {"request": request, "thread_id": config["configurable"]["thread_id"], "pauses": transcript},
            indent=2, default=str))
        print(f"Saved to {save_dir}/")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--approve-plan", action="store_true", help="pause to approve or edit the search plan")
    parser.add_argument("--user", default="cli-user", help="user id for remembered preferences")
    parser.add_argument("--save", type=Path, help="directory for brief.json, brief.md and interaction.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    run(args.request, args.approve_plan, args.user, args.save)


if __name__ == "__main__":
    main()
