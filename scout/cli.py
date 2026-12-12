"""Command-line runner. Same graph as the web UI; interrupts are answered with input().

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --approve-plan --save samples/engineer_texas
    SCOUT_DB_PATH=.cache/scout.sqlite python -m scout.cli --thread <id>   # resume after a restart
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from langgraph.types import Command

from scout import config
from scout.adzuna import live_calls_left
from scout.graph import build_default_graph, db_path_from_config, make_checkpointer, make_store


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
    left = payload.get("live_calls_left")
    if left is not None:
        print(f"Adzuna live calls left: {left} (this run may make up to {payload['max_search_calls']} searches)")
    if payload.get("budget_short"):
        print("Warning: not enough live calls left for a full run. Type 'c' to use cached data only.")
    choice = input("Approve? [Y/n/c = cache only, or paste JSON with fields to change] > ").strip()
    if choice.lower() == "c":
        return {"action": "approve", "cache_only": True}
    if not choice or choice.lower() in {"y", "yes"}:
        return {"action": "approve"}
    try:
        return {"action": "edit", "plan": json.loads(choice)}
    except json.JSONDecodeError:
        print("Not valid JSON; approving the original plan.")
        return {"action": "approve"}


def run(request: str | None, approve_plan: bool, user_id: str, save_dir: Path | None,
        thread: str | None = None, cache_only: bool = False) -> dict:
    db_path = db_path_from_config()
    checkpointer, store = make_checkpointer(db_path), make_store(db_path)
    graph = build_default_graph(checkpointer, store, cache_only=cache_only)
    print(f"Adzuna live calls left: {live_calls_left()} of {config.ADZUNA_LIVE_CALL_LIMIT}"
          + (" (cache-only: none will be used)" if cache_only else ""))
    thread_id = thread or str(uuid.uuid4())
    config_ = {"configurable": {"thread_id": thread_id}}
    print(f"Thread {thread_id}" + (f" (resume with --thread {thread_id})" if db_path
                                   else " (in memory: set SCOUT_DB_PATH to resume after exit)"))
    transcript: list[dict] = []
    stream_first = True

    if thread:
        snapshot = graph.get_state(config_)
        if not snapshot.values:
            raise SystemExit(f"No saved run for thread {thread} in {db_path or 'memory (SCOUT_DB_PATH is not set)'}")
        request = snapshot.values["raw_request"]
        # A pending pause is answered below; a run stopped mid-way continues from its last checkpoint
        # (input None); a finished run is only printed.
        next_input, stream_first = None, bool(snapshot.next) and not snapshot.interrupts
    else:
        next_input = {"raw_request": request, "user_id": user_id, "require_plan_approval": approve_plan}

    while True:
        if stream_first:
            for update in graph.stream(next_input, config_, stream_mode="updates"):
                for node in update:
                    if node != "__interrupt__":
                        print(f"  done: {node}")
        stream_first = True
        snapshot = graph.get_state(config_)
        if not snapshot.interrupts:
            break
        payload = snapshot.interrupts[0].value
        if payload["type"] == "clarification":
            answer = ask_clarifications(payload)
        else:
            answer = review_plan(payload)
            if answer.get("cache_only") and not cache_only:
                cache_only = True
                graph = build_default_graph(checkpointer, store, cache_only=True)  # same thread, same saver
        transcript.append({"pause": payload, "resume": answer})
        next_input = Command(resume=answer)

    state = snapshot.values
    print("\n" + state["brief_markdown"])
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "brief.json").write_text(state["brief"].model_dump_json(indent=2))
        (save_dir / "brief.md").write_text(state["brief_markdown"])
        (save_dir / "interaction.json").write_text(json.dumps(
            {"request": request, "thread_id": thread_id, "pauses": transcript},
            indent=2, default=str))
        print(f"Saved to {save_dir}/")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--approve-plan", action="store_true", help="pause to approve or edit the search plan")
    parser.add_argument("--user", default="cli-user", help="user id for remembered preferences")
    parser.add_argument("--save", type=Path, help="directory for brief.json, brief.md and interaction.json")
    parser.add_argument("--thread", help="resume this thread id (needs SCOUT_DB_PATH to survive a restart)")
    parser.add_argument("--cache-only", action="store_true", help="serve cached Adzuna responses only; no live calls")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if not args.request and not args.thread:
        parser.error("give a request, or --thread to resume a saved run")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    run(args.request, args.approve_plan, args.user, args.save, args.thread, args.cache_only)


if __name__ == "__main__":
    main()
