"""Graph assembly. Read this file to see every node, edge and routing decision."""

import inspect
import sqlite3
from functools import partial
from pathlib import Path
from typing import Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel

from scout import config, schemas
from scout.nodes.analyse import compute_market_stats_node, extract_skills_batch, select_relevant_postings
from scout.nodes.brief import write_brief
from scout.nodes.deps import Deps
from scout.nodes.intake import ask_clarification, assess_request, plan_search, review_plan
from scout.nodes.memory import load_preferences, save_preferences
from scout.nodes.search import broaden_search, call_search_model, collect_postings
from scout.routing import (
    route_after_assessment,
    route_after_collect,
    route_after_plan,
    route_after_search_model,
    route_after_selection,
)
from scout.state import ScoutState


def db_path_from_config() -> Path | None:
    """SCOUT_DB_PATH as a path (relative to the project root), or None for in-memory."""
    if not config.SCOUT_DB_PATH:
        return None
    path = Path(config.SCOUT_DB_PATH)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def make_checkpointer(db_path: Path | None = None) -> InMemorySaver | SqliteSaver:
    """Checkpointer with our Pydantic state types explicitly allowed: in memory, or SQLite at db_path.

    LangGraph warns (and will later refuse) when a checkpoint contains classes it
    was not told about, so the allowlist names each schema class.
    """
    allowed = [("scout.schemas", name) for name, obj in inspect.getmembers(schemas, inspect.isclass)
               if issubclass(obj, BaseModel) and obj.__module__ == "scout.schemas"]
    serde = JsonPlusSerializer(allowed_msgpack_modules=allowed)
    if db_path is None:
        return InMemorySaver(serde=serde)
    saver = SqliteSaver(_connect(db_path), serde=serde)
    saver.setup()
    return saver


def make_store(db_path: Path | None = None) -> BaseStore:
    if db_path is None:
        return InMemoryStore()
    store = SqliteStore(_connect(db_path, isolation_level=None))  # autocommit, as SqliteStore expects
    store.setup()
    return store


def _connect(db_path: Path, **kwargs) -> sqlite3.Connection:
    # check_same_thread=False: Streamlit reruns on other threads; both classes lock internally.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path, check_same_thread=False, **kwargs)


def build_graph(deps: Deps, checkpointer=None, store: BaseStore | None = None,
                live_calls_left: Callable[[], int] | None = None):
    g = StateGraph(ScoutState)

    g.add_node("load_preferences", load_preferences)
    g.add_node("assess_request", partial(assess_request, deps=deps))
    g.add_node("ask_clarification", ask_clarification)
    g.add_node("plan_search", partial(plan_search, deps=deps))
    g.add_node("review_plan", partial(review_plan, live_calls_left=live_calls_left))
    g.add_node("call_search_model", partial(call_search_model, deps=deps))
    g.add_node("run_search_tools", ToolNode([deps.search_tool], handle_tool_errors=True))
    g.add_node("collect_postings", collect_postings)
    g.add_node("broaden_search", broaden_search)
    g.add_node("extract_skills_batch", partial(extract_skills_batch, deps=deps))
    g.add_node("select_relevant_postings", select_relevant_postings)
    g.add_node("compute_market_stats", partial(compute_market_stats_node, deps=deps))
    g.add_node("write_brief", partial(write_brief, deps=deps))
    g.add_node("save_preferences", save_preferences)

    g.add_edge(START, "load_preferences")
    g.add_edge("load_preferences", "assess_request")
    # Decision 1: clarify or skip
    g.add_conditional_edges("assess_request", route_after_assessment, ["ask_clarification", "plan_search"])
    g.add_edge("ask_clarification", "assess_request")  # re-assess with the answers
    # Optional second pause before any API call
    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "call_search_model"])
    g.add_edge("review_plan", "call_search_model")
    # Tool-calling loop: the model asks, the tool node executes, the model sees results
    g.add_conditional_edges("call_search_model", route_after_search_model, ["run_search_tools", "collect_postings"])
    g.add_edge("run_search_tools", "call_search_model")
    # Read new postings in parallel batches (Send): skills plus an on-role verdict per posting
    g.add_conditional_edges("collect_postings", route_after_collect,
                            ["extract_skills_batch", "select_relevant_postings"])
    g.add_edge("extract_skills_batch", "select_relevant_postings")
    # Decision 2: enough on-role postings, or broaden and fetch again
    g.add_conditional_edges("select_relevant_postings", route_after_selection,
                            ["broaden_search", "compute_market_stats"])
    g.add_edge("broaden_search", "call_search_model")
    g.add_edge("compute_market_stats", "write_brief")
    g.add_edge("write_brief", "save_preferences")
    g.add_edge("save_preferences", END)

    return g.compile(checkpointer=checkpointer or make_checkpointer(), store=store or InMemoryStore())


def build_default_graph(checkpointer=None, store=None, cache_only: bool = False):
    """Production wiring: Gemini + Adzuna client. Persistence follows SCOUT_DB_PATH unless passed in.

    cache_only=True builds a client that serves cached responses and never calls Adzuna live.
    """
    import os

    from scout.adzuna import AdzunaClient
    from scout.llm import build_gemini_llm
    from scout.tools import make_search_tool

    client = AdzunaClient(os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", ""), cache_only=cache_only)
    deps = Deps(llm=build_gemini_llm(), search_tool=make_search_tool(client))
    db_path = db_path_from_config()
    return build_graph(deps, checkpointer=checkpointer or make_checkpointer(db_path),
                       store=store or make_store(db_path), live_calls_left=client.live_calls_left)
