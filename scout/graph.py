"""Graph assembly. Read this file to see every node, edge and routing decision."""

import inspect
from functools import partial

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from scout import schemas
from scout.nodes.analyse import compute_market_stats_node, extract_skills_batch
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
)
from scout.state import ScoutState


def make_checkpointer() -> InMemorySaver:
    """In-memory checkpointer with our Pydantic state types explicitly allowed.

    LangGraph warns (and will later refuse) when a checkpoint contains classes it
    was not told about, so the allowlist names each schema class.
    """
    allowed = [("scout.schemas", name) for name, obj in inspect.getmembers(schemas, inspect.isclass)
               if issubclass(obj, BaseModel) and obj.__module__ == "scout.schemas"]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(deps: Deps, checkpointer=None, store: BaseStore | None = None):
    g = StateGraph(ScoutState)

    g.add_node("load_preferences", load_preferences)
    g.add_node("assess_request", partial(assess_request, deps=deps))
    g.add_node("ask_clarification", ask_clarification)
    g.add_node("plan_search", partial(plan_search, deps=deps))
    g.add_node("review_plan", review_plan)
    g.add_node("call_search_model", partial(call_search_model, deps=deps))
    g.add_node("run_search_tools", ToolNode([deps.search_tool], handle_tool_errors=True))
    g.add_node("collect_postings", collect_postings)
    g.add_node("broaden_search", broaden_search)
    g.add_node("extract_skills_batch", partial(extract_skills_batch, deps=deps))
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
    # Decision 2: enough postings, or broaden and fetch again (fan-out via Send when enough)
    g.add_conditional_edges("collect_postings", route_after_collect,
                            ["broaden_search", "extract_skills_batch", "compute_market_stats"])
    g.add_edge("broaden_search", "call_search_model")
    g.add_edge("extract_skills_batch", "compute_market_stats")
    g.add_edge("compute_market_stats", "write_brief")
    g.add_edge("write_brief", "save_preferences")
    g.add_edge("save_preferences", END)

    return g.compile(checkpointer=checkpointer or make_checkpointer(), store=store or InMemoryStore())


def build_default_graph(checkpointer=None, store=None):
    """Production wiring: Gemini + live Adzuna client."""
    import os

    from scout.adzuna import AdzunaClient
    from scout.llm import build_gemini_llm
    from scout.tools import make_search_tool

    client = AdzunaClient(os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", ""))
    deps = Deps(llm=build_gemini_llm(), search_tool=make_search_tool(client))
    return build_graph(deps, checkpointer=checkpointer, store=store)
