"""Long-term memory through the LangGraph Store: remembers the user's currency across runs.

The checkpointer remembers one thread (one run). The Store is keyed by user_id,
so it survives across threads.
"""

from langgraph.runtime import Runtime

from scout.schemas import UserPreferences
from scout.state import ScoutState

PREFERENCES_KEY = "default"


def _namespace(state: ScoutState) -> tuple[str, str]:
    return ("preferences", state.get("user_id") or "anonymous")


def load_preferences(state: ScoutState, runtime: Runtime) -> dict:
    if runtime.store is None:
        return {"preferences": UserPreferences()}
    item = runtime.store.get(_namespace(state), PREFERENCES_KEY)
    return {"preferences": UserPreferences(**item.value) if item else UserPreferences()}


def save_preferences(state: ScoutState, runtime: Runtime) -> dict:
    """Only a currency the user stated explicitly is saved, never one inferred from memory."""
    request = state.get("request")
    if runtime.store is not None and request and request.currency and state.get("currency_source") == "user":
        runtime.store.put(_namespace(state), PREFERENCES_KEY, {"currency": request.currency})
    return {}
