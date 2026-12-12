"""Dependencies injected into nodes with functools.partial, so tests can swap in fakes."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from langchain_core.tools import BaseTool

from scout.llm import LLM


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Deps:
    llm: LLM
    search_tool: BaseTool
    now: Callable[[], datetime] = field(default=utc_now)
