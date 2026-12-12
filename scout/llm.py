"""LLM access: structured output with validation retries and a fallback model.

Nodes depend on two methods, structured() and invoke_with_tools(), so tests can pass a
scripted fake instead of Gemini. Both return an LLMCall record per invocation; on total
failure the raised LLMError carries them. Nodes put the records in state, so no mutable
state is shared between parallel branches.
"""

import logging
import time
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from scout import config
from scout.schemas import LLMCall

log = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(RuntimeError):
    """Every model failed. calls holds the LLMCall record of each failed invocation."""

    def __init__(self, message: str, calls: list[LLMCall] | None = None):
        super().__init__(message)
        self.calls = calls or []


class StructuredOutputError(LLMError):
    """Every model and retry failed to return output matching the schema."""


def _call_record(purpose: str, model: str, is_fallback: bool, attempt: int, ok: bool,
                 started: float, message: BaseMessage | None) -> LLMCall:
    usage = getattr(message, "usage_metadata", None) or {}
    return LLMCall(purpose=purpose, model=model, ok=ok, is_fallback=is_fallback, attempt=attempt,
                   input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                   seconds=round(time.monotonic() - started, 3))


class LLM:
    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel | None = None,
                 primary_name: str = "primary", fallback_name: str = "fallback"):
        self._candidates = [(primary_name, primary)]
        if fallback is not None:
            self._candidates.append((fallback_name, fallback))
        self.primary_name = primary_name

    def structured(self, schema: type[SchemaT],
                   messages: list[BaseMessage]) -> tuple[SchemaT, str, list[LLMCall]]:
        """Return (validated object, name of the model that produced it, one record per call).

        Each model gets STRUCTURED_OUTPUT_ATTEMPTS tries. After a validation
        failure the error text is sent back so the model can correct itself.
        """
        errors: list[str] = []
        calls: list[LLMCall] = []
        for index, (name, model) in enumerate(self._candidates):
            runnable = model.with_structured_output(schema, include_raw=True)
            attempt_messages = list(messages)
            for attempt in range(1, config.STRUCTURED_OUTPUT_ATTEMPTS + 1):
                started = time.monotonic()
                try:
                    result = runnable.invoke(attempt_messages)
                except Exception as exc:  # provider errors: quota, 5xx, timeout
                    calls.append(_call_record(schema.__name__, name, index > 0, attempt, False, started, None))
                    errors.append(f"{name} attempt {attempt}: {type(exc).__name__}: {str(exc)[:160]}")
                    log.warning("LLM call failed: %s", errors[-1])
                    break  # a provider error will not fix itself on immediate retry
                ok = result.get("parsed") is not None
                calls.append(_call_record(schema.__name__, name, index > 0, attempt, ok, started, result.get("raw")))
                if ok:
                    return result["parsed"], name, calls
                problem = result.get("parsing_error") or "output did not match the schema"
                errors.append(f"{name} attempt {attempt}: invalid output: {problem}")
                attempt_messages = attempt_messages + [HumanMessage(
                    f"Your previous reply failed validation: {problem}. "
                    f"Reply again with output that matches the {schema.__name__} schema exactly."
                )]
        raise StructuredOutputError("; ".join(errors), calls)

    def invoke_with_tools(self, tools: list,
                          messages: list[BaseMessage]) -> tuple[AIMessage, str, list[LLMCall]]:
        """One tool-calling turn: the model may answer with tool_calls. Falls back on provider errors."""
        errors: list[str] = []
        calls: list[LLMCall] = []
        for index, (name, model) in enumerate(self._candidates):
            started = time.monotonic()
            try:
                reply = model.bind_tools(tools).invoke(messages)
            except Exception as exc:
                calls.append(_call_record("search_tools", name, index > 0, 1, False, started, None))
                errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:160]}")
                log.warning("Tool-calling turn failed: %s", errors[-1])
                continue
            calls.append(_call_record("search_tools", name, index > 0, 1, True, started, reply))
            return reply, name, calls
        raise LLMError("; ".join(errors), calls)


def build_gemini_llm() -> LLM:
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    def make(model_name: str) -> ChatGoogleGenerativeAI:
        limiter = None
        if config.LLM_REQUESTS_PER_MINUTE > 0:
            # One token at a time: requests are spaced evenly, so parallel Send
            # branches queue instead of bursting past the per-minute quota.
            limiter = InMemoryRateLimiter(requests_per_second=config.LLM_REQUESTS_PER_MINUTE / 60,
                                          check_every_n_seconds=0.2, max_bucket_size=1)
        return ChatGoogleGenerativeAI(
            model=model_name,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=config.LLM_TRANSPORT_RETRIES,
            rate_limiter=limiter,
        )

    return LLM(
        make(config.PRIMARY_MODEL),
        make(config.FALLBACK_MODEL),
        primary_name=config.PRIMARY_MODEL,
        fallback_name=config.FALLBACK_MODEL,
    )
