"""LLM access: structured output with validation retries and a fallback model.

Nodes depend on two methods, structured() and invoke_with_tools(), so tests can pass a
scripted fake instead of Gemini.
"""

import logging
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from scout import config

log = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Every model and retry failed to return output matching the schema."""


class LLM:
    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel | None = None,
                 primary_name: str = "primary", fallback_name: str = "fallback"):
        self._candidates = [(primary_name, primary)]
        if fallback is not None:
            self._candidates.append((fallback_name, fallback))
        self.primary_name = primary_name

    def structured(self, schema: type[SchemaT], messages: list[BaseMessage]) -> tuple[SchemaT, str]:
        """Return (validated object, name of the model that produced it).

        Each model gets STRUCTURED_OUTPUT_ATTEMPTS tries. After a validation
        failure the error text is sent back so the model can correct itself.
        """
        errors: list[str] = []
        for name, model in self._candidates:
            runnable = model.with_structured_output(schema, include_raw=True)
            attempt_messages = list(messages)
            for attempt in range(1, config.STRUCTURED_OUTPUT_ATTEMPTS + 1):
                try:
                    result = runnable.invoke(attempt_messages)
                except Exception as exc:  # provider errors: quota, 5xx, timeout
                    errors.append(f"{name} attempt {attempt}: {type(exc).__name__}: {str(exc)[:160]}")
                    log.warning("LLM call failed: %s", errors[-1])
                    break  # a provider error will not fix itself on immediate retry
                if result.get("parsed") is not None:
                    return result["parsed"], name
                problem = result.get("parsing_error") or "output did not match the schema"
                errors.append(f"{name} attempt {attempt}: invalid output: {problem}")
                attempt_messages = attempt_messages + [HumanMessage(
                    f"Your previous reply failed validation: {problem}. "
                    f"Reply again with output that matches the {schema.__name__} schema exactly."
                )]
        raise StructuredOutputError("; ".join(errors))

    def invoke_with_tools(self, tools: list, messages: list[BaseMessage]) -> tuple[AIMessage, str]:
        """One tool-calling turn: the model may answer with tool_calls. Falls back on provider errors."""
        errors: list[str] = []
        for name, model in self._candidates:
            try:
                return model.bind_tools(tools).invoke(messages), name
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:160]}")
                log.warning("Tool-calling turn failed: %s", errors[-1])
        raise RuntimeError("; ".join(errors))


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
