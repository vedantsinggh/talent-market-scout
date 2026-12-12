"""LLM access: structured output with validation retries and a fallback model.

Nodes depend on two methods, structured() and with_tools(), so tests can pass a
scripted fake instead of Gemini.
"""

import logging
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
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
        self._primary = primary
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
                    errors.append(f"{name} attempt {attempt}: {type(exc).__name__}: {exc}")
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

    def with_tools(self, tools: list):
        return self._primary.bind_tools(tools)


def build_gemini_llm() -> LLM:
    from langchain_google_genai import ChatGoogleGenerativeAI

    def make(model_name: str) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=model_name,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=config.LLM_TRANSPORT_RETRIES,
        )

    return LLM(
        make(config.PRIMARY_MODEL),
        make(config.FALLBACK_MODEL),
        primary_name=config.PRIMARY_MODEL,
        fallback_name=config.FALLBACK_MODEL,
    )
