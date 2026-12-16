"""OpenAI Responses adapter for the harness ``Model`` contract (Phase 07).

This module needs the optional ``openai`` extra:
``pip install "toy-agentic-harness[openai]"``. The package ``__init__`` never
imports it, so the offline harness works without the SDK.

SDK facts this module relies on (checked against ``openai`` 3.70.0, see
``plans/PHASE_07_STEP1_FINDINGS.md``):

* ``AsyncOpenAI`` defaults to ``max_retries=2``; both ``max_retries`` and
  ``timeout`` are constructor arguments. The harness owns retries (D2).
* ``EasyInputMessageParam.role`` accepts ``developer``, so system messages map
  to ``developer`` items.
* A ``function_call`` item requires ``call_id``, ``name`` and ``arguments``;
  its ``id`` (``fc_...``) is optional and is never sent.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

try:  # The guard: fail with a message that names the extra.
    import openai
    from openai.types.responses import Response
except ImportError as error:  # pragma: no cover - exercised by a dedicated test
    raise ImportError(
        "The OpenAI adapter needs the 'openai' package. Install it with: "
        'pip install "toy-agentic-harness[openai]"'
    ) from error

from intermediate_agentic_harness.models import (
    AssistantMessage,
    AssistantToolCallMessage,
    JsonSchema,
    JsonValue,
    Message,
    ModelResponse,
    ModelUsage,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)
from intermediate_agentic_harness.reliability import (
    OperationError,
    PermanentOperationError,
    TransientOperationError,
)


class ProviderResponseError(PermanentOperationError):
    """Provider output was malformed, incomplete, empty or ambiguous."""


_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})

# Keywords the conservative strict-mode check accepts (see the findings note:
# the full list is confirmed at the live smoke test, so this stays narrow).
_STRICT_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "description",
        "enum",
    }
)


@dataclass(frozen=True, slots=True)
class OpenAIResponsesConfig:
    """Validated adapter settings. Holds no API key."""

    model_id: str = "gpt-6-luna"
    max_output_tokens: int = 16384
    request_timeout_seconds: float = 60.0
    reasoning_effort: str | None = None
    parallel_tool_calls: bool | None = None
    store: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer.")
        if (
            isinstance(self.request_timeout_seconds, bool)
            or not isinstance(self.request_timeout_seconds, (int, float))
            or not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0
        ):
            raise ValueError(
                "request_timeout_seconds must be a finite positive number."
            )
        if self.reasoning_effort is not None and (
            not isinstance(self.reasoning_effort, str)
            or self.reasoning_effort not in _REASONING_EFFORTS
        ):
            raise ValueError(
                f"reasoning_effort must be None or one of {sorted(_REASONING_EFFORTS)}."
            )
        if self.parallel_tool_calls is not None and not isinstance(
            self.parallel_tool_calls, bool
        ):
            raise ValueError("parallel_tool_calls must be a boolean or None.")
        if not isinstance(self.store, bool):
            raise ValueError("store must be a boolean.")


def is_strict_compatible(schema: JsonSchema) -> bool:
    """Return True only when the schema qualifies for ``strict: true``.

    Every object node must list all of its properties in ``required`` and set
    ``additionalProperties`` to ``false``; every array node must have
    ``items``; and only keywords strict mode accepts may appear. The schema is
    never rewritten (D7).
    """
    return _node_is_strict_compatible(schema)


def _node_is_strict_compatible(node: object) -> bool:
    if not isinstance(node, dict):
        return False
    if set(node) - _STRICT_KEYWORDS:
        return False
    node_type = node.get("type")
    if not isinstance(node_type, str):
        return False
    if node_type == "object":
        properties = node.get("properties", {})
        required = node.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            return False
        if node.get("additionalProperties") is not False:
            return False
        if set(required) != set(properties):
            return False
        return all(_node_is_strict_compatible(child) for child in properties.values())
    if node_type == "array":
        if "items" not in node:
            return False
        return _node_is_strict_compatible(node["items"])
    return True


def _message_items(message: Message) -> list[dict[str, JsonValue]]:
    if isinstance(message, SystemMessage):
        return [{"role": "developer", "content": message.content}]
    if isinstance(message, UserMessage):
        return [{"role": "user", "content": message.content}]
    if isinstance(message, AssistantMessage):
        return [{"role": "assistant", "content": message.content}]
    if isinstance(message, AssistantToolCallMessage):
        return [
            {
                "type": "function_call",
                "call_id": call.call_id,
                "name": call.name,
                "arguments": json.dumps(call.arguments, allow_nan=False),
            }
            for call in message.tool_calls
        ]
    if isinstance(message, ToolResultMessage):
        return [
            {
                "type": "function_call_output",
                "call_id": message.tool_call_id,
                "output": message.content,
            }
        ]
    raise ValueError(f"Unsupported message type: {type(message).__name__}.")


def _tool_item(spec: ToolSpec) -> dict[str, JsonValue]:
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": json.loads(json.dumps(spec.input_schema)),
        "strict": is_strict_compatible(spec.input_schema),
    }


def build_request(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    config: OpenAIResponsesConfig,
) -> dict[str, object]:
    """Translate harness messages and tools into ``responses.create`` kwargs.

    Pure: never mutates its inputs and never sends sampling parameters.
    """
    items: list[dict[str, JsonValue]] = []
    for message in messages:
        items.extend(_message_items(message))
    request: dict[str, object] = {
        "model": config.model_id,
        "input": items,
        "store": config.store,
        "max_output_tokens": config.max_output_tokens,
    }
    if tools:
        request["tools"] = [_tool_item(spec) for spec in tools]
        request["tool_choice"] = "auto"
    if config.reasoning_effort is not None:
        request["reasoning"] = {"effort": config.reasoning_effort}
    if config.parallel_tool_calls is not None:
        request["parallel_tool_calls"] = config.parallel_tool_calls
    return request


class ResponsesResource(Protocol):
    async def create(self, **kwargs: Any) -> Response: ...


class ResponsesClient(Protocol):
    """The narrow boundary the adapter needs, so tests can inject a fake."""

    @property
    def responses(self) -> ResponsesResource: ...


_KNOWN_OUTPUT_TYPES = frozenset({"message", "function_call", "reasoning"})


def _parse_tool_call(item: Any) -> ToolCall:
    call_id = getattr(item, "call_id", None)
    if not isinstance(call_id, str) or not call_id:
        raise ProviderResponseError("Provider function call has no call_id.")
    name = getattr(item, "name", None)
    if not isinstance(name, str) or not name:
        raise ProviderResponseError("Provider function call has no name.")
    raw_arguments = getattr(item, "arguments", None)
    if not isinstance(raw_arguments, str):
        raise ProviderResponseError("Provider function call arguments are not text.")
    try:
        arguments = json.loads(raw_arguments)
    except ValueError as error:
        raise ProviderResponseError(
            "Provider function call arguments are not valid JSON."
        ) from error
    if not isinstance(arguments, dict):
        raise ProviderResponseError(
            "Provider function call arguments are not a JSON object."
        )
    try:
        return ToolCall(call_id, name, arguments)
    except ValueError as error:
        raise ProviderResponseError(
            "Provider function call is not a valid tool call."
        ) from error


def _parse_usage(response: Response) -> ModelUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    try:
        return ModelUsage(usage.input_tokens, usage.output_tokens, usage.total_tokens)
    except (ValueError, AttributeError):
        return None  # D14: never invent a number, never fail the turn.


def _request_id(response: Response) -> str | None:
    value = getattr(response, "_request_id", None)
    if isinstance(value, str) and value.strip():
        return value
    return None


def parse_response(response: Response) -> ModelResponse:
    """Translate a Responses result into a ``ModelResponse`` (plan §5).

    Error messages are fixed text: model output never reaches an exception.
    """
    status = getattr(response, "status", None)
    if status not in ("completed", None):
        # Covers R1 (incomplete, D4), R2 (failed, cancelled) and the
        # in_progress/queued states, which never mean a finished answer.
        raise ProviderResponseError(f"Provider response status is {status!r}.")
    if getattr(response, "error", None) is not None:
        raise ProviderResponseError("Provider response carries an error.")

    output = list(getattr(response, "output", None) or [])
    for item in output:
        if getattr(item, "type", None) not in _KNOWN_OUTPUT_TYPES:
            raise ProviderResponseError("Provider response has an unsupported item.")

    usage = _parse_usage(response)
    request_id = _request_id(response)

    calls = [item for item in output if item.type == "function_call"]
    try:
        if calls:  # R4: tool calls win; any message text is dropped (D3).
            return ModelResponse(
                tool_calls=tuple(_parse_tool_call(item) for item in calls),
                finish_reason="tool_calls",
                usage=usage,
                provider_request_id=request_id,
            )

        texts: list[str] = []
        refusals: list[str] = []
        for item in output:
            if item.type != "message":
                continue
            for part in item.content:
                if part.type == "output_text" and part.text:
                    texts.append(part.text)
                elif part.type == "refusal" and part.refusal:
                    refusals.append(part.refusal)
        if texts:  # R5
            return ModelResponse(
                content="".join(texts),
                finish_reason="stop",
                usage=usage,
                provider_request_id=request_id,
            )
        if refusals:  # R6 (D5)
            return ModelResponse(
                content="".join(refusals),
                finish_reason="other",
                usage=usage,
                provider_request_id=request_id,
            )
    except ValueError as error:  # e.g. a repeated call_id
        raise ProviderResponseError(
            "Provider response is not a valid result."
        ) from error
    raise ProviderResponseError("Provider response has no answer or tool call.")  # R7


def map_error(error: Exception) -> OperationError | None:
    """Classify an SDK exception; ``None`` means propagate it unchanged."""
    if isinstance(error, ProviderResponseError):
        return None  # already permanent
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        return TransientOperationError(
            "OpenAI request timed out or lost its connection."
        )
    if isinstance(error, openai.InternalServerError):
        return TransientOperationError("OpenAI reported a server error.")
    if isinstance(error, openai.RateLimitError):
        if error.code == "insufficient_quota":
            return PermanentOperationError("OpenAI quota is exhausted.")
        return TransientOperationError("OpenAI rate limit reached.")
    if isinstance(
        error,
        (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
            openai.BadRequestError,
            openai.UnprocessableEntityError,
            openai.ConflictError,  # meaning unconfirmed offline: treat as permanent
        ),
    ):
        return PermanentOperationError("OpenAI rejected the request.")
    return None


def _default_client(config: OpenAIResponsesConfig, api_key: str | None) -> Any:
    # max_retries=0: only the harness RetryPolicy retries (D2).
    return openai.AsyncOpenAI(
        api_key=api_key,
        max_retries=0,
        timeout=config.request_timeout_seconds,
    )


class OpenAIResponsesModel:
    """``Model`` implementation backed by the OpenAI Responses API."""

    def __init__(
        self,
        config: OpenAIResponsesConfig,
        client: ResponsesClient | None = None,
        *,
        api_key: str | None = None,
    ) -> None:
        self._config = config
        self._client: ResponsesClient = (
            client if client is not None else _default_client(config, api_key)
        )

    @property
    def config(self) -> OpenAIResponsesConfig:
        """The adapter settings (frozen, holds no API key); logged per run."""
        return self._config

    async def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        request = build_request(messages, available_tools, self._config)
        try:
            response = await self._client.responses.create(**request)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            mapped = map_error(error)
            if mapped is None:
                raise
            raise mapped from error
        return parse_response(response)
