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

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

try:  # The guard: fail with a message that names the extra.
    import openai as _openai  # noqa: F401  (imported to check availability)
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
    SystemMessage,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)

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
