from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence, TypeAlias


JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)
JsonSchema: TypeAlias = dict[str, JsonValue]
ModelFinishReason: TypeAlias = Literal[
    "stop",
    "tool_calls",
    "length",
    "content_filter",
    "other",
]


def _validate_json_value(value: object, path: str = "value") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{path} must be a finite JSON number.")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} object keys must be strings.")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain only JSON-compatible values.")


def _validate_schema(schema: object, path: str = "input_schema") -> None:
    allowed_keys = {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "description",
        "title",
    }
    supported_types = {
        "array",
        "boolean",
        "integer",
        "null",
        "number",
        "object",
        "string",
    }
    if not isinstance(schema, dict):
        raise ValueError(f"{path} must be a JSON Schema object.")
    if set(schema) - allowed_keys:
        raise ValueError(f"{path} contains unsupported schema keywords.")

    schema_type = schema.get("type")
    if not isinstance(schema_type, str) or schema_type not in supported_types:
        raise ValueError(f"{path}.type must be a supported JSON type.")

    for label in ("description", "title"):
        if label in schema and not isinstance(schema[label], str):
            raise ValueError(f"{path}.{label} must be a string.")

    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        additional_properties = schema.get("additionalProperties", True)
        if not isinstance(properties, dict) or not all(
            isinstance(key, str) for key in properties
        ):
            raise ValueError(f"{path}.properties must map names to schemas.")
        if not isinstance(required, list) or not all(
            isinstance(name, str) for name in required
        ):
            raise ValueError(f"{path}.required must be a list of strings.")
        if not set(required) <= set(properties):
            raise ValueError(f"{path}.required must name declared properties.")
        if not isinstance(additional_properties, bool):
            raise ValueError(f"{path}.additionalProperties must be a boolean.")
        for name, property_schema in properties.items():
            _validate_schema(property_schema, f"{path}.properties.{name}")
    elif schema_type == "array":
        if "items" in schema:
            _validate_schema(schema["items"], f"{path}.items")

    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or not enum:
            raise ValueError(f"{path}.enum must be a non-empty list.")
        for value in enum:
            _validate_json_value(value, f"{path}.enum")


def _validate_against_schema(value: object, schema: JsonSchema, path: str) -> None:
    schema_type = schema["type"]
    if not isinstance(schema_type, str):
        raise ValueError(f"{path} has an invalid JSON schema type.")
    matches_type = {
        "array": lambda item: isinstance(item, list),
        "boolean": lambda item: isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "null": lambda item: item is None,
        "number": lambda item: isinstance(item, (int, float))
        and not isinstance(item, bool),
        "object": lambda item: isinstance(item, dict),
        "string": lambda item: isinstance(item, str),
    }[schema_type]
    if not matches_type(value):
        raise ValueError(f"{path} must be a JSON {schema_type}.")

    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of the declared enum values.")

    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not set(required) <= value.keys():
            missing = sorted(set(required) - value.keys())
            raise ValueError(f"{path} is missing required properties: {missing}.")
        if schema.get("additionalProperties", True) is False:
            unexpected = value.keys() - properties.keys()
            if unexpected:
                raise ValueError(
                    f"{path} contains unexpected properties: {sorted(unexpected)}."
                )
        for name, item in value.items():
            if name in properties:
                _validate_against_schema(
                    item, properties[name], f"{path}.{name}"
                )
            else:
                _validate_json_value(item, f"{path}.{name}")
    elif schema_type == "array" and "items" in schema:
        for index, item in enumerate(value):
            _validate_against_schema(item, schema["items"], f"{path}[{index}]")


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("Tool call ID must not be empty.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Tool call name must not be empty.")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool call arguments must be an object.")
        _validate_json_value(self.arguments, "arguments")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: JsonSchema

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Tool name must not be empty.")
        if not isinstance(self.description, str):
            raise ValueError("Tool description must be a string.")
        _validate_schema(self.input_schema)
        if self.input_schema["type"] != "object":
            raise ValueError("Tool input_schema must describe a JSON object.")
        _validate_json_value(self.input_schema, "input_schema")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": json.loads(json.dumps(self.input_schema)),
        }

    @classmethod
    def from_dict(cls, value: object) -> ToolSpec:
        if not isinstance(value, dict) or set(value) != {
            "name",
            "description",
            "input_schema",
        }:
            raise ValueError("Serialized tool spec has an invalid shape.")
        name = value["name"]
        description = value["description"]
        input_schema = value["input_schema"]
        if not isinstance(name, str) or not isinstance(description, str):
            raise ValueError(
                "Serialized tool spec name and description must be strings."
            )
        if not isinstance(input_schema, dict):
            raise ValueError("Serialized tool input_schema must be an object.")
        return cls(name, description, input_schema)


class ToolRunner(Protocol):
    async def __call__(
        self,
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        """Run a tool and deduplicate side effects when a key is provided."""
        ...


@dataclass(frozen=True, slots=True)
class Tool:
    spec: ToolSpec
    run: ToolRunner
    required_capabilities: frozenset[str]
    requires_approval: bool
    supports_idempotency: bool

    def __post_init__(self) -> None:
        if not isinstance(self.required_capabilities, frozenset) or any(
            not isinstance(capability, str) or not capability.strip()
            for capability in self.required_capabilities
        ):
            raise ValueError("required_capabilities must be a frozenset of names.")
        if not isinstance(self.requires_approval, bool):
            raise ValueError("requires_approval must be a boolean.")
        if not isinstance(self.supports_idempotency, bool):
            raise ValueError("supports_idempotency must be a boolean.")


@dataclass(frozen=True, slots=True)
class SystemMessage:
    content: str
    role: Literal["system"] = field(default="system", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise ValueError("System message content must be a string.")


@dataclass(frozen=True, slots=True)
class UserMessage:
    content: str
    role: Literal["user"] = field(default="user", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise ValueError("User message content must be a string.")


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    content: str
    role: Literal["assistant"] = field(default="assistant", init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise ValueError("Assistant message content must be a string.")


@dataclass(frozen=True, slots=True)
class AssistantToolCallMessage:
    tool_calls: tuple[ToolCall, ...]
    role: Literal["assistant"] = field(default="assistant", init=False)

    def __post_init__(self) -> None:
        if not self.tool_calls:
            raise ValueError("Assistant tool-call message must contain tool calls.")
        if not all(isinstance(call, ToolCall) for call in self.tool_calls):
            raise ValueError("Assistant tool-call message contains an invalid call.")
        call_ids = [call.call_id for call in self.tool_calls]
        if len(set(call_ids)) != len(call_ids):
            raise ValueError("Tool call IDs must be unique within a message.")


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    tool_call_id: str
    name: str
    content: str
    role: Literal["tool"] = field(default="tool", init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.tool_call_id, str)
            or not self.tool_call_id
            or not isinstance(self.name, str)
            or not self.name
        ):
            raise ValueError("Tool result must identify its call and tool.")
        if not isinstance(self.content, str):
            raise ValueError("Tool result content must be a string.")


Message: TypeAlias = (
    SystemMessage
    | UserMessage
    | AssistantMessage
    | AssistantToolCallMessage
    | ToolResultMessage
)


@dataclass(frozen=True, slots=True)
class ModelUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError(
                "total_tokens must equal input_tokens plus output_tokens."
            )


@dataclass(frozen=True, slots=True)
class ModelResponse:
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: ModelFinishReason | None = None
    usage: ModelUsage | None = None
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        if (self.content is None) == (not self.tool_calls):
            raise ValueError(
                "Model response must contain either content or tool calls."
            )
        if self.content is not None and not isinstance(self.content, str):
            raise ValueError("Model response content must be a string.")
        if not isinstance(self.tool_calls, tuple):
            raise ValueError("Model response tool_calls must be a tuple.")
        if not all(isinstance(call, ToolCall) for call in self.tool_calls):
            raise ValueError("Model response contains an invalid tool call.")
        call_ids = [call.call_id for call in self.tool_calls]
        if len(set(call_ids)) != len(call_ids):
            raise ValueError("Tool call IDs must be unique within a response.")
        if self.finish_reason is not None and (
            not isinstance(self.finish_reason, str)
            or self.finish_reason not in {
                "stop",
                "tool_calls",
                "length",
                "content_filter",
                "other",
            }
        ):
            raise ValueError("finish_reason is not a supported normalized value.")
        if self.usage is not None and not isinstance(self.usage, ModelUsage):
            raise ValueError("usage must be a ModelUsage value or None.")
        if self.provider_request_id is not None and (
            not isinstance(self.provider_request_id, str)
            or not self.provider_request_id.strip()
        ):
            raise ValueError("provider_request_id must be a non-empty string.")


class Model(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        """Return a final answer or one or more structured tool calls."""
        ...


def message_to_dict(message: Message) -> dict[str, JsonValue]:
    if isinstance(message, (SystemMessage, UserMessage, AssistantMessage)):
        return {"role": message.role, "content": message.content}
    if isinstance(message, AssistantToolCallMessage):
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
                for call in message.tool_calls
            ],
        }
    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "name": message.name,
            "content": message.content,
        }
    raise ValueError(f"Unsupported message type: {type(message).__name__}.")


def message_from_dict(value: object) -> Message:
    if not isinstance(value, dict) or not isinstance(value.get("role"), str):
        raise ValueError("Serialized message must be an object with a role.")
    role = value["role"]

    if role in {"system", "user", "assistant"} and set(value) == {"role", "content"}:
        content = value["content"]
        if not isinstance(content, str):
            raise ValueError("Message content must be a string.")
        if role == "system":
            return SystemMessage(content)
        if role == "user":
            return UserMessage(content)
        return AssistantMessage(content)

    if role == "assistant" and set(value) == {"role", "tool_calls"}:
        raw_calls = value["tool_calls"]
        if not isinstance(raw_calls, list):
            raise ValueError("Serialized tool_calls must be a list.")
        calls: list[ToolCall] = []
        for raw_call in raw_calls:
            if not isinstance(raw_call, dict) or set(raw_call) != {
                "id",
                "name",
                "arguments",
            }:
                raise ValueError("Serialized tool call has an invalid shape.")
            call_id = raw_call["id"]
            name = raw_call["name"]
            arguments = raw_call["arguments"]
            if (
                not isinstance(call_id, str)
                or not isinstance(name, str)
                or not isinstance(arguments, dict)
            ):
                raise ValueError("Serialized tool call fields have invalid types.")
            calls.append(ToolCall(call_id, name, arguments))
        return AssistantToolCallMessage(tuple(calls))

    if role == "tool" and set(value) == {
        "role",
        "tool_call_id",
        "name",
        "content",
    }:
        tool_call_id = value["tool_call_id"]
        name = value["name"]
        content = value["content"]
        if not all(isinstance(item, str) for item in (tool_call_id, name, content)):
            raise ValueError("Serialized tool result fields must be strings.")
        return ToolResultMessage(tool_call_id, name, content)

    raise ValueError(f"Serialized {role!r} message has an invalid shape.")


def messages_to_json(messages: Sequence[Message]) -> str:
    return json.dumps(
        [message_to_dict(message) for message in messages],
        allow_nan=False,
    )


def messages_from_json(serialized: str) -> list[Message]:
    try:
        values = json.loads(serialized)
    except json.JSONDecodeError as error:
        raise ValueError("Serialized messages must be valid JSON.") from error
    if not isinstance(values, list):
        raise ValueError("Serialized messages must be a JSON list.")
    return [message_from_dict(value) for value in values]
