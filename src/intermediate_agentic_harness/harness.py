from __future__ import annotations

from collections.abc import Mapping

from intermediate_agentic_harness.models import (
    AssistantToolCallMessage,
    Message,
    Model,
    ModelResponse,
    SystemMessage,
    Tool,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
    _validate_against_schema,
)

SYSTEM_PROMPT = (
    "Answer the user using the available tools when useful. "
    "Do not claim facts that are not in the conversation or tool results."
)


def validate_tool_registry(available_tools: Mapping[str, Tool]) -> None:
    if not isinstance(available_tools, Mapping):
        raise ValueError("Tool registry must be a mapping keyed by tool name.")
    for key, tool in available_tools.items():
        if not isinstance(key, str) or not isinstance(tool, Tool):
            raise ValueError("Tool registry entries must map names to Tool objects.")
        if not isinstance(tool.spec, ToolSpec):
            raise ValueError(f"Tool {key!r} has an invalid specification.")
        if not callable(tool.run):
            raise ValueError(f"Tool {key!r} has a non-callable executor.")
        if key != tool.spec.name:
            raise ValueError(
                f"Tool registry key {key!r} does not match tool name "
                f"{tool.spec.name!r}."
            )


def execute_tool(
    call: ToolCall, available_tools: Mapping[str, Tool]
) -> str:
    if not isinstance(call, ToolCall):
        raise ValueError("Requested tool call has an invalid shape.")
    tool = available_tools.get(call.name)
    if tool is None:
        raise ValueError(f"Unknown tool requested: {call.name}")

    _validate_against_schema(call.arguments, tool.spec.input_schema, "arguments")
    result = tool.run(call.arguments)
    if not isinstance(result, str):
        raise TypeError(f"Tool {call.name!r} must return a string.")
    return result


def run_agent(
    user_request: str,
    model: Model,
    available_tools: dict[str, Tool],
    max_steps: int = 5,
) -> str:
    if not isinstance(user_request, str):
        raise ValueError("user_request must be a string.")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    validate_tool_registry(available_tools)

    messages: list[Message] = [
        SystemMessage(SYSTEM_PROMPT),
        UserMessage(user_request),
    ]
    for _ in range(max_steps):
        tool_specs = [
            ToolSpec.from_dict(tool.spec.to_dict())
            for tool in available_tools.values()
        ]
        response = model.complete(messages, tool_specs)
        if not isinstance(response, ModelResponse):
            raise TypeError("Model.complete must return a ModelResponse.")
        if response.content is not None:
            return response.content

        calls = response.tool_calls
        messages.append(AssistantToolCallMessage(calls))
        for call in calls:
            result = execute_tool(call, available_tools)
            messages.append(ToolResultMessage(call.call_id, call.name, result))

    raise RuntimeError(f"Agent exceeded its limit of {max_steps} steps.")
