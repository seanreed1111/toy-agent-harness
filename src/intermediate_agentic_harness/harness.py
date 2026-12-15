from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Mapping

from intermediate_agentic_harness.execution import (
    ExecutionLimitExceededError,
    ExecutionLimits,
    ExecutionTimeoutError,
)
from intermediate_agentic_harness.models import (
    AssistantMessage,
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
    message_to_dict,
)

SYSTEM_PROMPT = (
    "Answer the user using the available tools when useful. "
    "Do not claim facts that are not in the conversation or tool results."
)


def _is_async_callable(value: object) -> bool:
    if not callable(value):
        return False
    return inspect.iscoroutinefunction(value) or inspect.iscoroutinefunction(
        getattr(value, "__call__", None)
    )


def _json_size(value: object) -> int:
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _check_byte_count(size: int, limit: int, label: str) -> None:
    if size > limit:
        raise ExecutionLimitExceededError(
            f"{label} is {size} bytes; the limit is {limit} bytes."
        )


def _check_size(value: str | bytes, limit: int, label: str) -> None:
    size = len(value.encode("utf-8")) if isinstance(value, str) else len(value)
    _check_byte_count(size, limit, label)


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
        if not _is_async_callable(tool.run):
            raise ValueError(f"Tool {key!r} executor must be asynchronous.")
        if key != tool.spec.name:
            raise ValueError(
                f"Tool registry key {key!r} does not match tool name "
                f"{tool.spec.name!r}."
            )


async def _execute_tool(
    call: ToolCall,
    available_tools: Mapping[str, Tool],
    limits: ExecutionLimits,
) -> str:
    if not isinstance(call, ToolCall):
        raise ValueError("Requested tool call has an invalid shape.")
    tool = available_tools.get(call.name)
    if tool is None:
        raise ValueError(f"Unknown tool requested: {call.name}")

    _validate_against_schema(call.arguments, tool.spec.input_schema, "arguments")
    _check_byte_count(
        _json_size(call.arguments),
        limits.max_tool_arguments_bytes,
        "Tool arguments",
    )
    if not _is_async_callable(tool.run):
        raise TypeError(f"Tool {call.name!r} executor must be asynchronous.")
    result = await tool.run(call.arguments)
    if not isinstance(result, str):
        raise TypeError(f"Tool {call.name!r} must return a string.")
    _check_size(result, limits.max_tool_result_bytes, "Tool result")
    return result


async def execute_tool(
    call: ToolCall,
    available_tools: Mapping[str, Tool],
    *,
    limits: ExecutionLimits | None = None,
) -> str:
    execution_limits = ExecutionLimits() if limits is None else limits
    if not isinstance(execution_limits, ExecutionLimits):
        raise TypeError("limits must be an ExecutionLimits instance.")

    timeout_scope = asyncio.timeout(execution_limits.timeout_seconds)
    try:
        async with timeout_scope:
            return await _execute_tool(call, available_tools, execution_limits)
    except TimeoutError as error:
        if timeout_scope.expired():
            raise ExecutionTimeoutError(
                "Tool execution exceeded its deadline."
            ) from error
        raise


async def run_agent(
    user_request: str,
    model: Model,
    available_tools: Mapping[str, Tool],
    *,
    limits: ExecutionLimits = ExecutionLimits(),
) -> str:
    if not isinstance(user_request, str):
        raise ValueError("user_request must be a string.")
    if not isinstance(limits, ExecutionLimits):
        raise TypeError("limits must be an ExecutionLimits instance.")
    _check_size(
        user_request,
        limits.max_user_input_bytes,
        "User request",
    )
    validate_tool_registry(available_tools)
    if not _is_async_callable(getattr(model, "complete", None)):
        raise TypeError("Model.complete must be asynchronous.")

    messages: list[Message] = [
        SystemMessage(SYSTEM_PROMPT),
        UserMessage(user_request),
    ]
    tool_calls_used = 0
    timeout_scope = asyncio.timeout(limits.timeout_seconds)
    try:
        async with timeout_scope:
            for _ in range(limits.max_steps):
                tool_specs = [
                    ToolSpec.from_dict(tool.spec.to_dict())
                    for tool in available_tools.values()
                ]
                response = await model.complete(messages, tool_specs)
                if not isinstance(response, ModelResponse):
                    raise TypeError(
                        "Model.complete must return a ModelResponse."
                    )
                response_message: AssistantMessage | AssistantToolCallMessage
                if response.content is not None:
                    response_message = AssistantMessage(response.content)
                else:
                    response_message = AssistantToolCallMessage(
                        response.tool_calls
                    )
                _check_byte_count(
                    _json_size(message_to_dict(response_message)),
                    limits.max_model_response_bytes,
                    "Model response",
                )
                if response.content is not None:
                    _check_size(
                        response.content,
                        limits.max_answer_bytes,
                        "Model answer",
                    )
                    return response.content

                calls = response.tool_calls
                args_size = sum(_json_size(call.arguments) for call in calls)
                _check_byte_count(
                    args_size,
                    limits.max_tool_arguments_bytes,
                    "Combined tool arguments",
                )
                requested_calls = tool_calls_used + len(calls)
                if requested_calls > limits.max_tool_calls:
                    raise ExecutionLimitExceededError(
                        "Agent exceeded its limit of "
                        f"{limits.max_tool_calls} tool calls."
                    )

                messages.append(response_message)
                for call in calls:
                    result = await _execute_tool(
                        call, available_tools, limits
                    )
                    tool_calls_used += 1
                    messages.append(
                        ToolResultMessage(call.call_id, call.name, result)
                    )

    except TimeoutError as error:
        if timeout_scope.expired():
            raise ExecutionTimeoutError(
                "Agent execution exceeded its deadline."
            ) from error
        raise

    raise ExecutionLimitExceededError(
        f"Agent exceeded its limit of {limits.max_steps} steps."
    )
