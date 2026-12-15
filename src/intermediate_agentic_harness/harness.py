from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Mapping
from copy import deepcopy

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
from intermediate_agentic_harness.policy import (
    ApprovalHandler,
    Principal,
    authorize_tool_call,
)
from intermediate_agentic_harness.reliability import (
    RetryPolicy,
    retry_operation,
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


def _accepts_idempotency_key(value: object) -> bool:
    try:
        parameters = inspect.signature(value).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == "idempotency_key"
            and parameter.kind
            in {
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }
        )
        for parameter in parameters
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
        if not _accepts_idempotency_key(tool.run):
            raise ValueError(
                f"Tool {key!r} executor must accept an idempotency_key keyword."
            )
        if key != tool.spec.name:
            raise ValueError(
                f"Tool registry key {key!r} does not match tool name "
                f"{tool.spec.name!r}."
            )


def _prepare_tool_call(
    call: ToolCall,
    available_tools: Mapping[str, Tool],
    limits: ExecutionLimits,
) -> Tool:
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
    return tool


async def _execute_tool(
    call: ToolCall,
    tool: Tool,
    limits: ExecutionLimits,
    retry_policy: RetryPolicy,
    idempotency_key: str | None,
) -> str:
    async def invoke() -> str:
        return await tool.run(
            deepcopy(call.arguments),
            idempotency_key=idempotency_key,
        )

    result = await retry_operation(
        invoke,
        retry_policy,
        safe_to_retry=tool.supports_idempotency and idempotency_key is not None,
    )
    if not isinstance(result, str):
        raise TypeError(f"Tool {call.name!r} must return a string.")
    _check_size(result, limits.max_tool_result_bytes, "Tool result")
    return result


def _validate_idempotency_key(idempotency_key: str | None) -> None:
    if idempotency_key is not None and (
        not isinstance(idempotency_key, str) or not idempotency_key.strip()
    ):
        raise ValueError("idempotency_key must be a non-empty string when provided.")


def _scoped_idempotency_key(
    idempotency_key: str | None,
    call: ToolCall,
    *,
    step: int,
) -> str | None:
    if idempotency_key is None:
        return None
    material = json.dumps(
        [idempotency_key, step, call.name, call.call_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


async def execute_tool(
    call: ToolCall,
    available_tools: Mapping[str, Tool],
    *,
    principal: Principal,
    limits: ExecutionLimits | None = None,
    approval_handler: ApprovalHandler | None = None,
    retry_policy: RetryPolicy = RetryPolicy(),
    idempotency_key: str | None = None,
) -> str:
    execution_limits = ExecutionLimits() if limits is None else limits
    if not isinstance(execution_limits, ExecutionLimits):
        raise TypeError("limits must be an ExecutionLimits instance.")
    if not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy instance.")
    if not isinstance(principal, Principal):
        raise TypeError("principal must be a Principal instance.")
    _validate_idempotency_key(idempotency_key)
    validate_tool_registry(available_tools)

    timeout_scope = asyncio.timeout(execution_limits.timeout_seconds)
    try:
        async with timeout_scope:
            tool = _prepare_tool_call(call, available_tools, execution_limits)
            await authorize_tool_call(
                principal, tool, call, approval_handler
            )
            return await _execute_tool(
                call,
                tool,
                execution_limits,
                retry_policy,
                _scoped_idempotency_key(idempotency_key, call, step=0)
                if tool.supports_idempotency
                else None,
            )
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
    principal: Principal,
    limits: ExecutionLimits = ExecutionLimits(),
    approval_handler: ApprovalHandler | None = None,
    retry_policy: RetryPolicy = RetryPolicy(),
    idempotency_key: str | None = None,
) -> str:
    if not isinstance(user_request, str):
        raise ValueError("user_request must be a string.")
    if not isinstance(principal, Principal):
        raise TypeError("principal must be a Principal instance.")
    if not isinstance(limits, ExecutionLimits):
        raise TypeError("limits must be an ExecutionLimits instance.")
    if not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy instance.")
    _validate_idempotency_key(idempotency_key)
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
            for step in range(limits.max_steps):
                tool_specs = [
                    ToolSpec.from_dict(tool.spec.to_dict())
                    for tool in available_tools.values()
                ]

                async def complete_model() -> ModelResponse:
                    return await model.complete(
                        deepcopy(messages),
                        deepcopy(tool_specs),
                    )

                response = await retry_operation(
                    complete_model,
                    retry_policy,
                    safe_to_retry=True,
                )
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

                prepared_tools: list[Tool] = []
                for call in calls:
                    tool = _prepare_tool_call(call, available_tools, limits)
                    await authorize_tool_call(
                        principal, tool, call, approval_handler
                    )
                    prepared_tools.append(tool)

                messages.append(response_message)
                for call, tool in zip(calls, prepared_tools):
                    result = await _execute_tool(
                        call,
                        tool,
                        limits,
                        retry_policy,
                        _scoped_idempotency_key(idempotency_key, call, step=step)
                        if tool.supports_idempotency
                        else None,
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
