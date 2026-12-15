from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import uuid
from collections.abc import Mapping
from copy import deepcopy
from time import perf_counter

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
from intermediate_agentic_harness.observability import (
    EventHandler,
    emit_event,
    make_event,
    validate_event_handler,
)
from intermediate_agentic_harness.policy import (
    ApprovalHandler,
    AuthorizationError,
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
    *,
    event_handler: EventHandler | None,
    run_id: str,
    step: int,
) -> str:
    started_at = perf_counter()
    input_bytes = _json_size(call.arguments)
    attempts = 0

    await emit_event(
        event_handler,
        make_event(
            "tool.started",
            run_id,
            step=step,
            tool_call_id=call.call_id,
            tool_name=call.name,
            input_bytes=input_bytes,
        ),
    )

    async def invoke() -> str:
        nonlocal attempts
        attempts += 1
        return await tool.run(
            deepcopy(call.arguments),
            idempotency_key=idempotency_key,
        )

    try:
        result = await retry_operation(
            invoke,
            retry_policy,
            safe_to_retry=tool.supports_idempotency and idempotency_key is not None,
        )
        if not isinstance(result, str):
            raise TypeError(f"Tool {call.name!r} must return a string.")
        output_bytes = len(result.encode("utf-8"))
        _check_byte_count(
            output_bytes,
            limits.max_tool_result_bytes,
            "Tool result",
        )
    except asyncio.CancelledError as error:
        await emit_event(
            event_handler,
            make_event(
                "tool.failed",
                run_id,
                step=step,
                tool_call_id=call.call_id,
                tool_name=call.name,
                duration_ms=(perf_counter() - started_at) * 1000,
                input_bytes=input_bytes,
                attempts=max(attempts, 1),
                outcome="cancelled",
                error_type=type(error).__name__,
            ),
        )
        raise
    except Exception as error:
        await emit_event(
            event_handler,
            make_event(
                "tool.failed",
                run_id,
                step=step,
                tool_call_id=call.call_id,
                tool_name=call.name,
                duration_ms=(perf_counter() - started_at) * 1000,
                input_bytes=input_bytes,
                attempts=max(attempts, 1),
                outcome="failure",
                error_type=type(error).__name__,
            ),
        )
        raise

    await emit_event(
        event_handler,
        make_event(
            "tool.completed",
            run_id,
            step=step,
            tool_call_id=call.call_id,
            tool_name=call.name,
            duration_ms=(perf_counter() - started_at) * 1000,
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            attempts=attempts,
            outcome="success",
        ),
    )
    return result


def _validate_idempotency_key(idempotency_key: str | None) -> None:
    if idempotency_key is not None and (
        not isinstance(idempotency_key, str) or not idempotency_key.strip()
    ):
        raise ValueError("idempotency_key must be a non-empty string when provided.")


def _resolve_run_id(run_id: str | None) -> str:
    if run_id is None:
        return uuid.uuid4().hex
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string when provided.")
    return run_id


async def _authorize_with_events(
    principal: Principal,
    tool: Tool,
    call: ToolCall,
    approval_handler: ApprovalHandler | None,
    *,
    event_handler: EventHandler | None,
    run_id: str,
    step: int,
) -> None:
    event_fields = {
        "step": step,
        "tool_call_id": call.call_id,
        "tool_name": call.name,
    }
    try:
        await authorize_tool_call(principal, tool, call, approval_handler)
    except AuthorizationError as error:
        await emit_event(
            event_handler,
            make_event(
                "policy.denied",
                run_id,
                **event_fields,
                outcome="denied",
                error_type=type(error).__name__,
            ),
        )
        raise
    await emit_event(
        event_handler,
        make_event(
            "policy.allowed",
            run_id,
            **event_fields,
            outcome="allowed",
        ),
    )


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
    run_id: str | None = None,
    event_handler: EventHandler | None = None,
) -> str:
    execution_limits = ExecutionLimits() if limits is None else limits
    if not isinstance(execution_limits, ExecutionLimits):
        raise TypeError("limits must be an ExecutionLimits instance.")
    if not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy instance.")
    if not isinstance(principal, Principal):
        raise TypeError("principal must be a Principal instance.")
    _validate_idempotency_key(idempotency_key)
    validate_event_handler(event_handler)
    execution_id = _resolve_run_id(run_id)
    validate_tool_registry(available_tools)

    run_started_at = perf_counter()
    timeout_scope = asyncio.timeout(execution_limits.timeout_seconds)
    try:
        async with timeout_scope:
            await emit_event(
                event_handler,
                make_event(
                    "run.started",
                    execution_id,
                    input_bytes=(
                        _json_size(call.arguments)
                        if isinstance(call, ToolCall)
                        else None
                    ),
                ),
            )
            tool = _prepare_tool_call(call, available_tools, execution_limits)
            await _authorize_with_events(
                principal,
                tool,
                call,
                approval_handler,
                event_handler=event_handler,
                run_id=execution_id,
                step=0,
            )
            result = await _execute_tool(
                call,
                tool,
                execution_limits,
                retry_policy,
                _scoped_idempotency_key(idempotency_key, call, step=0)
                if tool.supports_idempotency
                else None,
                event_handler=event_handler,
                run_id=execution_id,
                step=0,
            )
            await emit_event(
                event_handler,
                make_event(
                    "run.completed",
                    execution_id,
                    duration_ms=(perf_counter() - run_started_at) * 1000,
                    output_bytes=len(result.encode("utf-8")),
                    outcome="success",
                ),
            )
            return result
    except TimeoutError as timeout_error:
        if timeout_scope.expired():
            error = ExecutionTimeoutError(
                "Tool execution exceeded its deadline."
            )
        else:
            error = timeout_error
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="failure",
                error_type=type(error).__name__,
            ),
        )
        if error is timeout_error:
            raise
        raise error from timeout_error
    except asyncio.CancelledError as error:
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="cancelled",
                error_type=type(error).__name__,
            ),
        )
        raise
    except Exception as error:
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="failure",
                error_type=type(error).__name__,
            ),
        )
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
    run_id: str | None = None,
    event_handler: EventHandler | None = None,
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
    validate_event_handler(event_handler)
    execution_id = _resolve_run_id(run_id)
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
    run_started_at = perf_counter()
    tool_calls_used = 0
    timeout_scope = asyncio.timeout(limits.timeout_seconds)
    try:
        async with timeout_scope:
            await emit_event(
                event_handler,
                make_event(
                    "run.started",
                    execution_id,
                    input_bytes=len(user_request.encode("utf-8")),
                ),
            )
            for step in range(limits.max_steps):
                tool_specs = [
                    ToolSpec.from_dict(tool.spec.to_dict())
                    for tool in available_tools.values()
                ]
                model_started_at = perf_counter()
                model_attempts = 0

                async def complete_model() -> ModelResponse:
                    nonlocal model_attempts
                    model_attempts += 1
                    return await model.complete(
                        deepcopy(messages),
                        deepcopy(tool_specs),
                    )

                model_input_bytes = _json_size(
                    [message_to_dict(message) for message in messages]
                ) + _json_size([spec.to_dict() for spec in tool_specs])
                try:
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
                    response_bytes = _json_size(message_to_dict(response_message))
                    _check_byte_count(
                        response_bytes,
                        limits.max_model_response_bytes,
                        "Model response",
                    )
                except asyncio.CancelledError as error:
                    await emit_event(
                        event_handler,
                        make_event(
                            "model.failed",
                            execution_id,
                            step=step,
                            duration_ms=(perf_counter() - model_started_at) * 1000,
                            input_bytes=model_input_bytes,
                            attempts=max(model_attempts, 1),
                            outcome="cancelled",
                            error_type=type(error).__name__,
                        ),
                    )
                    raise
                except Exception as error:
                    await emit_event(
                        event_handler,
                        make_event(
                            "model.failed",
                            execution_id,
                            step=step,
                            duration_ms=(perf_counter() - model_started_at) * 1000,
                            input_bytes=model_input_bytes,
                            attempts=max(model_attempts, 1),
                            outcome="failure",
                            error_type=type(error).__name__,
                        ),
                    )
                    raise

                await emit_event(
                    event_handler,
                    make_event(
                        "model.completed",
                        execution_id,
                        step=step,
                        duration_ms=(perf_counter() - model_started_at) * 1000,
                        input_bytes=model_input_bytes,
                        output_bytes=response_bytes,
                        attempts=model_attempts,
                        outcome="success",
                    ),
                )
                if response.content is not None:
                    _check_size(
                        response.content,
                        limits.max_answer_bytes,
                        "Model answer",
                    )
                    await emit_event(
                        event_handler,
                        make_event(
                            "run.completed",
                            execution_id,
                            duration_ms=(perf_counter() - run_started_at) * 1000,
                            output_bytes=len(response.content.encode("utf-8")),
                            outcome="success",
                        ),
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
                    await _authorize_with_events(
                        principal,
                        tool,
                        call,
                        approval_handler,
                        event_handler=event_handler,
                        run_id=execution_id,
                        step=step,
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
                        event_handler=event_handler,
                        run_id=execution_id,
                        step=step,
                    )
                    tool_calls_used += 1
                    messages.append(
                        ToolResultMessage(call.call_id, call.name, result)
                    )

    except TimeoutError as timeout_error:
        if timeout_scope.expired():
            error = ExecutionTimeoutError(
                "Agent execution exceeded its deadline."
            )
        else:
            error = timeout_error
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="failure",
                error_type=type(error).__name__,
            ),
        )
        if error is timeout_error:
            raise
        raise error from timeout_error
    except asyncio.CancelledError as error:
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="cancelled",
                error_type=type(error).__name__,
            ),
        )
        raise
    except Exception as error:
        await emit_event(
            event_handler,
            make_event(
                "run.failed",
                execution_id,
                duration_ms=(perf_counter() - run_started_at) * 1000,
                outcome="failure",
                error_type=type(error).__name__,
            ),
        )
        raise

    error = ExecutionLimitExceededError(
        f"Agent exceeded its limit of {limits.max_steps} steps."
    )
    await emit_event(
        event_handler,
        make_event(
            "run.failed",
            execution_id,
            duration_ms=(perf_counter() - run_started_at) * 1000,
            outcome="failure",
            error_type=type(error).__name__,
        ),
    )
    raise error
