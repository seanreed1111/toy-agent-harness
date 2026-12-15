import asyncio
from collections.abc import Awaitable, Mapping
from typing import cast

import pytest

from intermediate_agentic_harness import (
    AssistantMessage,
    AssistantToolCallMessage,
    ApprovalHandler,
    ApprovalDeniedError,
    ApprovalRequiredError,
    AuthorizationDeniedError,
    DemoModel,
    ExecutionLimitExceededError,
    ExecutionLimits,
    ExecutionTimeoutError,
    JsonValue,
    Model,
    ModelResponse,
    PermanentOperationError,
    Principal,
    RetryPolicy,
    SystemMessage,
    Tool,
    ToolCall,
    ToolRunner,
    ToolResultMessage,
    ToolSpec,
    TransientOperationError,
    UserMessage,
    create_demo_tools,
    execute_tool,
    messages_from_json,
    messages_to_json,
    run_agent,
    validate_tool_registry,
)
from intermediate_agentic_harness.reliability import retry_operation


def _run(coro: Awaitable[str]) -> str:
    return asyncio.run(coro)


TEST_PRINCIPAL = Principal("test-user", frozenset())


def _run_agent(
    user_request: str,
    model: Model,
    available_tools: Mapping[str, Tool],
    *,
    principal: Principal = TEST_PRINCIPAL,
    limits: ExecutionLimits = ExecutionLimits(),
    approval_handler: ApprovalHandler | None = None,
    retry_policy: RetryPolicy = RetryPolicy(),
    idempotency_key: str | None = None,
) -> Awaitable[str]:
    return run_agent(
        user_request,
        model,
        available_tools,
        principal=principal,
        limits=limits,
        approval_handler=approval_handler,
        retry_policy=retry_policy,
        idempotency_key=idempotency_key,
    )


def _execute_tool(
    call: ToolCall,
    available_tools: Mapping[str, Tool],
    *,
    principal: Principal = TEST_PRINCIPAL,
    approval_handler: ApprovalHandler | None = None,
    retry_policy: RetryPolicy = RetryPolicy(),
    idempotency_key: str | None = None,
) -> Awaitable[str]:
    return execute_tool(
        call,
        available_tools,
        principal=principal,
        approval_handler=approval_handler,
        retry_policy=retry_policy,
        idempotency_key=idempotency_key,
    )


def _echo_tool(name: str = "echo") -> Tool:
    async def echo(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        value = arguments["value"]
        assert isinstance(value, str)
        return value

    return Tool(
        spec=ToolSpec(
            name=name,
            description="Echo a string.",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        ),
        run=echo,
        required_capabilities=frozenset(),
        requires_approval=False,
        supports_idempotency=False,
    )


def _tool_with_run(
    run: ToolRunner,
    *,
    name: str = "echo",
    required_capabilities: frozenset[str] = frozenset(),
    requires_approval: bool = False,
    supports_idempotency: bool = False,
) -> Tool:
    return Tool(
        spec=_echo_tool(name).spec,
        run=run,
        required_capabilities=required_capabilities,
        requires_approval=requires_approval,
        supports_idempotency=supports_idempotency,
    )


def test_demo_model_preserves_toy_round_trip_behavior() -> None:
    answer = _run(
        _run_agent(
            "When is version 2.4 planned?",
            model=DemoModel(),
            available_tools=create_demo_tools(),
            principal=Principal("demo-user", frozenset({"notes:read"})),
        )
    )

    assert answer == "According to the notes: Version 2.4 is planned for 2026-09-10."


def test_typed_messages_round_trip_through_json() -> None:
    messages = [
        SystemMessage("system"),
        UserMessage("question"),
        AssistantMessage("answer"),
        AssistantToolCallMessage(
            (
                ToolCall(
                    call_id="call-1",
                    name="echo",
                    arguments={"value": "first"},
                ),
                ToolCall(
                    call_id="call-2",
                    name="echo",
                    arguments={"value": "second"},
                ),
            )
        ),
        ToolResultMessage("call-1", "echo", "first"),
    ]

    assert messages_from_json(messages_to_json(messages)) == messages


def test_tool_spec_round_trips_as_provider_neutral_json() -> None:
    spec = _echo_tool().spec

    assert ToolSpec.from_dict(spec.to_dict()) == spec


def test_tool_spec_requires_object_arguments() -> None:
    with pytest.raises(ValueError, match="must describe a JSON object"):
        ToolSpec(
            name="invalid",
            description="Not an argument object.",
            input_schema={"type": "string"},
        )


def test_model_response_requires_exactly_one_response_form() -> None:
    with pytest.raises(ValueError, match="either content or tool calls"):
        ModelResponse()
    with pytest.raises(ValueError, match="either content or tool calls"):
        ModelResponse(
            content="answer",
            tool_calls=(ToolCall("call-1", "echo", {"value": "text"}),),
        )


def test_message_deserialization_rejects_role_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="invalid shape"):
        messages_from_json('[{"role":"tool","content":"unlinked result"}]')


def test_schema_rejects_bad_types_and_extras_before_execution() -> None:
    was_called = False

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal was_called
        was_called = True
        return "unexpected"

    tool = Tool(
        spec=ToolSpec(
            name="typed",
            description="Accept one string.",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        ),
        run=run,
        required_capabilities=frozenset(),
        requires_approval=False,
        supports_idempotency=False,
    )

    with pytest.raises(ValueError, match="must be a JSON string"):
        _run(
            _execute_tool(
                ToolCall("call-1", "typed", {"value": 7}),
                {"typed": tool},
            )
        )
    assert not was_called

    with pytest.raises(ValueError, match="unexpected properties"):
        _run(
            _execute_tool(
                ToolCall("call-2", "typed", {"value": "ok", "extra": "no"}),
                {"typed": tool},
            )
        )
    assert not was_called


def test_tool_registry_key_must_match_spec_name_before_model_call() -> None:
    class UnusedModel:
        async def complete(self, messages, available_tools):
            pytest.fail("Registry validation must happen before model execution.")

    with pytest.raises(ValueError, match="does not match tool name"):
        _run(_run_agent("question", UnusedModel(), {"wrong": _echo_tool("echo")}))


def test_tool_registry_rejects_non_callable_executor_before_model_call() -> None:
    class UnusedModel:
        async def complete(self, messages, available_tools):
            pytest.fail("Registry validation must happen before model execution.")

    tool = _echo_tool()
    invalid_tool = Tool(
        spec=tool.spec,
        run=cast(ToolRunner, None),
        required_capabilities=tool.required_capabilities,
        requires_approval=tool.requires_approval,
        supports_idempotency=tool.supports_idempotency,
    )

    with pytest.raises(ValueError, match="non-callable executor"):
        _run(_run_agent("question", UnusedModel(), {"echo": invalid_tool}))


def test_tool_registry_rejects_synchronous_executor() -> None:
    tool = _echo_tool()
    sync_tool = Tool(
        spec=tool.spec,
        run=cast(
            ToolRunner,
            lambda arguments, *, idempotency_key: "not async",
        ),
        required_capabilities=frozenset(),
        requires_approval=False,
        supports_idempotency=False,
    )

    with pytest.raises(ValueError, match="must be asynchronous"):
        validate_tool_registry({"echo": sync_tool})


def test_tool_registry_rejects_executor_without_idempotency_keyword() -> None:
    async def old_signature(arguments: dict[str, JsonValue]) -> str:
        return "legacy"

    tool = _tool_with_run(
        cast(ToolRunner, old_signature),
    )
    with pytest.raises(ValueError, match="must accept an idempotency_key keyword"):
        validate_tool_registry({"echo": tool})


def test_model_cannot_mutate_the_registry_schema_through_its_copy() -> None:
    was_called = False

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal was_called
        was_called = True
        return "unexpected"

    tool = _tool_with_run(run)

    class MutatingModel:
        async def complete(self, messages, available_tools):
            available_tools[0].input_schema["properties"]["value"]["type"] = (
                "number"
            )
            return ModelResponse(
                tool_calls=(ToolCall("call-1", "echo", {"value": 7}),)
            )

    with pytest.raises(ValueError, match="must be a JSON string"):
        _run(_run_agent("question", MutatingModel(), {"echo": tool}))
    assert not was_called


def test_multiple_tool_calls_keep_result_ids_correlated() -> None:
    class TwoCallModel:
        async def complete(self, messages, available_tools):
            if len(messages) == 2:
                return ModelResponse(
                    tool_calls=(
                        ToolCall("call-1", "echo", {"value": "first"}),
                        ToolCall("call-2", "echo", {"value": "second"}),
                    )
                )
            tool_results = [
                message
                for message in messages
                if isinstance(message, ToolResultMessage)
            ]
            assert [
                (message.tool_call_id, message.content) for message in tool_results
            ] == [("call-1", "first"), ("call-2", "second")]
            return ModelResponse(content="done")

    assert _run(_run_agent("question", TwoCallModel(), {"echo": _echo_tool()})) == (
        "done"
    )


def test_execute_tool_rejects_unknown_tool() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        _run(_execute_tool(ToolCall("call-1", "missing", {}), create_demo_tools()))


def test_model_retries_transient_failures_and_returns_on_recovery() -> None:
    attempts = 0

    class FlakyModel:
        async def complete(self, messages, available_tools):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TransientOperationError("temporary provider failure")
            return ModelResponse(content="recovered")

    answer = _run(
        _run_agent(
            "question",
            FlakyModel(),
            {},
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
    )

    assert answer == "recovered"
    assert attempts == 2


def test_model_retry_receives_unchanged_input_after_mutating_failure() -> None:
    attempts = 0

    class MutatingFlakyModel:
        async def complete(self, messages, available_tools):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                messages.clear()
                available_tools.clear()
                raise TransientOperationError("temporary provider failure")
            assert len(messages) == 2
            assert any(
                isinstance(message, UserMessage) and message.content == "question"
                for message in messages
            )
            return ModelResponse(content="recovered")

    answer = _run(
        _run_agent(
            "question",
            MutatingFlakyModel(),
            {},
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
    )

    assert answer == "recovered"
    assert attempts == 2


@pytest.mark.parametrize(
    "error_type",
    [PermanentOperationError, ValueError],
)
def test_model_does_not_retry_permanent_or_unclassified_failures(
    error_type: type[Exception],
) -> None:
    attempts = 0

    class FailingModel:
        async def complete(self, messages, available_tools):
            nonlocal attempts
            attempts += 1
            raise error_type("failure")

    with pytest.raises(error_type):
        _run(
            _run_agent(
                "question",
                FailingModel(),
                {},
                retry_policy=RetryPolicy(max_attempts=3),
            )
        )
    assert attempts == 1


def test_model_retry_attempt_limit_is_enforced() -> None:
    attempts = 0

    class AlwaysTransientModel:
        async def complete(self, messages, available_tools):
            nonlocal attempts
            attempts += 1
            raise TransientOperationError("temporary provider failure")

    with pytest.raises(TransientOperationError):
        _run(
            _run_agent(
                "question",
                AlwaysTransientModel(),
                {},
                retry_policy=RetryPolicy(
                    max_attempts=2,
                    initial_delay_seconds=0,
                    max_delay_seconds=0,
                ),
            )
        )
    assert attempts == 2


def test_retry_backoff_doubles_and_stops_at_configured_cap(monkeypatch) -> None:
    delays: list[float] = []
    attempts = 0

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    async def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise TransientOperationError("temporary failure")
        return "recovered"

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    result = asyncio.run(
        retry_operation(
            operation,
            RetryPolicy(
                max_attempts=4,
                initial_delay_seconds=0.01,
                max_delay_seconds=0.015,
            ),
            safe_to_retry=True,
        )
    )

    assert result == "recovered"
    assert delays == [0.01, 0.015, 0.015]


def test_idempotent_tool_reuses_key_for_transient_retry() -> None:
    received_keys: list[str | None] = []

    async def flaky_tool(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        received_keys.append(idempotency_key)
        if len(received_keys) == 1:
            raise TransientOperationError("temporary tool failure")
        return "recovered"

    tool = _tool_with_run(flaky_tool, supports_idempotency=True)
    result = _run(
        _execute_tool(
            ToolCall("call-1", "echo", {"value": "text"}),
            {"echo": tool},
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
            idempotency_key="request-42",
        )
    )

    assert result == "recovered"
    assert len(received_keys) == 2
    assert received_keys[0] is not None
    assert received_keys[0] == received_keys[1]
    assert len(received_keys[0]) == 64


def test_agent_tool_retry_reuses_a_call_scoped_idempotency_key() -> None:
    received_keys: list[str | None] = []

    async def flaky_tool(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        received_keys.append(idempotency_key)
        if len(received_keys) == 1:
            raise TransientOperationError("temporary tool failure")
        return "tool result"

    tool = _tool_with_run(flaky_tool, supports_idempotency=True)

    class ToolThenAnswerModel:
        async def complete(self, messages, available_tools):
            if not any(isinstance(message, ToolResultMessage) for message in messages):
                return ModelResponse(
                    tool_calls=(ToolCall("call-1", "echo", {"value": "text"}),)
                )
            return ModelResponse(content="done")

    answer = _run(
        _run_agent(
            "question",
            ToolThenAnswerModel(),
            {"echo": tool},
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
            idempotency_key="agent-request-42",
        )
    )

    assert answer == "done"
    assert len(received_keys) == 2
    assert received_keys[0] is not None
    assert received_keys[0] == received_keys[1]


@pytest.mark.parametrize(
    ("supports_idempotency", "request_key"),
    [(False, "request-42"), (True, None)],
)
def test_tool_retry_requires_idempotency_support_and_caller_key(
    supports_idempotency: bool,
    request_key: str | None,
) -> None:
    attempts = 0
    received_keys: list[str | None] = []

    async def failing_tool(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal attempts
        attempts += 1
        received_keys.append(idempotency_key)
        raise TransientOperationError("temporary tool failure")

    tool = _tool_with_run(
        failing_tool,
        supports_idempotency=supports_idempotency,
    )
    with pytest.raises(TransientOperationError):
        _run(
            _execute_tool(
                ToolCall("call-1", "echo", {"value": "text"}),
                {"echo": tool},
                retry_policy=RetryPolicy(
                    max_attempts=3,
                    initial_delay_seconds=0,
                    max_delay_seconds=0,
                ),
                idempotency_key=request_key,
            )
        )

    assert attempts == 1
    assert received_keys == [None]


def test_missing_capability_denies_tool_before_execution() -> None:
    was_called = False

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal was_called
        was_called = True
        return "unexpected"

    tool = _tool_with_run(
        run,
        required_capabilities=frozenset({"notes:write"}),
    )

    class ToolModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(ToolCall("call-1", "echo", {"value": "text"}),)
            )

    call = ToolCall("call-1", "echo", {"value": "text"})
    with pytest.raises(AuthorizationDeniedError, match="notes:write"):
        _run(_execute_tool(call, {"echo": tool}))
    assert not was_called

    with pytest.raises(AuthorizationDeniedError, match="notes:write"):
        _run(_run_agent("question", ToolModel(), {"echo": tool}))
    assert not was_called


def test_approval_is_required_and_denial_does_not_execute_direct_tool() -> None:
    was_called = False

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal was_called
        was_called = True
        return "unexpected"

    tool = _tool_with_run(
        run,
        required_capabilities=frozenset({"notes:write"}),
        requires_approval=True,
    )
    call = ToolCall("call-1", "echo", {"value": "text"})
    principal = Principal("writer", frozenset({"notes:write"}))

    with pytest.raises(ApprovalRequiredError, match="requires an approval handler"):
        _run(_execute_tool(call, {"echo": tool}, principal=principal))
    assert not was_called

    async def deny(principal, spec, requested_call):
        return False

    with pytest.raises(ApprovalDeniedError, match="Approval was denied"):
        _run(
            _execute_tool(
                call,
                {"echo": tool},
                principal=principal,
                approval_handler=deny,
            )
        )
    assert not was_called


def test_approved_tool_gets_only_an_isolated_argument_copy() -> None:
    received_arguments: list[str] = []

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        value = arguments["value"]
        assert isinstance(value, str)
        received_arguments.append(value)
        arguments["value"] = "tool mutation"
        return value

    tool = _tool_with_run(
        run,
        required_capabilities=frozenset({"notes:write"}),
        requires_approval=True,
    )
    call = ToolCall("call-1", "echo", {"value": "approved value"})
    principal = Principal("writer", frozenset({"notes:write"}))
    approvals: list[str] = []

    async def approve(approved_principal, spec, requested_call):
        approvals.append(approved_principal.principal_id)
        assert spec.name == "echo"
        requested_call.arguments["value"] = "approval mutation"
        return True

    result = _run(
        _execute_tool(
            call,
            {"echo": tool},
            principal=principal,
            approval_handler=approve,
        )
    )

    assert result == "approved value"
    assert received_arguments == ["approved value"]
    assert approvals == ["writer"]
    assert call.arguments == {"value": "approved value"}


def test_denied_call_in_batch_prevents_all_tool_execution() -> None:
    executed: list[str] = []

    async def run_public(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        executed.append("public")
        return "public result"

    async def run_private(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        executed.append("private")
        return "private result"

    tools = {
        "public": _tool_with_run(run_public, name="public"),
        "private": _tool_with_run(
            run_private,
            name="private",
            required_capabilities=frozenset({"private:read"}),
        ),
    }

    class TwoCallModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(
                    ToolCall("call-1", "public", {"value": "one"}),
                    ToolCall("call-2", "private", {"value": "two"}),
                )
            )

    with pytest.raises(AuthorizationDeniedError, match="private:read"):
        _run(_run_agent("question", TwoCallModel(), tools))
    assert executed == []


def test_user_input_limit_uses_utf8_bytes_and_rejects_before_model_call() -> None:
    class AnswerModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(content="accepted")

    limits = ExecutionLimits(max_user_input_bytes=2)
    assert _run(_run_agent("é", AnswerModel(), {}, limits=limits)) == "accepted"


def test_user_input_over_limit_is_rejected_before_model_call() -> None:
    class UnusedModel:
        async def complete(self, messages, available_tools):
            pytest.fail("An oversized request must be rejected before model execution.")

    with pytest.raises(ExecutionLimitExceededError, match="User request"):
        _run(
            _run_agent(
                "éé",
                UnusedModel(),
                {},
                limits=ExecutionLimits(max_user_input_bytes=3),
            )
        )


def test_tool_call_budget_rejects_a_whole_batch_before_dispatch() -> None:
    calls = 0

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal calls
        calls += 1
        return "result"

    tool = _tool_with_run(run)

    class TwoCallModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(
                    ToolCall("call-1", "echo", {"value": "first"}),
                    ToolCall("call-2", "echo", {"value": "second"}),
                )
            )

    with pytest.raises(ExecutionLimitExceededError, match="tool calls"):
        _run(
            _run_agent(
                "question",
                TwoCallModel(),
                {"echo": tool},
                limits=ExecutionLimits(max_tool_calls=1),
            )
        )
    assert calls == 0


def test_combined_tool_argument_size_is_bounded_before_dispatch() -> None:
    calls = 0

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal calls
        calls += 1
        return "result"

    tool = _tool_with_run(run)

    class TwoCallModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(
                    ToolCall("call-1", "echo", {"value": "first"}),
                    ToolCall("call-2", "echo", {"value": "second"}),
                )
            )

    with pytest.raises(ExecutionLimitExceededError, match="Combined tool arguments"):
        _run(
            _run_agent(
                "question",
                TwoCallModel(),
                {"echo": tool},
                limits=ExecutionLimits(max_tool_arguments_bytes=20),
            )
        )
    assert calls == 0


def test_model_response_size_is_bounded_before_tool_dispatch() -> None:
    calls = 0

    async def run(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        nonlocal calls
        calls += 1
        return "result"

    tool = _tool_with_run(run)

    class LargeCallIdModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(
                    ToolCall("x" * 100, "echo", {"value": "small"}),
                )
            )

    with pytest.raises(ExecutionLimitExceededError, match="Model response"):
        _run(
            _run_agent(
                "question",
                LargeCallIdModel(),
                {"echo": tool},
                limits=ExecutionLimits(max_model_response_bytes=64),
            )
        )
    assert calls == 0


def test_tool_result_and_model_answer_sizes_are_bounded() -> None:
    class ToolModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(ToolCall("call-1", "echo", {"value": "four"}),)
            )

    with pytest.raises(ExecutionLimitExceededError, match="Tool result"):
        _run(
            _run_agent(
                "question",
                ToolModel(),
                {"echo": _echo_tool()},
                limits=ExecutionLimits(max_tool_result_bytes=3),
            )
        )

    class AnswerModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(content="four")

    with pytest.raises(ExecutionLimitExceededError, match="Model answer"):
        _run(
            _run_agent(
                "question",
                AnswerModel(),
                {},
                limits=ExecutionLimits(max_answer_bytes=3),
            )
        )


def test_model_timeout_raises_typed_failure_and_cancels_model() -> None:
    started = asyncio.Event()
    cancelled: list[bool] = []

    class HangingModel:
        async def complete(self, messages, available_tools):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

    with pytest.raises(ExecutionTimeoutError, match="Agent execution"):
        _run(
            _run_agent(
                "question",
                HangingModel(),
                {},
                limits=ExecutionLimits(timeout_seconds=0.01),
            )
        )
    assert started.is_set()
    assert cancelled == [True]


def test_tool_timeout_raises_typed_failure_and_cancels_tool() -> None:
    cancelled: list[bool] = []

    async def hanging_tool(
        arguments: dict[str, JsonValue],
        *,
        idempotency_key: str | None,
    ) -> str:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    tool = _tool_with_run(hanging_tool)

    class ToolModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(ToolCall("call-1", "echo", {"value": "text"}),)
            )

    with pytest.raises(ExecutionTimeoutError, match="Agent execution"):
        _run(
            _run_agent(
                "question",
                ToolModel(),
                {"echo": tool},
                limits=ExecutionLimits(timeout_seconds=0.01),
            )
        )
    assert cancelled == [True]


def test_external_cancellation_propagates_and_cancels_model() -> None:
    cancelled: list[bool] = []
    started = asyncio.Event()

    class HangingModel:
        async def complete(self, messages, available_tools):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

    async def cancel_run() -> None:
        task = asyncio.create_task(_run_agent("question", HangingModel(), {}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_run())
    assert cancelled == [True]


def test_step_budget_is_separate_from_tool_call_budget() -> None:
    class ToolLoopModel:
        async def complete(self, messages, available_tools):
            return ModelResponse(
                tool_calls=(
                    ToolCall(f"call-{len(messages)}", "echo", {"value": "text"}),
                )
            )

    with pytest.raises(ExecutionLimitExceededError, match="steps"):
        _run(
            _run_agent(
                "question",
                ToolLoopModel(),
                {"echo": _echo_tool()},
                limits=ExecutionLimits(max_steps=1, max_tool_calls=2),
            )
        )
