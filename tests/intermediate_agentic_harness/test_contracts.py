from collections.abc import Callable
from typing import cast

import pytest

from intermediate_agentic_harness import (
    AssistantMessage,
    AssistantToolCallMessage,
    DemoModel,
    JsonValue,
    ModelResponse,
    SystemMessage,
    Tool,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
    create_demo_tools,
    execute_tool,
    messages_from_json,
    messages_to_json,
    run_agent,
    validate_tool_registry,
)


def _echo_tool(name: str = "echo") -> Tool:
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
        run=lambda arguments: arguments["value"],
    )


def test_demo_model_preserves_toy_round_trip_behavior() -> None:
    answer = run_agent(
        "When is version 2.4 planned?",
        model=DemoModel(),
        available_tools=create_demo_tools(),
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

    def run(arguments: dict[str, JsonValue]) -> str:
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
    )

    with pytest.raises(ValueError, match="must be a JSON string"):
        execute_tool(ToolCall("call-1", "typed", {"value": 7}), {"typed": tool})
    assert not was_called

    with pytest.raises(ValueError, match="unexpected properties"):
        execute_tool(
            ToolCall("call-2", "typed", {"value": "ok", "extra": "no"}),
            {"typed": tool},
        )
    assert not was_called


def test_tool_registry_key_must_match_spec_name_before_model_call() -> None:
    class UnusedModel:
        def complete(self, messages, available_tools):
            pytest.fail("Registry validation must happen before model execution.")

    with pytest.raises(ValueError, match="does not match tool name"):
        run_agent("question", UnusedModel(), {"wrong": _echo_tool("echo")})


def test_tool_registry_rejects_non_callable_executor_before_model_call() -> None:
    class UnusedModel:
        def complete(self, messages, available_tools):
            pytest.fail("Registry validation must happen before model execution.")

    tool = _echo_tool()
    invalid_tool = Tool(
        spec=tool.spec,
        run=cast(Callable[[dict[str, JsonValue]], str], None),
    )

    with pytest.raises(ValueError, match="non-callable executor"):
        run_agent("question", UnusedModel(), {"echo": invalid_tool})


def test_model_cannot_mutate_the_registry_schema_through_its_copy() -> None:
    was_called = False

    def run(arguments: dict[str, JsonValue]) -> str:
        nonlocal was_called
        was_called = True
        return "unexpected"

    tool = Tool(spec=_echo_tool().spec, run=run)

    class MutatingModel:
        def complete(self, messages, available_tools):
            available_tools[0].input_schema["properties"]["value"]["type"] = "number"
            return ModelResponse(
                tool_calls=(ToolCall("call-1", "echo", {"value": 7}),)
            )

    with pytest.raises(ValueError, match="must be a JSON string"):
        run_agent("question", MutatingModel(), {"echo": tool})
    assert not was_called


def test_multiple_tool_calls_keep_result_ids_correlated() -> None:
    class TwoCallModel:
        def complete(self, messages, available_tools):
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

    assert run_agent("question", TwoCallModel(), {"echo": _echo_tool()}) == "done"


def test_execute_tool_rejects_unknown_tool() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool(ToolCall("call-1", "missing", {}), create_demo_tools())
