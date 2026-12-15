from typing import cast

import pytest

from toy_agentic_harness.demo_model import DemoModel
from toy_agentic_harness.harness import execute_tool, run_agent
from toy_agentic_harness.models import ModelResponse, Tool, ToolCall
from toy_agentic_harness.tools import create_demo_tools


def test_demo_model_uses_tool_and_returns_result() -> None:
    answer = run_agent(
        "When is version 2.4 planned?",
        model=DemoModel(),
        available_tools=create_demo_tools(),
    )

    assert answer == "According to the notes: Version 2.4 is planned for 2026-09-10."


def test_execute_tool_rejects_unknown_tool() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool(ToolCall("not_allowed", {}), create_demo_tools())


def test_execute_tool_rejects_unexpected_arguments() -> None:
    with pytest.raises(ValueError, match="requires exactly"):
        execute_tool(
            ToolCall("search_notes", {"query": "2.4", "extra": "value"}),
            create_demo_tools(),
        )


def test_execute_tool_rejects_non_string_arguments() -> None:
    call = ToolCall(
        "search_notes",
        cast(dict[str, str], {"query": 2}),
    )

    with pytest.raises(ValueError, match="must be strings"):
        execute_tool(call, create_demo_tools())


def test_run_agent_requires_positive_step_limit() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_agent("question", DemoModel(), create_demo_tools(), max_steps=0)


def test_run_agent_fails_when_model_exceeds_step_limit() -> None:
    class ToolCallingModel:
        def complete(self, messages, available_tools):
            return ModelResponse(
                tool_call=ToolCall("search_notes", {"query": "2.4"})
            )

    with pytest.raises(RuntimeError, match="exceeded its limit"):
        run_agent(
            "question",
            ToolCallingModel(),
            create_demo_tools(),
            max_steps=1,
        )


def test_run_agent_rejects_ambiguous_model_response() -> None:
    class AmbiguousModel:
        def complete(self, messages, available_tools):
            return ModelResponse(
                content="answer",
                tool_call=ToolCall("search_notes", {"query": "2.4"}),
            )

    with pytest.raises(RuntimeError, match="both an answer and a tool call"):
        run_agent("question", AmbiguousModel(), create_demo_tools())


def test_tool_registry_contains_expected_schema() -> None:
    tool = create_demo_tools()["search_notes"]

    assert tool.required_arguments == frozenset({"query"})
    assert tool.run({"query": "When is version 2.4 planned?"}) == (
        "Version 2.4 is planned for 2026-09-10."
    )
