import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import pytest

from intermediate_agentic_harness import (
    HarnessEvent,
    Message,
    ModelResponse,
    ModelUsage,
    Principal,
    RetryPolicy,
    ToolCall,
    ToolSpec,
    ToolResultMessage,
    TransientOperationError,
    UserMessage,
    create_demo_tools,
    run_agent,
)


class GoldenEvaluation(TypedDict):
    request: str
    tool_query: str
    expected_tool: str
    expected_answer: str


class OfflineProviderAdapter:
    def __init__(self, tool_query: str) -> None:
        self._tool_query = tool_query
        self.selected_tools: list[str] = []
        self.request_count = 0

    async def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        self.request_count += 1
        assert all(isinstance(tool, ToolSpec) for tool in available_tools)

        tool_result = next(
            (
                message
                for message in reversed(messages)
                if isinstance(message, ToolResultMessage)
            ),
            None,
        )
        if tool_result is None:
            assert any(isinstance(message, UserMessage) for message in messages)
            assert any(tool.name == "search_notes" for tool in available_tools)
            self.selected_tools.append("search_notes")
            return ModelResponse(
                tool_calls=(
                    ToolCall(
                        "offline-call-1",
                        "search_notes",
                        {"query": self._tool_query},
                    ),
                ),
                finish_reason="tool_calls",
                usage=ModelUsage(12, 4, 16),
                provider_request_id="offline-request-1",
            )

        return ModelResponse(
            content=tool_result.content,
            finish_reason="stop",
            usage=ModelUsage(18, 8, 26),
            provider_request_id="offline-request-2",
        )


def _golden_evaluations() -> list[GoldenEvaluation]:
    path = Path(__file__).with_name("golden_evaluations.json")
    values = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(values, list)
    return values


@pytest.mark.parametrize("case", _golden_evaluations())
def test_offline_provider_contract_and_golden_answers(
    case: GoldenEvaluation,
) -> None:
    async def run_case() -> tuple[str, OfflineProviderAdapter, list[HarnessEvent]]:
        adapter = OfflineProviderAdapter(case["tool_query"])
        events: list[HarnessEvent] = []

        async def record(event: HarnessEvent) -> None:
            events.append(event)

        answer = await run_agent(
            case["request"],
            adapter,
            create_demo_tools(),
            principal=Principal("evaluation-user", frozenset({"notes:read"})),
            event_handler=record,
        )
        return answer, adapter, events

    answer, adapter, events = asyncio.run(run_case())
    assert case["expected_answer"] in answer
    assert adapter.selected_tools == [case["expected_tool"]]
    assert adapter.request_count == 2

    model_events = [event for event in events if event.event_type == "model.completed"]
    assert len(model_events) == 2
    assert model_events[0].finish_reason == "tool_calls"
    assert model_events[0].input_tokens == 12
    assert model_events[0].output_tokens == 4
    assert model_events[0].total_tokens == 16
    assert model_events[0].provider_request_id == "offline-request-1"
    assert model_events[1].finish_reason == "stop"
    assert model_events[1].provider_request_id == "offline-request-2"


def test_model_usage_rejects_inconsistent_counts() -> None:
    with pytest.raises(ValueError, match="total_tokens must equal"):
        ModelUsage(input_tokens=2, output_tokens=3, total_tokens=4)


def test_model_response_rejects_invalid_provider_metadata() -> None:
    with pytest.raises(ValueError, match="finish_reason"):
        ModelResponse(content="answer", finish_reason="vendor-specific")
    with pytest.raises(ValueError, match="provider_request_id"):
        ModelResponse(content="answer", provider_request_id=" ")


def test_provider_adapter_transient_failure_is_retried_and_observed() -> None:
    class FlakyProviderAdapter:
        def __init__(self) -> None:
            self.attempts = 0

        async def complete(
            self,
            messages: Sequence[Message],
            available_tools: Sequence[ToolSpec],
        ) -> ModelResponse:
            self.attempts += 1
            if self.attempts == 1:
                raise TransientOperationError("temporary provider outage")
            return ModelResponse(
                content="recovered",
                finish_reason="stop",
                usage=ModelUsage(3, 2, 5),
                provider_request_id="recovered-request",
            )

    async def run_case() -> tuple[str, FlakyProviderAdapter, list[HarnessEvent]]:
        adapter = FlakyProviderAdapter()
        events: list[HarnessEvent] = []

        async def record(event: HarnessEvent) -> None:
            events.append(event)

        answer = await run_agent(
            "question",
            adapter,
            {},
            principal=Principal("evaluation-user", frozenset()),
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
            event_handler=record,
        )
        return answer, adapter, events

    answer, adapter, events = asyncio.run(run_case())
    model_event = next(
        event for event in events if event.event_type == "model.completed"
    )
    assert answer == "recovered"
    assert adapter.attempts == 2
    assert model_event.attempts == 2
    assert model_event.provider_request_id == "recovered-request"
