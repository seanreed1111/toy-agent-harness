"""Offline end-to-end tests: run_agent + OpenAIResponsesModel + a fake client."""

import asyncio

import pytest

openai = pytest.importorskip("openai")
from openai_fakes import (
    REQUEST,
    call,
    make_response,
    message,
    status_error,
    text,
)

from intermediate_agentic_harness.execution import ExecutionLimits
from intermediate_agentic_harness.harness import run_agent
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    OpenAIResponsesModel,
)
from intermediate_agentic_harness.policy import AuthorizationDeniedError, Principal
from intermediate_agentic_harness.reliability import (
    PermanentOperationError,
    RetryPolicy,
)
from intermediate_agentic_harness.tools import create_demo_tools

READER = Principal("local-evaluation", frozenset({"notes:read"}))
NOBODY = Principal("nobody", frozenset({"other:cap"}))
FAST = RetryPolicy(max_attempts=3, initial_delay_seconds=0.0, max_delay_seconds=0.0)


class ScriptedResponses:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class ScriptedClient:
    def __init__(self, steps):
        self.responses = ScriptedResponses(steps)


def run_with(steps, *, principal=READER, request="When is version 2.4 planned?"):
    client = ScriptedClient(steps)
    model = OpenAIResponsesModel(OpenAIResponsesConfig(), client)
    events = []

    async def handler(event):
        events.append(event)

    async def go():
        return await run_agent(
            request,
            model=model,
            available_tools=create_demo_tools(),
            principal=principal,
            limits=ExecutionLimits(timeout_seconds=30),
            retry_policy=FAST,
            event_handler=handler,
        )

    return client, events, go


def types(events):
    return [event.event_type for event in events]


def test_two_turn_cycle_event_sequence_and_replay():
    client, events, go = run_with(
        [
            make_response([call("call_1", arguments='{"query": "version 2.4"}')]),
            make_response([message(text("It is 2026-09-10."))]),
        ]
    )
    assert asyncio.run(go()) == "It is 2026-09-10."
    assert types(events) == [
        "run.started",
        "model.completed",
        "policy.allowed",
        "tool.started",
        "tool.completed",
        "model.completed",
        "run.completed",
    ]
    assert [e.finish_reason for e in events if e.event_type == "model.completed"] == [
        "tool_calls",
        "stop",
    ]
    second = client.responses.calls[1]["input"]
    assert {
        "type": "function_call",
        "call_id": "call_1",
        "name": "search_notes",
        "arguments": '{"query": "version 2.4"}',
    } in second
    outputs = [i for i in second if i.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outputs] == ["call_1"]
    assert "2026-09-10" in outputs[0]["output"]
    assert all(c["store"] is False for c in client.responses.calls)


def test_tool_without_capability_is_denied_before_start():
    _, events, go = run_with(
        [make_response([call("call_1", arguments='{"query": "version 2.4"}')])],
        principal=NOBODY,
    )
    with pytest.raises(AuthorizationDeniedError):
        asyncio.run(go())
    assert "policy.denied" in types(events)
    assert "tool.started" not in types(events)


@pytest.mark.parametrize(
    "item",
    [
        call("call_1", name="no_such_tool", arguments='{"query": "x"}'),
        call("call_1", arguments='{"wrong": 1}'),
        call("call_1", arguments='{"query": 5}'),
    ],
)
def test_unknown_tool_or_invalid_arguments_fail_before_tool_start(item):
    _, events, go = run_with([make_response([item])])
    with pytest.raises(ValueError):
        asyncio.run(go())
    assert "tool.started" not in types(events)


def test_timeout_then_success_retries_once():
    _, events, go = run_with(
        [
            openai.APITimeoutError(REQUEST),
            make_response([message(text("done"))]),
        ]
    )
    assert asyncio.run(go()) == "done"
    completed = [e for e in events if e.event_type == "model.completed"]
    assert [e.attempts for e in completed] == [2]


def test_insufficient_quota_is_not_retried():
    client, events, go = run_with(
        [status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"})]
    )
    with pytest.raises(PermanentOperationError):
        asyncio.run(go())
    assert len(client.responses.calls) == 1
    failed = [e for e in events if e.outcome == "error" or e.error_type]
    assert failed and all((e.attempts or 1) == 1 for e in failed)
