from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, TypeAlias


EventType: TypeAlias = Literal[
    "run.started",
    "model.completed",
    "model.failed",
    "policy.allowed",
    "policy.denied",
    "tool.started",
    "tool.completed",
    "tool.failed",
    "run.completed",
    "run.failed",
]
EventOutcome: TypeAlias = Literal[
    "allowed",
    "denied",
    "success",
    "failure",
    "cancelled",
]


@dataclass(frozen=True, slots=True)
class HarnessEvent:
    event_type: EventType
    run_id: str
    occurred_at: datetime
    step: int | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    duration_ms: float | None = None
    input_bytes: int | None = None
    output_bytes: int | None = None
    attempts: int | None = None
    outcome: EventOutcome | None = None
    error_type: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        if self.event_type not in {
            "run.started",
            "model.completed",
            "model.failed",
            "policy.allowed",
            "policy.denied",
            "tool.started",
            "tool.completed",
            "tool.failed",
            "run.completed",
            "run.failed",
        }:
            raise ValueError("event_type is not a supported lifecycle event.")
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        if not isinstance(self.occurred_at, datetime) or self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware.")
        if self.step is not None and (
            isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0
        ):
            raise ValueError("step must be a non-negative integer.")
        for name in (
            "input_bytes",
            "output_bytes",
            "input_tokens",
            "output_tokens",
            "total_tokens",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer.")
        token_counts = (
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
        )
        if any(value is not None for value in token_counts):
            if not all(value is not None for value in token_counts):
                raise ValueError("Token counts must be supplied together.")
            if self.total_tokens != self.input_tokens + self.output_tokens:
                raise ValueError(
                    "total_tokens must equal input_tokens plus output_tokens."
                )
        if self.attempts is not None and (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or self.attempts < 1
        ):
            raise ValueError("attempts must be a positive integer.")
        if self.duration_ms is not None and (
            isinstance(self.duration_ms, bool)
            or not isinstance(self.duration_ms, (int, float))
            or not math.isfinite(self.duration_ms)
            or self.duration_ms < 0
        ):
            raise ValueError("duration_ms must be finite and non-negative.")
        if self.tool_call_id is not None and (
            not isinstance(self.tool_call_id, str) or not self.tool_call_id
        ):
            raise ValueError("tool_call_id must not be empty.")
        if self.tool_name is not None and (
            not isinstance(self.tool_name, str) or not self.tool_name
        ):
            raise ValueError("tool_name must not be empty.")
        if self.error_type is not None and (
            not isinstance(self.error_type, str) or not self.error_type
        ):
            raise ValueError("error_type must not be empty.")
        if self.finish_reason is not None and (
            not isinstance(self.finish_reason, str)
            or self.finish_reason
            not in {
                "stop",
                "tool_calls",
                "length",
                "content_filter",
                "other",
            }
        ):
            raise ValueError("finish_reason is not a supported normalized value.")
        if self.provider_request_id is not None and (
            not isinstance(self.provider_request_id, str)
            or not self.provider_request_id.strip()
        ):
            raise ValueError("provider_request_id must be a non-empty string.")
        if self.outcome not in {
            None,
            "allowed",
            "denied",
            "success",
            "failure",
            "cancelled",
        }:
            raise ValueError("outcome is not a supported lifecycle outcome.")


EventHandler: TypeAlias = Callable[[HarnessEvent], Awaitable[None]]


def validate_event_handler(handler: EventHandler | None) -> None:
    if handler is None:
        return
    if not callable(handler) or not (
        inspect.iscoroutinefunction(handler)
        or inspect.iscoroutinefunction(getattr(handler, "__call__", None))
    ):
        raise TypeError("event_handler must be asynchronous.")


def make_event(
    event_type: EventType,
    run_id: str,
    *,
    step: int | None = None,
    tool_call_id: str | None = None,
    tool_name: str | None = None,
    duration_ms: float | None = None,
    input_bytes: int | None = None,
    output_bytes: int | None = None,
    attempts: int | None = None,
    outcome: EventOutcome | None = None,
    error_type: str | None = None,
    finish_reason: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    provider_request_id: str | None = None,
) -> HarnessEvent:
    return HarnessEvent(
        event_type=event_type,
        run_id=run_id,
        occurred_at=datetime.now(timezone.utc),
        step=step,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        duration_ms=duration_ms,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        attempts=attempts,
        outcome=outcome,
        error_type=error_type,
        finish_reason=finish_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        provider_request_id=provider_request_id,
    )


async def emit_event(
    handler: EventHandler | None,
    event: HarnessEvent,
) -> None:
    if handler is not None:
        await handler(event)
