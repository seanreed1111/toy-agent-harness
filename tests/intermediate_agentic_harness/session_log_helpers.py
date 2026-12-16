"""Shared builders for the session log tests."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from intermediate_agentic_harness.session_log_schema import (
    ModelRequested,
    ModelResponded,
    SessionFinished,
    SessionStarted,
)

START = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)


class FakeClock:
    """A settable wall clock and a monotonic clock that never goes backwards."""

    def __init__(self, now: datetime = START) -> None:
        self.now = now
        self.ticks = 0.0

    def wall(self) -> datetime:
        return self.now

    def monotonic(self) -> float:
        self.ticks += 0.001
        return self.ticks

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line
    ]


def only_file(directory: Path) -> Path:
    files = [p for p in directory.iterdir() if p.suffix == ".jsonl"]
    assert len(files) == 1, files
    return files[0]


def started(**overrides: Any) -> SessionStarted:
    fields: dict[str, Any] = {
        "entry": "run_agent",
        "user_request": "hi",
        "user_request_bytes": 2,
        "principal_id": "p",
        "capabilities": [],
        "limits": {},
        "retry_policy": {},
        "model_id": "gpt-6-luna",
        "reasoning_effort": None,
        "harness_git_sha": "abc1234",
        "harness_git_dirty": False,
        "harness_version": "0.1.0",
        "tools": [],
        "has_retriever": False,
        "has_session_store": False,
        "has_approval_handler": False,
        "has_idempotency_key": False,
        "environment": {},
    }
    fields.update(overrides)
    return SessionStarted(**fields)


def finished(**overrides: Any) -> SessionFinished:
    fields: dict[str, Any] = {
        "outcome": "success",
        "steps": 1,
        "tool_calls": 0,
        "model_attempts": 1,
        "duration_ms": 1.0,
        "dropped_events": 0,
        "log_file": "x.jsonl",
    }
    fields.update(overrides)
    return SessionFinished(**fields)


def model_pair(step: int = 0, attempt: int = 1, total: int = 15) -> tuple[Any, Any]:
    request = ModelRequested(
        step=step, attempt=attempt, messages=[], tools=[], input_bytes=2
    )
    response = ModelResponded(
        step=step,
        attempt=attempt,
        content="ok",
        finish_reason="stop",
        usage={"input_tokens": total - 5, "output_tokens": 5, "total_tokens": total},
        response_bytes=2,
        duration_ms=1.0,
    )
    return request, response
