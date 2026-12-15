from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar


class OperationError(RuntimeError):
    """Base class for failures reported by model and tool implementations."""


class TransientOperationError(OperationError):
    """A known temporary failure that may be retried under the safe retry policy."""


class PermanentOperationError(OperationError):
    """A known non-transient failure that must not be retried."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_delay_seconds: float = 0.1
    max_delay_seconds: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer.")
        for name in ("initial_delay_seconds", "max_delay_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number.")


_T = TypeVar("_T")


async def retry_operation(
    operation: Callable[[], Awaitable[_T]],
    policy: RetryPolicy,
    *,
    safe_to_retry: bool,
) -> _T:
    attempts = policy.max_attempts if safe_to_retry else 1
    delay = policy.initial_delay_seconds
    for attempt in range(attempts):
        try:
            return await operation()
        except TransientOperationError:
            if attempt + 1 == attempts:
                raise
            if delay > 0:
                await asyncio.sleep(min(delay, policy.max_delay_seconds))
            delay = min(delay * 2, policy.max_delay_seconds)

    raise AssertionError("Retry loop exited without returning or raising.")
