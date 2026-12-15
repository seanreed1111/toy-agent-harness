from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    timeout_seconds: float = 30.0
    max_steps: int = 5
    max_tool_calls: int = 10
    max_user_input_bytes: int = 16_384
    max_model_response_bytes: int = 65_536
    max_tool_arguments_bytes: int = 16_384
    max_answer_bytes: int = 65_536
    max_tool_result_bytes: int = 65_536
    max_context_bytes: int = 131_072
    max_retrieval_context_bytes: int = 16_384
    max_retrieval_results: int = 5

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a finite positive number.")
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer.")
        if (
            isinstance(self.max_tool_calls, bool)
            or not isinstance(self.max_tool_calls, int)
            or self.max_tool_calls < 0
        ):
            raise ValueError("max_tool_calls must be a non-negative integer.")
        for name in (
            "max_user_input_bytes",
            "max_model_response_bytes",
            "max_tool_arguments_bytes",
            "max_answer_bytes",
            "max_tool_result_bytes",
            "max_context_bytes",
            "max_retrieval_context_bytes",
            "max_retrieval_results",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


class ExecutionError(RuntimeError):
    """Base class for failures caused by execution controls."""


class ExecutionTimeoutError(ExecutionError):
    """Raised when an execution deadline expires."""


class ExecutionLimitExceededError(ExecutionError):
    """Raised when a configured count or size limit is exceeded."""
