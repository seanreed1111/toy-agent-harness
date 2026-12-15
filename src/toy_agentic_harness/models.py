from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence


Message = dict[str, str]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, str]


@dataclass(frozen=True)
class ModelResponse:
    content: str | None = None
    tool_call: ToolCall | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    required_arguments: frozenset[str]
    run: Callable[[dict[str, str]], str]


class Model(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[Tool],
    ) -> ModelResponse:
        """Return either an answer or a request to run a tool."""
        ...
