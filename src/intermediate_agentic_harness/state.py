from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

from intermediate_agentic_harness.models import (
    AssistantMessage,
    AssistantToolCallMessage,
    Message,
    ToolResultMessage,
    UserMessage,
)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    messages: tuple[Message, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple) or not self.messages:
            raise ValueError("A conversation turn must contain messages.")
        if not isinstance(self.messages[0], UserMessage):
            raise ValueError("A conversation turn must start with a user message.")
        if not isinstance(self.messages[-1], AssistantMessage):
            raise ValueError("A conversation turn must end with an assistant answer.")
        if any(
            not isinstance(
                message,
                (
                    UserMessage,
                    AssistantMessage,
                    AssistantToolCallMessage,
                    ToolResultMessage,
                ),
            )
            for message in self.messages
        ):
            raise ValueError("A conversation turn contains an invalid message.")
        if any(
            isinstance(message, AssistantMessage)
            for message in self.messages[:-1]
        ):
            raise ValueError("Only the final message may be an assistant answer.")


class SessionStore(Protocol):
    async def load(
        self,
        session_id: str,
        principal_id: str,
    ) -> tuple[ConversationTurn, ...]:
        """Return retained turns for this owner and session."""
        ...

    async def save(
        self,
        session_id: str,
        principal_id: str,
        turns: Sequence[ConversationTurn],
    ) -> None:
        """Atomically replace retained turns for this owner and session."""
        ...

    async def delete(self, session_id: str, principal_id: str) -> None:
        """Delete retained turns for this owner and session."""
        ...


class InMemorySessionStore:
    def __init__(self, *, retention_seconds: float = 3600.0) -> None:
        if (
            isinstance(retention_seconds, bool)
            or not isinstance(retention_seconds, (int, float))
            or not math.isfinite(retention_seconds)
            or retention_seconds <= 0
        ):
            raise ValueError("retention_seconds must be finite and positive.")
        self._retention_seconds = float(retention_seconds)
        self._sessions: dict[
            tuple[str, str], tuple[float, tuple[ConversationTurn, ...]]
        ] = {}

    async def load(
        self,
        session_id: str,
        principal_id: str,
    ) -> tuple[ConversationTurn, ...]:
        key = _session_key(session_id, principal_id)
        self._expire_old_sessions()
        stored = self._sessions.get(key)
        if stored is None:
            return ()
        return deepcopy(stored[1])

    async def save(
        self,
        session_id: str,
        principal_id: str,
        turns: Sequence[ConversationTurn],
    ) -> None:
        key = _session_key(session_id, principal_id)
        if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
            raise TypeError("turns must be a sequence of ConversationTurn values.")
        if not all(isinstance(turn, ConversationTurn) for turn in turns):
            raise TypeError("turns must contain only ConversationTurn values.")
        self._expire_old_sessions()
        self._sessions[key] = (
            monotonic() + self._retention_seconds,
            deepcopy(tuple(turns)),
        )

    async def delete(self, session_id: str, principal_id: str) -> None:
        key = _session_key(session_id, principal_id)
        self._expire_old_sessions()
        self._sessions.pop(key, None)

    def _expire_old_sessions(self) -> None:
        now = monotonic()
        expired = [
            key for key, (expires_at, _) in self._sessions.items()
            if expires_at <= now
        ]
        for key in expired:
            del self._sessions[key]


def _session_key(session_id: str, principal_id: str) -> tuple[str, str]:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string.")
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise ValueError("principal_id must be a non-empty string.")
    return principal_id, session_id


def validate_session_store(store: SessionStore) -> None:
    for method_name in ("load", "save", "delete"):
        method = getattr(store, method_name, None)
        if not callable(method) or not (
            inspect.iscoroutinefunction(method)
            or inspect.iscoroutinefunction(getattr(method, "__call__", None))
        ):
            raise TypeError(f"session_store.{method_name} must be asynchronous.")


def validate_conversation_turns(value: object) -> tuple[ConversationTurn, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("session_store.load must return a sequence of turns.")
    turns = tuple(value)
    if not all(isinstance(turn, ConversationTurn) for turn in turns):
        raise TypeError(
            "session_store.load must return only ConversationTurn values."
        )
    return deepcopy(turns)
