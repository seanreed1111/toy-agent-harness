from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TypeAlias

from intermediate_agentic_harness.models import Tool, ToolCall, ToolSpec


@dataclass(frozen=True, slots=True)
class Principal:
    principal_id: str
    capabilities: frozenset[str]

    def __post_init__(self) -> None:
        if not isinstance(self.principal_id, str) or not self.principal_id.strip():
            raise ValueError("principal_id must be a non-empty string.")
        if not isinstance(self.capabilities, frozenset) or any(
            not isinstance(capability, str) or not capability.strip()
            for capability in self.capabilities
        ):
            raise ValueError("capabilities must be a frozenset of names.")


ApprovalHandler: TypeAlias = Callable[
    [Principal, ToolSpec, ToolCall], Awaitable[bool]
]


class AuthorizationError(PermissionError):
    """Base class for tool authorization failures."""


class AuthorizationDeniedError(AuthorizationError):
    """Raised when a principal lacks a tool's required capabilities."""


class ApprovalRequiredError(AuthorizationError):
    """Raised when approval is required but no approval handler is configured."""


class ApprovalDeniedError(AuthorizationError):
    """Raised when the approval handler declines a tool call."""


def _is_async_callable(value: object) -> bool:
    if not callable(value):
        return False
    return inspect.iscoroutinefunction(value) or inspect.iscoroutinefunction(
        getattr(value, "__call__", None)
    )


async def authorize_tool_call(
    principal: Principal,
    tool: Tool,
    call: ToolCall,
    approval_handler: ApprovalHandler | None,
) -> None:
    missing_capabilities = tool.required_capabilities - principal.capabilities
    if missing_capabilities:
        missing = ", ".join(sorted(missing_capabilities))
        raise AuthorizationDeniedError(
            f"Principal {principal.principal_id!r} lacks capabilities "
            f"required by tool {tool.spec.name!r}: {missing}."
        )

    if not tool.requires_approval:
        return
    if approval_handler is None:
        raise ApprovalRequiredError(
            f"Tool {tool.spec.name!r} requires an approval handler."
        )
    if not _is_async_callable(approval_handler):
        raise TypeError("approval_handler must be asynchronous.")

    approval_call = ToolCall(call.call_id, call.name, deepcopy(call.arguments))
    approval_spec = ToolSpec.from_dict(tool.spec.to_dict())
    approved = await approval_handler(principal, approval_spec, approval_call)
    if not isinstance(approved, bool):
        raise TypeError("approval_handler must return a boolean.")
    if not approved:
        raise ApprovalDeniedError(
            f"Approval was denied for tool {tool.spec.name!r}."
        )
