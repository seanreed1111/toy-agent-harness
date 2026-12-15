# Intermediate Agentic Harness

> **Phase:** 01 — Execution controls
>
> **Branch:** `phase-01-execution-controls`
>
> **Deliverable:** Overall deadlines, bounded requests/arguments/results,
> separate step and tool-call budgets, and cancellation-aware model/tool
> execution.
>
> **Exit condition:** Hung or over-budget model/tool operations terminate with
> a typed failure.
>
> **Status:** Complete

Phase 01 builds on the serializable contracts from Phase 00. The original
implementation remains unchanged in `toy_agentic_harness`.

Requires Python 3.12 or newer. From the repository root:

```console
uv sync --extra dev
uv run python -m intermediate_agentic_harness.demo
uv run --extra dev python -m pytest tests/intermediate_agentic_harness
```

The demo is scripted; it makes no LLM or network calls.

## Phase 01 execution controls

### Why this is better for harness users

- A model or tool that cooperates with async cancellation no longer has to
  leave the caller waiting indefinitely: a run deadline produces a clear
  `ExecutionTimeoutError`.
- Separate step and tool-call budgets let users cap how much work a run may
  perform, including when a model asks for several tools at once. Exceeding a
  cap is visible as `ExecutionLimitExceededError`, rather than the harness
  continuing past the configured budget.
- Byte limits let users reject oversized requests, model responses, tool
  arguments, answers, and results at the harness boundary instead of passing
  oversized data on to later model/tool steps.
- Callers can cancel a run and receive cancellation through the async API.

These benefits apply to cooperative async models and tools. Blocking or
cancellation-suppressing implementations still cannot be forcibly stopped.

### Technical changes

- `run_agent` enforces one overall deadline and limits model/tool work using
  `ExecutionLimits`. The default deadline is 30 seconds; the defaults are five
  model steps and ten tool calls.
- `max_steps` bounds model responses; `max_tool_calls` independently counts
  every tool call, including calls returned together in one response.
- User requests, serialized model responses, combined tool arguments per
  response, final answers, and individual tool results have UTF-8 byte limits.
  Over-limit values are rejected, never silently truncated.
- Deadline and budget/size failures raise `ExecutionTimeoutError` and
  `ExecutionLimitExceededError`, respectively. External task cancellation
  propagates as `asyncio.CancelledError`.
- Models and tools use asynchronous methods so the harness can cancel awaited
  work when its deadline expires. Implementations must not block the event
  loop or suppress cancellation; Python cannot forcibly stop non-cooperative
  coroutines or synchronous work.

### Breaking changes in Phase 01

This phase intentionally does not retain Phase 00's synchronous calling
conventions:

- `run_agent` and `execute_tool` are async and must be awaited.
- `Model.complete` and `Tool.run` must be async; synchronous implementations
  are rejected rather than wrapped in a compatibility shim.
- The `max_steps` keyword argument to `run_agent` is removed. Set
  `ExecutionLimits(max_steps=...)` and pass it with `limits=...`.
- `ExecutionLimits` is the new configuration boundary. Its defaults can be
  overridden explicitly:

```python
import asyncio

from intermediate_agentic_harness import (
    DemoModel,
    ExecutionLimits,
    create_demo_tools,
    run_agent,
)

answer = asyncio.run(
    run_agent(
        "When is version 2.4 planned?",
        DemoModel(),
        create_demo_tools(),
        limits=ExecutionLimits(timeout_seconds=10, max_tool_calls=3),
    )
)
```

## Phase 00 contracts

- Messages are role-specific dataclasses. `message_to_dict`,
  `message_from_dict`, `messages_to_json`, and `messages_from_json` enforce
  their serialized shapes.
- Assistant tool calls carry stable IDs and JSON-compatible arguments.
  Multiple calls in one response are represented separately, and each tool
  result refers to its originating call ID.
- A `ToolSpec` contains only a name, description, and JSON input schema.
  Executable functions are held separately in local `Tool` objects, and
  models receive only the specs.
- Tool schemas support object, array, string, number, integer, boolean, and
  null types, required object properties, additional-property control, enums,
  and array item schemas. Unsupported schema keywords are rejected.
- The registry is checked before the first model call; keys must match the
  names in their tool specs. Input data is checked against the declared schema
  before a tool runs.

Phase 00 does not claim complete JSON Schema compliance. Authorization,
retries, observability, durable state, retrieval, and provider adapters remain
outside the implemented phases.

See [projected_changes.md](projected_changes.md) for the full assessment,
phase order, and remaining work.
