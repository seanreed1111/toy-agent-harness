# Intermediate Agentic Harness

> **Phase:** 00 — Contracts  
> **Branch:** `phase-00-contracts`  
> **Deliverable:** Typed messages, structured tool calls with IDs, serializable
> tool schemas, and explicit registry invariants.  
> **Exit condition:** Invalid message/tool shapes are rejected before dispatch;
> round-trip serialization tests pass.  
> **Status:** Complete

Phase 00 establishes explicit, serializable contracts while preserving the
toy harness's small deterministic control loop. The original implementation
remains unchanged in `toy_agentic_harness`.

Requires Python 3.12 or newer. From the repository root:

```console
uv sync --extra dev
uv run python -m intermediate_agentic_harness.demo
uv run --extra dev python -m pytest tests/intermediate_agentic_harness
```

The demo is scripted; it makes no LLM or network calls.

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

The contract scope does not yet include deadlines, resource budgets,
authorization, retries, observability, durable state, or provider adapters.
Those are later roadmap phases, not implicit guarantees of this package.

See [projected_changes.md](projected_changes.md) for the full assessment,
phase order, and remaining work.
