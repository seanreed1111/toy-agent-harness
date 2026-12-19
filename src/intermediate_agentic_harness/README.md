# Intermediate Agentic Harness

> **Status:** Phases 00 to 07 are implemented and merged into `main`. The
> latest, Phase 07, adds an optional OpenAI Responses adapter, tested offline
> and with an opt-in live smoke and evaluation suite; live results are recorded
> in [`projected_changes.md`](projected_changes.md).
>
> **In progress:** per-run session logs (see [below](#in-progress-per-run-session-logs)).
> **Planned:** Phase 08 async approval
> ([plan](plans/PHASE_08_ASYNC_APPROVAL_IMPLEMENTATION_PLAN.md)).

Phase 07 adds one optional provider adapter on top of the Phase 06 contract.
Phase 06 builds on the prior execution, policy, reliability, observability,
state, and retrieval controls. The original implementation remains unchanged
in `toy_agentic_harness`.

The sections below run newest phase first. Each phase section describes the
harness as that phase left it; where a later phase lifted a limit, a note says
so.

Requires Python 3.12 or newer. From the repository root:

```console
uv sync --extra dev
uv run python -m intermediate_agentic_harness.demo
uv run --extra dev python -m pytest tests/intermediate_agentic_harness
```

The demo is scripted; it makes no LLM or network calls.
For step-by-step setup, provider-adapter guidance, evaluation, and
troubleshooting, see the [runbook](RUNBOOK.md). For the plan to connect a
real provider and model, see the
[real LLM testing guide](REAL_LLM_TESTING_GUIDE.md). For a module-by-module
walkthrough, see the [architecture reference](docs/ARCHITECTURE.md); to see the
harness grow from a small loop, read the [deep-dive tutorial](docs/TUTORIAL.md).

All settings are read once, in [`settings.py`](settings.py). Copy the
repository's `.env.example` to `.env` (git ignores it) to change them.

## In progress: per-run session logs

Steps 1 to 3 of the
[session logging plan](plans/SESSION_LOGGING_STRUCTLOG_PLAN.md) are on `main`:
the `structlog` dependency, the `HARNESS_SESSION_LOG_IS_ON` (default `false`),
`HARNESS_SESSION_LOG_DIR` and `HARNESS_SESSION_LOG_RETENTION_DAYS` (default 7)
settings, typed event models with a generated
[`session_log.schema.json`](session_log.schema.json), and the recorder in
[`session_log.py`](session_log.py), which redacts secrets and prunes old files.

The recorder is not wired into `run_agent` yet (step 4), so turning the
setting on writes nothing today. When it is wired in, each run will write one
JSON Lines file holding full prompts, answers and tool output in clear text,
with API keys scrubbed.

## Phase 07 OpenAI Responses adapter

### Why this is better for harness users

You can run the harness against a real model (`gpt-6-luna`) without giving up
its checks: the model only proposes tool calls, and the harness still
validates, authorizes and runs them locally. The SDK is optional, so the
default install and the offline demo are unchanged.

### Setup and usage

```console
uv sync --extra dev --extra openai
# Put OPENAI_API_KEY in the environment or a git-ignored .env (never commit it)
uv run --extra openai python -m intermediate_agentic_harness.openai_demo   # billable
```

Tested with `openai` 3.70.0 and model ID `gpt-6-luna`. The module
`openai_model.py` is not imported by the package `__init__`; without the extra,
importing it raises an `ImportError` that names the extra.

Configuration (all read once, in `settings.py`; variables use the `HARNESS_`
prefix except the key): `OPENAI_API_KEY`, `openai_model_id`,
`openai_max_output_tokens` (16384), `openai_request_timeout_seconds` (60),
`openai_reasoning_effort`, `openai_allows_parallel_tool_calls`,
`openai_stores_responses` (false). Run limits start from `settings.py`:
240 s run timeout, 5 steps, 10 tool calls, 3 attempts.

### Behavior to know about

- **Retries (D2):** only the harness `RetryPolicy` retries; the SDK client is
  built with `max_retries=0`. A request that times out, is cancelled or is
  retried may still be billed. Keep `request_timeout_seconds x max_attempts`
  inside the run timeout.
- **Text plus tool calls (D3):** tool calls win; the text is dropped.
- **Incomplete output (D4):** any status other than `completed` raises
  `ProviderResponseError`. No partial answers.
- **Refusals (D5):** a message that is only a refusal is returned as `content`
  with `finish_reason="other"`.
- **Reasoning items (D6):** not replayed. The live run confirmed the two-turn
  cycle works without them.
- **Strict mode (D7):** `strict: true` only when the tool schema qualifies.
- **Retention (D8):** `store=False` on every request.
- **Usage (D14):** usage that fails the total check becomes `usage=None`.
- **Limits:** `Retry-After` is ignored; `insufficient_quota` is permanent; no
  streaming, hosted tools or `previous_response_id`.

### Tests

```console
uv run --extra dev python -m pytest tests/intermediate_agentic_harness      # offline; no network
export RUN_LIVE_LLM_TESTS=1     # bash; billable. LIVE_EVAL_REPEATS=1..5
# PowerShell: $env:RUN_LIVE_LLM_TESTS = "1"
uv run --extra dev --extra openai python -m pytest tests/intermediate_agentic_harness/test_openai_live.py -s
```

Live runs write content-free records to `.live-results/` (git-ignored).

## Phase 06 provider contract and evaluation

### Why this is better for harness users

- Provider adapters can report comparable stop reasons and token usage without
  leaking vendor-specific response objects into orchestration code.
- Applications can correlate a successful model call with a provider request
  ID and inspect token counts in lifecycle events, while typed failure events
  and retry counts make transient outages visible.
- A credential-free contract suite catches adapter regressions and verifies
  tool selection and answer grounding against stable examples before an
  application spends money or makes network calls.

### Technical changes

- The existing `Model` protocol is the provider adapter boundary: adapters
  accept typed `Message` and `ToolSpec` sequences and return `ModelResponse`.
  `ModelResponse` now optionally carries normalized `finish_reason`,
  `ModelUsage` token counts, and a provider request ID.
- Successful `model.completed` events include those operational metadata
  fields when the adapter supplies them. The event schema still excludes
  prompts, tool arguments/results, answers, and provider error messages.
- The offline integration suite implements the `Model` contract with a fake
  provider adapter and runs the full harness against a small golden set. Cases
  assert expected tool selection, answer facts, finish reasons, token counts,
  request IDs, and bounded retry behavior after a typed transient failure.

### Limits and compatibility

As built in Phase 06, no vendor SDK, live provider adapter, network request, or
credential handling is included; Phase 07 later added the optional OpenAI
adapter. The normalized finish reasons and token counts are intentionally
small common denominators; adapters must map provider-specific values and may
omit metadata that the provider does not supply. The golden set tests
deterministic harness integration, not the quality of an arbitrary language
model. Applications should run equivalent evaluations against each real
provider/model and their own representative, access-controlled corpus.

The new response fields are optional, preserving existing `ModelResponse`
construction and `Model.complete` implementations. No compatibility shim or
implicit provider/network behavior is added.

## Phase 05 state and retrieval

### Why this is better for harness users

- Applications can offer multi-turn sessions without sharing one user's
  conversation with another, and can explicitly expire or delete retained
  state.
- A byte budget bounds how much history and tool metadata is sent to the
  model. When history no longer fits, complete older turns are dropped rather
  than silently cutting a prompt, tool call, or result in half.
- Retrieved evidence reaches the model with stable source IDs, so answers can
  identify where supporting information came from. Retrieval output is size
  limited and explicitly treated as untrusted data.

### Technical changes

- `run_agent` accepts optional `session_id` and `SessionStore` arguments.
  `InMemorySessionStore` keys turns by both session and trusted principal ID,
  expires them after a configured retention interval, and supports explicit
  deletion. Successful turns are stored as typed message groups; failed turns
  are not persisted.
- `ExecutionLimits.max_context_bytes` bounds serialized messages plus tool
  specifications. The harness removes oldest stored turns until the context
  fits, and raises `ExecutionLimitExceededError` if the system prompt and
  current turn alone exceed the budget.
- An optional async `Retriever` returns validated `RetrievedSource` values
  with source IDs, excerpts, and scores. Results are limited by
  `max_retrieval_results` and `max_retrieval_context_bytes`, then passed as
  untrusted user-context evidence. `InMemoryRetriever` provides a deterministic
  token-coverage baseline, evaluated against a small representative corpus.

### Limits and compatibility

Session state may contain user prompts, tool calls/results, and retrieved
excerpts. The included store is process-local, non-durable, and not a
distributed session backend. A custom store must enforce principal ownership,
atomic replacement, deletion/retention, and serialize concurrent writes to
the same session. Persisted turns are written only after a successful final
answer; tool side effects are not rolled back if a later model or storage
operation fails. Expiry is measured from the last save and stale in-memory
records are purged lazily during store operations. Applications must serialize
concurrent runs for the same session to avoid lost updates.

The built-in retriever is an educational lexical baseline, not a general
search engine. It does not enforce source-level access control, and the model
is not guaranteed to cite sources correctly. Applications remain responsible
for retrieval authorization and for validating citation behavior on their
corpus.

Phase 05 adds optional arguments and execution limits without breaking
existing callers. No compatibility shim or implicit durable storage is added.

## Phase 04 observability

### Why this is better for harness users

- Applications can correlate model, policy, and tool activity for one run,
  making it easier to explain failures and locate slow work without recording
  prompts, tool arguments, tool results, or answers.
- Duration, byte-count, retry-attempt, and outcome metadata helps identify
  resource and reliability problems while avoiding full transcript logging.
- Explicit policy and final-outcome events make denied operations and failed
  runs visible to an application-provided audit or monitoring sink.

### Technical changes

- `HarnessEvent` is an immutable typed event contract. Events include a
  caller-provided `run_id` or generated ID, UTC timestamp, step and tool-call
  correlation where applicable, durations, byte counts, attempt counts,
  outcomes, and exception class names.
- `run_agent` and direct `execute_tool` accept an optional async
  `event_handler`. Events cover run start/end, model completion/failure,
  policy allow/deny, and tool start/completion/failure. The same run ID is used
  throughout an execution.
- Event payloads have no fields for prompt text, arguments, tool results,
  answers, principal identities, idempotency keys, or exception messages.
  Event handlers are awaited inside the execution deadline; handler errors
  propagate instead of being silently discarded.

### Limits and compatibility

No storage backend, exporter, retention policy, or built-in metrics aggregation
is provided; the application owns those concerns. As built in Phase 04,
provider usage and request IDs were not reported because `ModelResponse` did
not expose them; Phase 06 added both to `model.completed` events. Event handlers are trusted application code and
must apply their own access control and retention rules.

Phase 04 adds optional keyword-only parameters and does not break existing
callers. There is no compatibility shim or implicit logging fallback.

## Phase 03 reliability

### Why this is better for harness users

- Temporary provider or tool outages can recover automatically, while
  permanent and unclassified failures remain visible instead of being hidden
  by broad exception handling.
- Retries have a caller-configurable attempt and backoff ceiling and remain
  inside Phase 01's overall deadline.
- Side-effecting tools are not repeated by default. A tool retry happens only
  when the tool explicitly supports idempotency and the caller supplies a key,
  so repeated attempts can be recognized as the same operation.

The harness cannot guarantee idempotency itself: a tool that declares support
must durably deduplicate operations using the supplied key. Model retries may
also incur provider charges, and retry backoff has no jitter.

### Technical changes

- Model and tool implementations can raise `TransientOperationError` for
  known temporary failures or `PermanentOperationError` for known permanent
  failures. Other exceptions propagate unchanged and are never retried.
- `RetryPolicy` configures the maximum number of attempts and capped
  exponential backoff. The default is three total attempts with delays starting
  at 100 ms and capped at one second.
- `run_agent` retries transient model failures. Tool retries additionally
  require `Tool.supports_idempotency=True` and a caller-supplied
  `idempotency_key`; the harness derives a stable per-call key from that value,
  the model step, tool name, and tool call ID and reuses it on every attempt.
- Direct `execute_tool` calls accept the same retry policy and idempotency key.
  Authorization and approval still happen before tool execution.

### Breaking changes in Phase 03

- Every `Tool` must explicitly set `supports_idempotency`.
- A tool executor must accept the keyword-only `idempotency_key: str | None`
  argument. It must persist and honor non-`None` keys before declaring
  idempotency support; accepting the argument alone is not sufficient.
- Implementations opt into retries by raising `TransientOperationError`.
  Existing exceptions and `PermanentOperationError` are not retried. No
  compatibility adapter or broad exception-based retry is provided.

## Phase 02 policy and safety

### Why this is better for harness users

- The application can decide which operations each authenticated user may
  request; a model-generated tool call cannot grant itself those capabilities.
- Tools marked for approval cannot run until the application's async approval
  handler accepts the specific request. Missing or denied approval fails
  visibly instead of silently proceeding.
- Every call in a model response is checked before any call in that batch is
  executed. A denied later call therefore cannot leave an earlier call from
  the same batch already performed.
- Each tool receives only its validated arguments, not the principal or the
  conversation transcript. This reduces accidental data exposure between the
  harness and tool code.

This is application-level authorization and data minimization, not an OS
sandbox. Tool code still runs with the host process's operating-system
privileges.

### Technical changes

- Each `Principal` has an application-supplied identity and immutable
  capabilities. Each `Tool` explicitly declares its required capabilities and
  whether approval is required; these policy fields are not sent to the model.
- `run_agent` and direct `execute_tool` calls require a `Principal`. Capability
  checks and any required approval happen before tool dispatch.
- An async `ApprovalHandler` receives the immutable principal and detached
  copies of the tool specification and requested call. The executor receives a
  separate copy of the schema-validated arguments.
- Missing capabilities raise `AuthorizationDeniedError`; missing or declined
  approval raises `ApprovalRequiredError` or `ApprovalDeniedError`.

### Breaking changes in Phase 02

- Every `Tool` construction must explicitly set `required_capabilities` and
  `requires_approval`. Use an empty capability set only for a tool intended to
  be available to every principal.
- `run_agent` and `execute_tool` require a `Principal`; obtain its identity and
  capabilities from trusted application authentication, never from model
  output or user-request text.
- Tools marked `requires_approval=True` require an async `approval_handler`.
  No synchronous compatibility wrappers or implicit allow decisions are
  provided.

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
    Principal,
    create_demo_tools,
    run_agent,
)

answer = asyncio.run(
    run_agent(
        "When is version 2.4 planned?",
        DemoModel(),
        create_demo_tools(),
        principal=Principal("demo-user", frozenset({"notes:read"})),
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

Phase 00 does not claim complete JSON Schema compliance. Retries,
observability, state, retrieval, and provider adapters were left to later
phases (03 to 07).

See [projected_changes.md](projected_changes.md) for the full assessment,
phase order, and remaining work.
