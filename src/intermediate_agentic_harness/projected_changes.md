# Intermediate Agentic Harness: Assessment and Roadmap

> **Status:** Phases 00–06 (contracts, execution controls, policy and safety,
> reliability, observability, state/retrieval, and provider contract/evaluation)
> are implemented on
> `phase-00-contracts`, `phase-01-execution-controls`,
> `phase-02-policy-safety`, `phase-03-reliability`,
> `phase-04-observability`, `phase-05-state-retrieval`, and
> `phase-06-provider-evaluation`. The original runnable toy harness remains
> unchanged in `toy_agentic_harness`. Phase 07 is planned on
> `phase-07-openai-provider`, based on Phase 06.

This document reviews the current toy harness as it exists in the source,
then proposes an incremental path toward a safer, more reliable, and more
useful intermediate harness. “Terrible” is deliberately blunt: the toy is
useful for teaching a control loop, but it should not be mistaken for a
production agent framework.

## Executive summary

The toy demonstrates a narrow happy path:

1. A synchronous loop asks a model for one response.
2. The response is either an answer or one tool call.
3. The harness checks the registered tool name and basic argument shape.
4. It runs the tool, appends the result to an in-memory transcript, and asks
   the model again.
5. A model-response count eventually stops the loop.

That is a good teaching skeleton. It is not enough for real users, real model
providers, consequential tools, or unreliable networks. The largest gaps are
not “use a fancier prompt”; they are explicit contracts, execution controls,
authorization, failure handling, observability, state policy, and tests that
exercise the whole system.

The review below covers the significant issues visible in this repository. It
cannot enumerate every issue that might arise from a future provider, tool,
deployment, or product requirement.

## What the code actually does

- [`../toy_agentic_harness/harness.py`](../toy_agentic_harness/harness.py)
  keeps a list of generic dictionaries, calls `Model.complete` synchronously,
  dispatches at most one tool call per response, and returns a string answer.
  `max_steps` bounds model responses; it does not bound elapsed time, tool
  work, or response size.
- [`../toy_agentic_harness/models.py`](../toy_agentic_harness/models.py)
  defines `Message` as `dict[str, str]`. A `Tool` contains a Python callable;
  its declared argument contract is only a set of names. A response permits
  optional content and an optional tool call.
- [`../toy_agentic_harness/demo_model.py`](../toy_agentic_harness/demo_model.py)
  is scripted. It always requests `search_notes` before seeing a tool result,
  then turns the most recent tool-role message into an answer. It is not an
  LLM, provider adapter, or natural-language tool selector.
- [`../toy_agentic_harness/tools.py`](../toy_agentic_harness/tools.py)
  searches two hard-coded notes with a simple all-terms substring match.
- [`../../tests/toy_agentic_harness/test_harness.py`](../../tests/toy_agentic_harness/test_harness.py) has eight
  focused tests for the happy path and a few validation cases. It is not an
  integration, security, reliability, or quality evaluation suite.

These are not all defects in the context of a deliberately small demo. Several
are intentional omissions. They become defects when someone treats the demo as
a production-ready foundation.

## What is weak, and how to improve it

### 1. The model boundary is not production-ready

**Today:** The `Model` protocol has one synchronous `complete` method. There is
no provider adapter, configuration contract, cancellation, streaming, usage
metadata, or typed provider error. The model receives `Tool` objects that
include local Python callables, so an adapter must invent its own mapping to a
provider's serializable tool schema.

**Why it hurts:** Provider-specific behavior will leak into the loop or be
implemented inconsistently. Network errors, rate limits, malformed responses,
and usage/cost data have nowhere well-defined to go.

**Improve it:** Keep provider code behind an adapter. Define a provider-neutral
tool specification that contains only the name, description, and JSON
argument schema; keep executable functions in a separate local registry.
Define model results and failures explicitly, including finish reason, usage,
and provider request ID where available. Add a provider contract test suite
before adding a real provider.

### 2. Messages and tool calls are underspecified

**Today:** Messages are string dictionaries. A tool request is appended as
assistant text containing a Python dictionary's string representation, while
the tool result is a separate message with a `name`. Calls have no IDs, and a
response can express only one call.

**Why it hurts:** A provider adapter cannot reliably preserve structured call
arguments, correlate results to calls, represent multiple calls, validate
roles, or replay a conversation across providers. String formatting is not a
stable interchange format.

**Improve it:** Introduce typed message variants and structured tool-call
records with stable call IDs. Represent assistant tool-call messages and tool
results as structured data, not formatted prose. Validate role-specific
fields at the boundary, and keep serialization/deserialization in provider
adapters.

### 3. Tool schemas are too weak

**Today:** The tool contract names required arguments, but does not define
their types, optionality, bounds, formats, or nested structure. Runtime
validation only checks exact argument names and that values are strings.
Registry keys are not checked against `Tool.name`.

**Why it hurts:** Real tools need more than strings. Invalid values can reach
tool code, and mismatched registry names can make a tool advertised to the
model impossible to dispatch.

**Improve it:** Give each tool a serializable input schema and validate model
arguments against it before execution. Validate the registry once at startup,
including key/name consistency and duplicate names. Apply domain-specific
validation inside the tool as well; schema validation cannot establish that an
operation is sensible or allowed.

### 4. A tool allowlist is not authorization or isolation

**Today:** `execute_tool` rejects names outside the supplied dictionary and
checks basic argument shape. It then invokes the Python callable directly in
the current process. There is no user identity, permission policy, approval
step, sandbox, or resource boundary.

**Why it hurts:** A tool can read or mutate anything its process credentials
allow. A model-generated request may be syntactically valid and still be
unauthorized, destructive, or outside the user's intent. Tool output is also
untrusted input to the next model turn.

**Improve it:** Treat tool calls as untrusted requests. Add a policy decision
before dispatch that considers the authenticated principal, requested
operation, resource, and risk. Require human approval for consequential
actions. Run high-risk or third-party tools with least privilege and an
appropriate process/container boundary. Limit input and output sizes, redact
secrets, and never treat tool-returned text as trusted instructions.

### 5. The loop is only bounded by response count

**Today:** `max_steps` must be positive and limits calls to `Model.complete`.
It does not impose a deadline on a hung model or tool, limit total tool calls
independently, cap message sizes, or stop repeated equivalent calls. A single
blocking call can hold the process indefinitely.

**Why it hurts:** A step limit is not a time, cost, or resource budget. It
cannot protect a service from slow dependencies, oversized outputs, or a
model repeatedly requesting the same work.

**Improve it:** Define an overall deadline and per-operation limits, plus
budgets for model responses, tool calls, input/output bytes, and provider
usage or cost when available. Choose an execution model that can enforce
cancellation (for example, async I/O for cooperative dependencies or a
separate process for work that must be forcibly stopped); a thread timeout
alone does not stop a running function. Detect repeated calls and return a
clear budget-exhausted result.

### 6. Failures are not modeled

**Today:** Invalid tool calls raise `ValueError`; invalid model response shapes
and exhausted steps raise `RuntimeError`. Exceptions from model and tool code
propagate unchanged. The CLI has no user-friendly error boundary, and there
are no retries or recovery rules.

**Why it hurts:** Callers cannot reliably distinguish a policy denial from a
bad model response, transient provider outage, tool failure, timeout, or
programming bug. Blind retries would also be unsafe for side-effecting tools.

**Improve it:** Define typed errors and clear failure outcomes. Retry only
known transient failures and only when the operation is safe to repeat;
support idempotency keys for side-effecting operations. Preserve diagnostic
causes for operators while returning sanitized messages to users. Do not
silently convert failures into successful-looking answers.

### 7. There is no observability

**Today:** The harness produces a final string and otherwise emits no
structured trace, timing, event, or usage record.

**Why it hurts:** It is difficult to explain why an answer was produced, find a
slow tool, measure model/tool costs, debug repeated calls, or investigate
failures. Adding ad hoc prints later risks exposing prompts or secrets.

**Improve it:** Emit structured lifecycle events for request start, model
response, policy decision, tool start/end, and final outcome. Correlate them
with request and tool-call IDs. Record durations, sizes, and provider usage
where available. Apply explicit redaction and retention rules; observability
must not become a transcript-leak channel.

### 8. State and context have no policy

**Today:** The conversation list exists only inside one `run_agent` call.
There is no persistence, session identity, context-size budget, truncation,
summarization, or storage policy.

**Why it hurts:** That is appropriate for a tiny demo, but it cannot support
multi-turn applications. Naive persistence would introduce privacy,
retention, tenant-isolation, and replay concerns; naive truncation could drop
important tool results or instructions.

**Improve it:** Make state an explicit dependency with a documented lifecycle.
Separate request-local state from optional durable memory. Enforce ownership
and tenant boundaries, retention and deletion rules, and context/token
budgets. Make truncation or summarization deterministic and test what
information is preserved.

### 9. The demo tool is not a useful retrieval system

**Today:** `search_notes` searches two constants. It lowercases query words,
strips a few punctuation characters, drops a small fixed stop-word list, and
requires every remaining term to appear as a substring in a note.

**Why it hurts:** It is easy to get false matches and missed matches; word
forms, punctuation, synonyms, ranking, source attribution, and larger corpora
are not handled. The demo model also treats the most recent tool message as
the answer regardless of which tool produced it.

**Improve it:** Keep the simple search for teaching the loop, but replace it
for real data with a retrieval component suited to the corpus. Return bounded,
structured results with source identifiers and relevant excerpts. Test
retrieval precision/recall on representative questions. Make the model
adapter and policy layer verify that a result is relevant and permitted
before presenting it.

### 10. The prompt and answer policy are minimal

**Today:** A short constant prompt says to use tools when useful and not claim
facts outside the conversation or tool results. The deterministic demo model
does not actually follow that prompt; it is scripted.

**Why it hurts:** Prompt text is not an enforcement mechanism. It cannot
replace authorization, schema validation, output checks, or citations. A
future model integration may behave differently from the demo.

**Improve it:** Treat prompts as versioned inputs to model behavior, not as a
security boundary. Define answer requirements, source handling, refusal
behavior, and tool-use policy. Enforce hard requirements in code, and run
regression evaluations when prompts or models change.

### 11. The tests prove only a small happy path

**Today:** The eight tests cover a demo round trip, unknown tool names,
unexpected/non-string arguments, positive step limits, exhaustion, ambiguous
responses, and the demo tool schema/result.

**Why it hurts:** They do not prove provider compatibility, cancellation,
timeouts, retries, authorization, privacy, output bounds, replay, concurrency,
or answer quality. Unit tests alone cannot establish production readiness.

**Improve it:** Keep the fast unit tests and add layers:

- Contract tests for every model adapter and tool adapter.
- Boundary tests for malformed messages, schemas, oversized values, and
  mismatched tool registrations.
- Reliability tests for provider errors, tool failures, deadlines, retries,
  cancellation, and idempotency.
- Policy tests proving denied operations never execute.
- End-to-end tests with isolated fake providers and tools.
- Evaluation cases for tool choice, answer correctness, grounding, and
  refusal behavior.
- Operational checks for latency, resource limits, and redaction.

### 12. The CLI and packaging surface are small

**Today:** The CLI accepts one request and a step limit. It does not expose
configuration for a model, tools, timeouts, or policy. Errors are not
translated into concise user messages. The project is a teaching package,
not a configured service.

**Why it hurts:** A real deployment needs an explicit configuration model,
health and lifecycle behavior, compatibility promises, secret management,
deployment controls, and user-facing error semantics. Adding flags without a
coherent configuration and policy model would only spread complexity.

**Improve it:** First settle the library contracts and safety boundaries.
Then provide a validated configuration object and thin CLI/service adapters.
Document supported integrations and compatibility policy. Keep secrets in a
dedicated secret-management system, not command-line arguments or logs.

## A better target shape

Keep the orchestration loop small, but make each boundary explicit. The policy
engine decides whether a requested operation may run; the tool executor
validates and applies resource controls; the adapter translates provider
formats; and events provide a redacted audit trail.

```mermaid
flowchart LR
    User --> Entry["CLI / service API"]
    Entry --> Orchestrator["Orchestrator<br/>state + budgets + deadline"]
    Orchestrator <--> Adapter["Model adapter<br/>typed messages + tool schemas"]
    Adapter <--> Provider["Model provider"]
    Orchestrator --> Policy["Policy decision<br/>identity + permissions + approval"]
    Policy -->|allowed| Validator["Schema + domain validation"]
    Validator --> Executor["Tool executor<br/>limits + isolation"]
    Executor --> Tool["Registered tool"]
    Tool --> Executor
    Executor --> Orchestrator
    Policy -. decision events .-> Events["Redacted tracing / audit"]
    Orchestrator -. lifecycle events .-> Events
    Entry <--> State["Request state / optional memory"]
```

The model may propose an action; it never grants itself permission. The
orchestrator owns budgets and state, while tools receive only the capabilities
and data that policy allows.

## Recommended implementation order

Do not try to solve every production concern in one rewrite. Add a
deterministic step, tests, and a clear acceptance condition for each phase.
For Phase 01 onward, document why each completed phase is better for harness
users before describing its technical implementation. Tie the benefit to
observable behavior and state any limitations; do not imply guarantees beyond
what the phase implements.

| Phase | Deliverable | Exit condition | Status |
| --- | --- | --- | --- |
| 0. Contracts | Typed messages, structured tool calls with IDs, serializable tool schemas, explicit registry invariants | Invalid message/tool shapes are rejected before dispatch; round-trip serialization tests pass | **Complete** |
| 1. Execution controls | Deadlines, bounded inputs/results, separate call/step budgets, cancellation strategy | Hung or over-budget model/tool operations terminate with a typed failure | **Complete** |
| 2. Policy and safety | Principal-aware authorization, approval hooks, least-privilege execution boundary | Tests prove denied calls do not execute; high-risk operations require approval | **Complete** |
| 3. Reliability | Typed errors, safe retry policy, idempotency support | Transient failures recover only where repetition is safe; permanent failures remain visible | **Complete** |
| 4. Observability | Correlated structured events, metrics, redaction | A run can be diagnosed without logging secrets or full sensitive prompts | **Complete** |
| 5. State and retrieval | Explicit state lifecycle, context budgets, sourced retrieval results | Retention/isolation tests and retrieval-quality evaluations pass | **Complete** |
| 6. Provider and evaluation | Provider response metadata, adapter conformance suite, offline golden evaluation set | Adapter behavior and answer quality are measured across success and failure cases | **Complete** |
| 7. Live provider integration | Optional OpenAI Responses API adapter, safe end-to-end model run, opt-in live evaluation | Core installs without the SDK; offline adapter tests pass; an explicitly enabled live test uses a configured model and read-only authorized tool | Planned |

### Phase 00 implementation

The intermediate package now uses role-specific message dataclasses and
strict message serialization/deserialization. Tool calls carry IDs and
JSON-compatible arguments; multiple calls can be represented in one assistant
message and each result is correlated to its call ID. Models receive only
provider-neutral `ToolSpec` values, while local functions stay in the tool
registry. The registry is validated before model execution, and the supported
JSON Schema subset is checked before dispatch. Contract tests exercise
serialization, malformed message shapes, schema validation, registry
invariants, the deterministic demo, and multiple correlated tool results.

This phase intentionally does not claim complete JSON Schema compliance or
implement the later execution, authorization, reliability, observability,
state, retrieval, or provider phases.

### Why Phase 01 is better for harness users

Deadlines, explicit budgets, size limits, and cancellation let callers bound
the work a run may perform and handle cooperative timeouts with a typed error
instead of waiting indefinitely.

### Phase 01 implementation

Model and tool execution now use async contracts, allowing `run_agent` to
cancel awaited work when its overall deadline expires. `ExecutionLimits`
defines that deadline, the model-step and tool-call budgets, and UTF-8 byte
limits for user requests, serialized model responses, combined tool arguments,
final answers, and tool results. Timeout and limit failures use
`ExecutionTimeoutError` and `ExecutionLimitExceededError`; caller cancellation
propagates unchanged. Focused tests cover cancellation, budget boundaries, and
size rejection before dispatch.

This is an intentional breaking change to the intermediate package:
`run_agent` and `execute_tool` are async, model/tool implementations must be
async, and `max_steps` is configured through `ExecutionLimits` rather than a
separate `run_agent` argument. No synchronous compatibility wrappers are
provided. Async implementations must not block the event loop or suppress
cancellation; Python cannot forcibly terminate non-cooperative code.

### Why Phase 02 is better for harness users

Applications can grant capabilities by principal, require explicit approval
for selected operations, and prevent any tool in a denied multi-call response
from running. Tools receive only their validated argument data. These are
application-level controls; they do not sandbox tool code from host-process
privileges.

### Phase 02 implementation

`Principal` carries a trusted application identity and immutable capabilities.
Each `Tool` explicitly declares required capabilities and whether approval is
required. `run_agent` and direct `execute_tool` dispatch both enforce the same
checks; an async approval handler must approve marked calls. The harness
preflights every call in a response before executing any of them, and passes
copies of approved arguments to tools. Denials raise explicit authorization
errors. Tests cover missing capabilities, missing/denied/approved confirmation,
direct execution, and batch preflight.

This phase does not provide an operating-system sandbox or lower the host
process's privileges.

### Why Phase 03 is better for harness users

Known temporary dependency failures can recover without hiding permanent or
unclassified errors. Bounded retries reduce unnecessary user-visible failures,
while requiring explicit idempotency support and a caller key prevents the
harness from blindly repeating side-effecting tool calls.

### Phase 03 implementation

Model and tool implementations classify known temporary and permanent
failures with `TransientOperationError` and `PermanentOperationError`.
`RetryPolicy` sets a maximum attempt count and capped exponential backoff;
only transient failures are considered for retry. Model calls use that policy
directly. Tool calls are retried only when the tool declares
`supports_idempotency=True` and the caller supplies an idempotency key. The
harness scopes that key to the model step, tool name, and tool-call ID, then
reuses it for every attempt. Direct tool execution accepts the same policy and
key.

Unclassified exceptions propagate without retry. A tool's idempotency
declaration is a contract, not an enforcement mechanism: the tool must
durably recognize its supplied keys. Retries do not add jitter and can still
consume provider charges for model requests.

This phase intentionally changes the tool executor signature to accept a
keyword-only `idempotency_key` and requires an explicit
`supports_idempotency` declaration. No compatibility shim makes older
executors appear idempotent.

### Why Phase 04 is better for harness users

Applications can trace one run across model calls, policy decisions, and tool
execution, then inspect timing, byte counts, retry attempts, and outcomes
without sending sensitive prompt or tool payloads to their telemetry system.
Denied operations and failures become explicit events instead of requiring
applications to infer them from the final exception alone.

### Phase 04 implementation

The package now exposes immutable `HarnessEvent` values and an async
`EventHandler` contract. `run_agent` and direct `execute_tool` calls accept an
optional caller-provided `run_id` and event handler; if no ID is supplied, the
harness generates one. Events report run start/completion/failure, model
completion/failure, policy allow/deny, and tool start/completion/failure.
Applicable events carry UTC timestamps, model/tool durations, input and output
byte counts, retry attempts, outcomes, and exception class names. Tool events
include tool-call IDs, and all events for one execution share its run ID.

The event contract intentionally excludes prompt text, tool arguments, tool
results, answers, principal identities, idempotency keys, and exception
messages. The event handler is awaited within the existing execution deadline;
handler failures propagate visibly and can fail a run. Tests cover success,
direct tool execution, denial, payload exclusion, handler failure, and deadline
enforcement.

This phase adds optional keyword-only parameters without changing existing
call sites. It does not include a storage/export backend, retention policy,
metrics aggregation, or provider-specific usage/request metadata; those remain
application or later-phase responsibilities.

### Why Phase 05 is better for harness users

Applications can build multi-turn experiences while keeping sessions scoped
to their trusted principal, and can apply a byte ceiling to each model request.
When stored context grows, the harness removes whole older turns instead of
silently truncating data. Source-attributed retrieval results let applications
show which evidence informed an answer and reject oversized retrieval output
before it reaches a model.

### Phase 05 implementation

`run_agent` accepts optional `session_id` and async `SessionStore` arguments.
The included `InMemorySessionStore` separates records by session and principal,
expires records after a configured retention interval, and supports explicit
deletion. Only complete turns ending in a successful assistant answer are
stored. `ExecutionLimits.max_context_bytes` applies to serialized messages and
tool specifications; if needed, oldest complete stored turns are removed until
the request fits. The system prompt and current turn are never truncated, and
an oversized current turn raises `ExecutionLimitExceededError`.

An optional async `Retriever` returns typed `RetrievedSource` records carrying
a source ID, excerpt, and relevance score. `InMemoryRetriever` implements a
stable token-coverage ranking baseline. The harness validates result shape and
unique source IDs, caps result count and rendered bytes, and labels excerpts as
untrusted evidence in the model context. Focused tests measure ranking on a
small query/corpus set and verify source attribution and size enforcement.

The bundled session store is process-local and non-durable. Applications
providing a store must enforce ownership, atomic writes, retention/deletion,
and per-session concurrency. Persisted turns can contain prompts, tool results,
and retrieved evidence; only successful turns are saved, and external tool
effects are not rolled back if a later operation fails. Expiry is measured
from the last save, with stale in-memory records purged lazily during store
operations; applications must serialize concurrent runs for the same session.
The built-in retriever is not suitable as a general search engine and performs
no source-level authorization; applications must filter results before
returning them.

Phase 05 adds optional arguments and limits without breaking existing call
sites. It adds no compatibility shim or implicit durable backend.

### Why Phase 06 is better for harness users

Provider adapters can expose normalized usage and finish information, while
correlated request IDs help trace model calls without logging prompts,
arguments, results, or answers. An offline integration suite checks tool
selection and fact-grounded answers against a stable set before an application
connects a real provider.

### Phase 06 plan and implementation

The plan was to retain the current `Model` protocol as the provider boundary,
add optional normalized response metadata, propagate only operational metadata
to successful model lifecycle events, and verify the whole flow with an
offline adapter and golden cases. This keeps SDKs and credentials outside the
core harness while still making provider behavior testable.

`ModelResponse` now optionally carries one of the normalized finish reasons,
validated input/output/total token counts, and a provider request ID.
`model.completed` events include these values when supplied. Contract tests
exercise typed messages and tool specifications, structured tool calls,
normalized metadata, and bounded recovery after a classified transient
provider failure. Golden cases cover the demo's release-date and
migration-guide questions and assert tool selection and expected answer facts.

This phase does not include a live vendor adapter or establish the quality of
arbitrary models. The fake adapter validates integration and interface
behavior only; each application must evaluate its actual provider/model on
representative, authorized data. Missing provider usage and request metadata
remain `None`. Optional response fields preserve existing model
implementations, so this phase introduces no breaking change or compatibility
shim.

### Phase 07 result: live provider integration

Phase 07 added one optional OpenAI Responses adapter
(`openai_model.py`, `openai_demo.py`) on branch `phase-07-openai-provider`.
The default install is still provider-free; the adapter is tested offline with
real SDK types and a fake client, and with an opt-in live suite. Provider
function calls remain proposals: only registered local tools pass the policy
checks and execution controls. Plans:
[v1](plans/PHASE_07_IMPLEMENTATION_PLAN.md),
[approved v2](plans/PHASE_07_IMPLEMENTATION_PLAN_V2.md),
[Step 1 and live findings](plans/PHASE_07_STEP1_FINDINGS.md).

Live result (2026-12-16, `openai` 3.70.0, model ID `gpt-6-luna`, one repeat):
L0 to L5, 6 of 6 runs passed; about 1.1k input and 183 output tokens in total
(26 reasoning); 9 requests. L1's date check was widened to accept the date
written in prose, as recorded in the findings. Not exercised live:
`insufficient_quota`, the 409 meaning, rate-limit behavior.

Deferred follow-ups (plan §11), none of them Phase 07 work:

1. Send tool errors, unknown tools and denials back to the model as a repair
   turn.
2. Honor `Retry-After` in `RetryPolicy`.
3. Typed refusal and incomplete outcomes in the `run_agent` result contract.
4. Reasoning and cached token fields in `ModelUsage` and `HarnessEvent`.
5. Pass the remaining deadline to `Model.complete`.
6. Reasoning-item replay through `Message` (the live run showed it is not
   needed for the demo tool).
7. A tooling and layout phase (decision D11): ruff, `ty`, tests next to their
   packages under `src/`. The repo still has many `ruff` and `ty` findings that
   predate Phase 07.
8. Smarter `search_notes` matching, or a real retriever.

Phases can overlap when there is a concrete use case, but do not add a provider
or powerful tool before defining the contracts and policy boundary it must
obey.

## Definition of “intermediate”

An intermediate version should at minimum:

- Preserve the toy's small, testable control loop.
- Use typed and serializable request/response contracts.
- Validate tool schemas and registry consistency before execution.
- Enforce an overall deadline and explicit resource budgets.
- Apply authorization independently from model-generated tool requests.
- Make failures, retries, and cancellation behavior explicit.
- Emit correlated, redacted lifecycle events.
- Test boundary behavior and evaluate model/tool outcomes—not just the happy
  path.

Until the remaining gates are implemented and tested, treat the intermediate
package as an incremental teaching implementation—not a production-ready
agent framework. The toy harness remains the separate educational reference.
