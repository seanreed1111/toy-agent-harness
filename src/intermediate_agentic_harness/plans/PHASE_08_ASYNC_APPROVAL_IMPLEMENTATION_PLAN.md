# Phase 08 Implementation Plan: Asynchronous Tool Approval

> **Status:** Draft for review. Nothing is implemented. Four questions in
> [section 0](#0-questions-for-sean-before-step-1) need your answer before
> Step 1 starts; the most important is whether this phase may break
> `run_agent` ([section 11](#11-breaking-changes)).
>
> **Branch for this plan:** `plan/phase-08-async-approval` (base: `main` at
> `a3a49e6`). Implementation would go on `phase-08-async-approval`.
>
> **Goal:** Let a run that reaches a tool needing approval **stop cleanly and
> hand back an approval request**, instead of awaiting an `approval_handler`
> inside the run's deadline. A later call, made by the same principal with a
> yes or a no, **resumes the run** from exactly where it stopped. Nothing a
> person has not approved ever executes, a stored conversation turn never
> holds a tool call without its result, and the waiting time of a human is
> never charged to the run's deadline.

## Contents

0. [Questions for Sean before Step 1](#0-questions-for-sean-before-step-1)
1. [Proposed decisions](#1-proposed-decisions)
2. [Scope](#2-scope)
3. [How approval works today](#3-how-approval-works-today)
4. [Design](#4-design)
5. [Data contracts](#5-data-contracts)
6. [Resume rules](#6-resume-rules)
7. [Deadline and limits](#7-deadline-and-limits)
8. [SessionStore turn shape](#8-sessionstore-turn-shape)
9. [Events](#9-events)
10. [Configuration](#10-configuration)
11. [Breaking changes](#11-breaking-changes)
12. [Implementation steps](#12-implementation-steps)
13. [Proposed beads issues](#13-proposed-beads-issues)
14. [Files](#14-files)
15. [Acceptance criteria](#15-acceptance-criteria)
16. [Risks](#16-risks)
17. [Deferred follow-ups](#17-deferred-follow-ups)
18. [Repository notes found while planning](#18-repository-notes-found-while-planning)

---

## 0. Questions for Sean before Step 1

Each question has a recommendation. Nothing below is decided until you answer;
the plan is written so that either answer fits without redesign.

| # | Question | Options | Recommendation |
| --- | --- | --- | --- |
| Q1 | **Break `run_agent`, or keep its legacy behavior?** (details and consequences in [§11](#11-breaking-changes)) | **Keep:** `run_agent` and `approval_handler` stay exactly as they are; two new functions, `start_agent_run` and `resume_agent_run`, return a typed outcome. **Break:** `run_agent` itself returns `RunCompleted \| RunPaused`, `approval_handler`, `ApprovalHandler` and `ApprovalRequiredError` are removed, and every caller changes | **Keep**, with `run_agent` rebuilt as a thin wrapper over the same loop (Step 5), so the cost of keeping it is one wrapper, not two engines. It matches the Phase 07 rule that core contracts stay stable (Phase 07 D12) and keeps all 44 `run_agent(` call sites in the intermediate harness and the docs valid. You can still remove the legacy path later as its own breaking change. |
| Q2 | **Tighten `ConversationTurn` so every tool call must be followed by its results?** ([§8](#8-sessionstore-turn-shape)) | Add the pairing check to `ConversationTurn`, or only to the new paused-turn snapshot | **Add it to `ConversationTurn` too.** The harness already never writes a broken turn, so the check only rejects malformed data loaded from a custom `SessionStore`, and fails loudly instead of sending a broken history to the model. It is a (small) breaking change, listed as B3. |
| Q3 | **Order against the session logging plan.** Its Step 4 adds `log_event` calls throughout `harness.py` and `policy.py`; this plan's Step 5 restructures the same loop | Session logging Step 4 first, or Phase 08 first | **Session logging Step 4 first.** It is already approved and touches the same lines with no control-flow change; Phase 08's refactor then carries those call sites along, and the new pause and resume paths log `approval.*` events from day one. Session logging Steps 5 and 6 (provider capture, live check) do not conflict and can go in either order. |
| Q4 | **Run a live check against `gpt-6-luna`?** | No live calls, or one optional gated case (L6) | **No live calls.** The provider adapter is unchanged and a resumed run sends the provider exactly the message shapes of today's two-turn tool cycle, which Phase 07 L0 to L5 already verified. If you want L6 anyway, it sits behind the same cost gate as Phase 07 ([§12, optional Step 11](#optional-step-11-live-check-l6-only-if-q4--yes)). |

## 1. Proposed decisions

These become fixed once you accept the plan. Changing one later means a plan
revision.

| # | Decision | Proposed choice | Reason |
| --- | --- | --- | --- |
| A1 | Entry points | `start_agent_run(...)` and `resume_agent_run(...)`, both returning `RunOutcome = RunCompleted \| RunPaused`. `run_agent` per Q1 | A paused run is a normal outcome, not an error, so it is a return value, not an exception. A typed union makes callers handle both cases |
| A2 | Where a paused run lives | A new `ApprovalStore`, separate from `SessionStore`. The paused state never touches `SessionStore` | `ConversationTurn` must end with an answer; a half-finished turn has no valid place in a `SessionStore`, and keeping it out preserves the turn-shape invariant by construction |
| A3 | Batch semantics | If any call in a model response needs approval, the **whole batch** pauses before **any** call in it executes. One approval request covers every call in the batch that needs approval, with one yes or no | Keeps today's rule that every call in a batch is authorized before any executes ([`harness.py::760-772`](../harness.py#L760-L772)); one pause per batch keeps resume simple |
| A4 | Capability check timing | Capabilities are checked for the whole batch **before** pausing, and again on resume | A person is never asked to approve a call that would be refused anyway; the second check catches capabilities removed while waiting |
| A5 | Who can resolve | Only a principal with the same `principal_id` as the one who started the run. The store is keyed by `(principal_id, approval_id)`, so another principal gets "not found" | Same pattern as `SessionStore` ([`state.py::132`](../state.py#L132)); does not reveal that someone else's approval exists |
| A6 | Single use | `ApprovalStore.claim` atomically removes and returns the record. A second resume of the same id fails with `ApprovalNotFoundError` | Makes resume idempotent in the safe direction: a call can never be executed twice by resuming twice |
| A7 | What the approver approves | The exact `ToolCall` copies stored at pause time. `resume_agent_run` takes only a `bool`; it cannot change arguments | An approval covers what was shown, nothing else |
| A8 | Tool drift | Each paused call stores a fingerprint of its tool (spec, required capabilities, `requires_approval`, `supports_idempotency`). If the registry passed to resume does not match, the run fails with `ApprovalStaleError` | The person approved a specific tool contract; a changed tool needs a new approval |
| A9 | Denial | `resume_agent_run(..., approved=False)` fails the run with the existing `ApprovalDeniedError` and saves nothing, exactly as a denying `approval_handler` does today | Parity with today. Feeding the denial back to the model is the "repair turn" follow-up, still deferred ([§17](#17-deferred-follow-ups)) |
| A10 | Expiry | Every request carries `expires_at` (UTC). Resuming after it fails with `ApprovalExpiredError`; the store prunes expired records | Bounds how long user content and a pending action sit in memory |
| A11 | Deadline | The paused run's deadline ends when it pauses. The resumed run gets a fresh `asyncio.timeout(limits.timeout_seconds)` | Human waiting time is not agent execution time |
| A12 | Step and tool-call budgets | `step` and `tool_calls_used` carry over from the paused run; `ExecutionLimits` are stored with the paused run and reused on resume | A pause cannot be used to reset `max_steps` or `max_tool_calls` for the same user turn |
| A13 | `run_id` | The resumed run keeps the paused run's `run_id` | One logical run, one id across pause and resume; events and session logs correlate without a new field |
| A14 | One pending approval per session | `start_agent_run` with a `session_id` that already has a pending approval fails with `SessionApprovalPendingError` | Prevents two interleaved half-turns in one conversation; the caller resolves (yes or no) first |
| A15 | `execute_tool` | Unchanged in Phase 08; it keeps `approval_handler` | A direct single-call API has no loop to resume; async direct execution can be its own follow-up |

## 2. Scope

### In scope

- New module `approval.py`: request and snapshot types, `ApprovalStore`
  protocol, `InMemoryApprovalStore`, approval lifecycle errors, JSON
  round-trip so an external store can persist a paused run.
- `start_agent_run` and `resume_agent_run` in `harness.py`, built on a shared
  private loop that `run_agent` also uses.
- Turn-shape validation for the paused snapshot (and, per Q2, for
  `ConversationTurn`).
- New lifecycle events (`approval.requested`, `approval.decided`,
  `run.paused`, `run.resumed`) and the `pending` outcome, mirrored into the
  session log schema.
- One setting, `HARNESS_APPROVAL_TTL_SECONDS`.
- An offline demo, `approval_demo.py`, with a demo write tool that requires
  approval.
- Documentation: package README, ARCHITECTURE §5/§8/§10/§11, TUTORIAL, RUNBOOK,
  `projected_changes.md`.

### Out of scope

- Any change to the OpenAI adapter or the `Model` protocol.
- A durable store (SQLite, Redis). The protocol is designed for one; Phase 08
  ships the in-memory store only.
- Approval by a different principal (a manager or reviewer role).
- Per-call decisions inside one batch.
- Sending a denial back to the model as a tool result.
- Async approval for `execute_tool` (A15).
- Parallel tool execution (ARCHITECTURE §19 item 2 stays as is).

## 3. How approval works today

`run_agent` asks the model for a response. For a tool-call response it checks
each call, in order, with `_prepare_tool_call` and `_authorize_with_events`
([`harness.py::760-772`](../harness.py#L760-L772)). Only when every call has
passed does it append the `AssistantToolCallMessage` to the current turn and
execute the calls one by one
([`harness.py::774-791`](../harness.py#L774-L791)).

`authorize_tool_call` ([`policy.py::56-87`](../policy.py#L56-L87)) first
checks capabilities. If the tool has `requires_approval=True` it then
**awaits** the caller's `approval_handler` with detached copies of the spec and
call. That await sits inside the single `asyncio.timeout` that wraps the whole
run ([`harness.py::572-574`](../harness.py#L572-L574)), so a human has
`timeout_seconds` (240 s with the default settings) minus whatever the model
already used to answer, and the process must stay alive the whole time.

```mermaid
sequenceDiagram
    autonumber
    participant App
    participant H as run_agent
    participant M as Model
    participant AH as approval_handler
    participant T as Tool
    App->>H: run_agent(request, approval_handler)
    Note over H: asyncio.timeout(timeout_seconds) starts
    H->>M: complete(messages, specs)
    M-->>H: tool_calls [send_note]
    H->>AH: await approve(principal, spec, call)
    Note over AH: a person must answer here,<br/>inside the run deadline
    AH-->>H: True
    H->>T: run(arguments)
    T-->>H: result
    H->>M: complete(... + result)
    M-->>H: answer
    H-->>App: str
```

Two facts make the change smaller than it looks:

1. **Nothing has executed when approval is asked for.** Every call in the
   batch is authorized before the first one runs.
2. **Nothing is saved until the final answer.** `session_store.save` runs only
   on the answer path ([`harness.py::720-733`](../harness.py#L720-L733)). A
   failed run leaves no trace in the store.

So the run can stop at the approval point with no side effects to undo and no
stored state to repair. Everything needed to continue is in local variables:
`current_turn`, `step`, `tool_calls_used` and the pending response.

## 4. Design

### 4.1 Overview

```mermaid
flowchart TD
    S["start_agent_run(request, approval_store, ...)"] --> G{"session has a<br/>pending approval?"}
    G -->|yes| E1["SessionApprovalPendingError"]
    G -->|no| L["shared loop _drive_run<br/>(fresh deadline)"]
    L --> MC["model.complete"]
    MC -->|answer| SAVE["save ConversationTurn<br/>(if session_store)"] --> RC["RunCompleted(answer)"]
    MC -->|tool calls| P["prepare + capability check<br/>for every call in the batch"]
    P -->|any check fails| F["policy.denied, run.failed<br/>(as today)"]
    P -->|all pass| A{"any call<br/>requires_approval?"}
    A -->|no| X["policy.allowed, execute batch,<br/>append results"] --> MC
    A -->|yes| PUT["approval_store.put(SuspendedRun)"] --> RP["RunPaused(ApprovalRequest)"]

    R["resume_agent_run(approval_id, approved, ...)"] --> C["approval_store.claim<br/>(atomic, single use)"]
    C -->|none| E2["ApprovalNotFoundError"]
    C -->|record| EXP{"expired?"}
    EXP -->|yes| E3["ApprovalExpiredError"]
    EXP -->|no| D{"approved?"}
    D -->|no| E4["ApprovalDeniedError"]
    D -->|yes| CHK["re-check tool fingerprints<br/>and capabilities"]
    CHK -->|fails| E5["ApprovalStaleError or<br/>AuthorizationDeniedError"]
    CHK -->|pass| X2["execute paused batch"] --> L2["continue shared loop<br/>(fresh deadline, carried budgets)"]
    L2 --> MC
```

The loop body is the same in all three entry points. The only new branch in it
is the last decision: "every call passed its capability check, and at least
one needs approval". In `run_agent` that branch awaits `approval_handler` as
today; in `start_agent_run` and `resume_agent_run` it pauses.

### 4.2 Pause and resume, end to end

```mermaid
sequenceDiagram
    autonumber
    participant U as Person
    participant App
    participant H as Harness
    participant AS as ApprovalStore
    participant SS as SessionStore
    participant M as Model
    participant T as Tool

    U->>App: "Send the release note to the team"
    App->>H: start_agent_run(request, principal, approval_store, session_id)
    H->>AS: pending_for_session(session_id, principal_id)
    AS-->>H: none
    Note over H: deadline 1 starts
    H->>SS: load(session_id, principal_id)
    H->>M: complete(history + request)
    M-->>H: tool_calls [send_note(...)]
    Note over H: prepare + capability check pass,<br/>send_note requires approval
    H->>AS: put(SuspendedRun)
    Note over H: deadline 1 ends (run.paused)
    H-->>App: RunPaused(ApprovalRequest)
    App->>U: show the call and its arguments
    Note over U,App: any amount of time, up to expires_at.<br/>The process may restart if the store is durable.
    U->>App: "yes"
    App->>H: resume_agent_run(approval_id, approved=True, principal, ...)
    H->>AS: claim(approval_id, principal_id)
    AS-->>H: SuspendedRun (record removed)
    Note over H: deadline 2 starts, budgets carried over
    H->>T: run(arguments, idempotency_key)
    T-->>H: result
    H->>M: complete(history + partial turn + results)
    M-->>H: answer
    H->>SS: save(..., complete ConversationTurn)
    H-->>App: RunCompleted(answer)
    App->>U: answer
```

### 4.3 Lifecycle of one approval record

```mermaid
stateDiagram-v2
    [*] --> Pending: put (run paused)
    Pending --> Claimed: claim by same principal
    Pending --> Expired: expires_at passes (pruned)
    Claimed --> Denied: approved=False
    Claimed --> Executing: approved=True, checks pass
    Claimed --> Failed: expired / stale / capability lost
    Executing --> Pending: next batch needs approval (new record)
    Executing --> Completed: answer, turn saved
    Executing --> Failed: tool, model, limit or deadline failure
    Denied --> [*]
    Expired --> [*]
    Completed --> [*]
    Failed --> [*]
```

"Claimed" is not stored: `claim` removes the record, so after a claim the
record exists only in the resuming call's memory. A crash between claim and
completion loses the paused turn, the same way a crash mid-run loses a turn
today ([§16](#16-risks)).

## 5. Data contracts

Field lists and signatures only; the implementation follows the steps in
[§12](#12-implementation-steps). All types are frozen dataclasses with
`__post_init__` validation, in the style of `models.py`.

### 5.1 `approval.py`

```python
@dataclass(frozen=True, slots=True)
class PendingToolCall:
    call: ToolCall            # detached copy, exactly what will run
    spec: ToolSpec            # detached copy, shown to the approver
    requires_approval: bool   # False for calls in the batch that only ride along
    tool_fingerprint: str     # sha256 hex of the canonical tool contract (A8)

@dataclass(frozen=True, slots=True)
class ApprovalRequest:        # safe to show to the approving person
    approval_id: str          # uuid4 hex
    run_id: str
    principal_id: str
    session_id: str | None
    step: int
    calls: tuple[PendingToolCall, ...]   # the whole batch, in model order
    requested_at: datetime    # UTC, tz-aware
    expires_at: datetime      # UTC, tz-aware, > requested_at

@dataclass(frozen=True, slots=True)
class SuspendedRun:           # what the store keeps; never shown to the model
    request: ApprovalRequest
    partial_turn: tuple[Message, ...]          # see §8 for its shape rules
    pending_message: AssistantToolCallMessage  # the paused batch
    tool_calls_used: int
    limits: ExecutionLimits                    # A12
    idempotency_key: str | None                # base key from start_agent_run

    def to_dict(self) -> dict[str, JsonValue]: ...
    @classmethod
    def from_dict(cls, value: object) -> SuspendedRun: ...

class ApprovalStore(Protocol):
    async def put(self, run: SuspendedRun) -> None:
        """Store atomically. Fails if the id exists or the session already has one pending."""
    async def claim(self, approval_id: str, principal_id: str) -> SuspendedRun | None:
        """Atomically remove and return the record; None if absent or not this principal's."""
    async def pending_for_session(
        self, session_id: str, principal_id: str
    ) -> ApprovalRequest | None:
        """The unexpired pending request for this session, if any."""

class InMemoryApprovalStore:   # deep-copies in and out; prunes by expires_at
    ...
```

`tool_fingerprint` is `sha256` of the canonical JSON (sorted keys, compact
separators) of `{spec.to_dict(), sorted(required_capabilities),
requires_approval, supports_idempotency}`.

`ExecutionLimits` gains `to_dict()` / `from_dict()` (additive) so a
`SuspendedRun` round-trips through JSON. Messages already round-trip with
`message_to_dict` / `message_from_dict`.

### 5.2 Outcomes and entry points (`harness.py`)

```python
@dataclass(frozen=True, slots=True)
class RunCompleted:
    run_id: str
    answer: str

@dataclass(frozen=True, slots=True)
class RunPaused:
    run_id: str
    approval: ApprovalRequest

RunOutcome: TypeAlias = RunCompleted | RunPaused

async def start_agent_run(
    user_request: str,
    model: Model,
    available_tools: Mapping[str, Tool],
    *,
    principal: Principal,
    approval_store: ApprovalStore,
    approval_ttl_seconds: float = 3600.0,
    limits: ExecutionLimits = ExecutionLimits(),
    retry_policy: RetryPolicy = RetryPolicy(),
    idempotency_key: str | None = None,
    run_id: str | None = None,
    event_handler: EventHandler | None = None,
    session_id: str | None = None,
    session_store: SessionStore | None = None,
    retriever: Retriever | None = None,
) -> RunOutcome: ...

async def resume_agent_run(
    approval_id: str,
    approved: bool,
    model: Model,
    available_tools: Mapping[str, Tool],
    *,
    principal: Principal,
    approval_store: ApprovalStore,
    retry_policy: RetryPolicy = RetryPolicy(),
    event_handler: EventHandler | None = None,
    session_store: SessionStore | None = None,
) -> RunOutcome: ...
```

`resume_agent_run` takes no `limits`, `run_id`, `idempotency_key`,
`session_id` or `retriever`: they come from the record (A12, A13), and
retrieval already happened in the first run (its evidence is in
`partial_turn`). `session_store` is required when the record has a
`session_id`, and must be omitted when it has none.

### 5.3 Errors (all in `approval.py`, all fail closed)

```mermaid
classDiagram
    PermissionError <|-- AuthorizationError
    AuthorizationError <|-- AuthorizationDeniedError
    AuthorizationError <|-- ApprovalRequiredError
    AuthorizationError <|-- ApprovalDeniedError
    AuthorizationError <|-- ApprovalNotFoundError
    AuthorizationError <|-- ApprovalExpiredError
    AuthorizationError <|-- ApprovalStaleError
    AuthorizationError <|-- SessionApprovalPendingError
    ApprovalNotFoundError : unknown, resolved, pruned or not yours
    ApprovalExpiredError : found but past expires_at
    ApprovalStaleError : tool contract changed since the request
    SessionApprovalPendingError : session already has one pending
```

The four new classes are exported from `__init__.py`. `ApprovalRequiredError`
keeps its meaning for `run_agent` and `execute_tool` (Q1 decides whether it
survives).

## 6. Resume rules

These are the rules the resume tests in Step 7 pin down, one test each.

| # | Situation | Result | Events after `run.resumed` |
| --- | --- | --- | --- |
| R1 | Unknown id, already claimed, pruned, or another principal's id | `ApprovalNotFoundError`, before any event | none (no `run.resumed`) |
| R2 | Found, past `expires_at` | `ApprovalExpiredError`; record already removed by the claim | `run.failed` |
| R3 | `approved=False` | `ApprovalDeniedError`; nothing executes, nothing saved | `approval.decided(denied)`, `policy.denied`, `run.failed` |
| R4 | `approved=True`, a tool missing or its fingerprint differs | `ApprovalStaleError`; nothing executes | `approval.decided(allowed)`, `policy.denied`, `run.failed` |
| R5 | `approved=True`, principal lost a required capability | `AuthorizationDeniedError`; nothing executes | `approval.decided(allowed)`, `policy.denied`, `run.failed` |
| R6 | `approved=True`, all checks pass | the paused batch executes in model order, then the loop continues | `approval.decided(allowed)`, `policy.allowed` per call, `tool.*`, ... |
| R7 | The continued loop reaches another approval | a **new** record with a new `approval_id`, same `run_id` | ..., `approval.requested`, `run.paused` |
| R8 | Two concurrent resumes of one id | exactly one claims it; the other gets `ApprovalNotFoundError` | only the winner emits |
| R9 | `session_store` passed for a record without `session_id`, or missing for one with it | `ValueError`, before the claim | none |

**Principal check.** `claim(approval_id, principal_id)` is keyed by the
principal, so only the principal who started the run can resolve it (A5). The
harness cannot know that a person, rather than code, produced the yes; that is
the application's job, as it is for `approval_handler` today. The README will
say so.

**Idempotency.** On resume the paused calls run with
`_scoped_idempotency_key(base_key, call, step=request.step)`
([`harness.py::385-398`](../harness.py#L385-L398)), using the base key stored
in the record. The key is therefore identical to the one the call would have
had without a pause, so a tool that deduplicates by key also deduplicates
across an application-level retry. Single-use claims (A6) mean the harness
itself never runs a paused call twice.

**Arguments.** Calls run with deep copies of the stored `ToolCall.arguments`,
after re-validating them against the current schema with `_prepare_tool_call`.
Because the fingerprint covers the spec, a passing fingerprint means the schema
the approver saw is the schema being enforced.

## 7. Deadline and limits

| Aspect | `run_agent` (today and after) | `start_agent_run` / `resume_agent_run` |
| --- | --- | --- |
| Deadline scope | one `asyncio.timeout` for the whole run, including the approval wait | one per call; ends at the pause; a fresh one on resume (A11) |
| Human wait | counted against `timeout_seconds` | not counted; bounded by `expires_at` (A10) |
| `step` | 0 .. `max_steps - 1` | continues from the paused step; the step that paused is completed on resume, it does not count twice |
| `tool_calls_used` | per run | carried in the record (A12) |
| `max_tool_calls` check for the paused batch | before authorization | before the pause, so a batch over the limit fails instead of pausing |
| `ExecutionLimits` | caller's | caller's at start, stored, reused on resume |
| `run.completed.duration_ms` | whole run | the final segment only; per-segment durations are on `run.paused` and the final event |

The `approval_store.put` call happens **inside** the first deadline. If it
times out or raises, the run fails (`run.failed`) and nothing is paused. If the
`run.paused` event handler raises after a successful `put`, the harness makes a
best-effort `claim` to remove the orphan record before re-raising, so a failed
run never leaves a resumable approval behind.

## 8. SessionStore turn shape

**Invariant:** a turn in a `SessionStore` never holds a tool call without its
results.

Phase 08 keeps it by construction:

1. The paused state goes only to the `ApprovalStore` (A2). `SessionStore.save`
   is still called only on the answer path, with a complete
   `ConversationTurn`.
2. The paused `AssistantToolCallMessage` is kept as `pending_message`, **not**
   appended to `partial_turn`. It is appended on resume only after the
   approval and checks pass, immediately followed by each result, exactly as
   [`harness.py::774-791`](../harness.py#L774-L791) does today.
3. `partial_turn` must satisfy `validate_partial_turn` (new, in `state.py`):
   starts with a `UserMessage`; contains no `AssistantMessage`; every
   `AssistantToolCallMessage` is followed immediately by one
   `ToolResultMessage` per call, with matching `call_id` and `name`, in the
   same order; no `ToolResultMessage` appears anywhere else. `SuspendedRun`
   runs this in `__post_init__`, so `from_dict` rejects a corrupted record.

**Per Q2**, `ConversationTurn.__post_init__`
([`state.py::21`](../state.py#L21)) gets the same pairing rule, so a custom
store that loads a broken turn fails at `validate_conversation_turns` instead
of sending an unpaired history to the model.

What the history looks like after a resumed run, for a request that needed one
tool:

```mermaid
flowchart LR
    U["UserMessage<br/>(request)"] --> R["UserMessage<br/>(retrieval evidence, optional)"]
    R --> TC["AssistantToolCallMessage<br/>(approved batch)"]
    TC --> TR["ToolResultMessage<br/>(one per call)"]
    TR --> A["AssistantMessage<br/>(answer)"]
```

It is identical to the turn `run_agent` saves today for the same exchange, so
`_fit_context` ([`harness.py::114`](../harness.py#L114)) and the OpenAI
request translation need no change.

## 9. Events

### 9.1 `HarnessEvent` changes ([`observability.py::11-31`](../observability.py#L11-L31))

| Change | Values | Fields used |
| --- | --- | --- |
| New `EventType` values | `approval.requested`, `approval.decided`, `run.paused`, `run.resumed` | as below |
| New `EventOutcome` value | `pending` | on `approval.requested` and `run.paused` |
| `approval.requested` | one per call that needs approval | `step`, `tool_call_id`, `tool_name`, `outcome="pending"` |
| `approval.decided` | one per call that needed approval | `step`, `tool_call_id`, `tool_name`, `outcome="allowed"` or `"denied"` |
| `run.paused` | once, at the pause | `duration_ms` (this segment), `outcome="pending"` |
| `run.resumed` | once, after a successful claim | `step` |

No new field is added to `HarnessEvent`. The `approval_id` is deliberately
**not** put in events: events are designed to carry no payloads or handles
that act on the run ([ARCHITECTURE §10](../docs/ARCHITECTURE.md#10-observability-lifecycle-events)),
and an `approval_id` is a capability to resume. The `run_id` (A13) is enough
to correlate.

The `__post_init__` set of allowed event types duplicates the `Literal`; both
are updated together, and a test asserts they are equal.

### 9.2 Exact sequences (pinned by tests)

Start, one tool needing approval:

```text
run.started → model.completed(tool_calls) → approval.requested(pending) → run.paused(pending)
```

Resume, approved, then answer:

```text
run.resumed → approval.decided(allowed) → policy.allowed → tool.started → tool.completed
            → model.completed(stop) → run.completed(success)
```

Resume, denied:

```text
run.resumed → approval.decided(denied) → policy.denied(ApprovalDeniedError) → run.failed
```

`run_agent` with a handler keeps today's sequence, unchanged
(`... → policy.allowed → tool.started ...`); a characterization test pins it
before the refactor.

### 9.3 Session log (structlog channel)

- `HarnessEventMirror.outcome` gains `pending`
  ([`session_log_schema.py::199`](../session_log_schema.py#L199)), and the
  session `Outcome` gains `paused`
  ([`session_log_schema.py::40`](../session_log_schema.py#L40)) so a log file
  for a paused segment ends with `session.finished(outcome="paused")`.
- The existing `approval.requested` / `approval.decided` log models
  ([`session_log_schema.py::403-418`](../session_log_schema.py#L403-L418))
  are reused; `ApprovalRequested` gains optional `approval_id` and
  `expires_at` (the log is a private, full-fidelity record, unlike events).
- Regenerate `session_log.schema.json`. Under the log's own evolution rules
  these are additive (a new allowed value, new optional fields), so
  `SCHEMA_VERSION` stays 1; the change is noted in the schema changelog.
- A resumed segment opens a new log file with the same `run_id` and a later
  timestamp, which the existing naming rule already allows.
- If Q3 is answered "session logging first", Phase 08 also adds
  `start_agent_run_recorded` and `resume_agent_run_recorded` next to
  `run_agent_recorded`. Otherwise that becomes a session-logging follow-up.

## 10. Configuration

| Setting | Env var | Default | Validation | Used by |
| --- | --- | --- | --- | --- |
| `approval_ttl_seconds` | `HARNESS_APPROVAL_TTL_SECONDS` | `3600.0` | `> 0`, `<= 604800` (7 days), finite | `start_agent_run(approval_ttl_seconds=...)` |

No two-choice setting is needed, so there is no new boolean. Which approval
style a run uses is chosen by which function the caller calls, not by a flag:
a flag would let the same call site behave two ways depending on the
environment. `.env.example` and the README's settings table get the new
variable.

## 11. Breaking changes

This section is the question to you: **break, or keep legacy behavior?** The
plan does not decide it. Each item says what changes, who is affected and the
consequences.

| # | Item | If kept (non-breaking) | If broken | Consequences of breaking |
| --- | --- | --- | --- | --- |
| B1 | `run_agent` return type and `approval_handler` | `run_agent` returns `str` and still accepts `approval_handler`; it becomes a wrapper over the shared loop. New code uses `start_agent_run` / `resume_agent_run` | `run_agent` returns `RunOutcome`; `approval_handler`, `ApprovalHandler` and `ApprovalRequiredError` are removed from `run_agent`, `policy.py` and `__init__.py`; `run_agent` requires an `approval_store` whenever a tool needs approval | Every caller changes: 44 `run_agent(` call sites (37 in `tests/intermediate_agentic_harness/test_contracts.py`, plus `demo.py`, `openai_demo.py`, `settings.py` docstring, `test_openai_model.py`, `test_openai_live.py`, `test_provider_evaluation.py`); each must unwrap `RunCompleted.answer`. The approval tests at `test_contracts.py::695` and `::778` are rewritten. README, TUTORIAL and ARCHITECTURE examples change. Any external code that imports `ApprovalHandler` stops importing. `execute_tool` then either keeps `approval_handler` alone (inconsistent) or loses approval-required tools (a further break). The Phase 07 live tests must be re-run to confirm the `str` to `RunCompleted` change, which is a billable run |
| B2 | `EventType` / `EventOutcome` widen | Additive for anyone who ignores unknown values | (same change either way) | An event handler that matches event types exhaustively, or validates `outcome` against the old set, sees unknown values. Nothing in this repository does; `HarnessEventMirror` is updated in the same step |
| B3 | `ConversationTurn` pairing rule (Q2) | Only `SuspendedRun.partial_turn` is checked | `ConversationTurn` rejects a turn with an unpaired tool call or a stray result | A custom `SessionStore` that returns such turns now fails at load with `ValueError` instead of producing a malformed model request. The harness itself never writes such a turn, and `InMemorySessionStore` cannot hold one, so no existing test is affected |
| B4 | Session log `Outcome` and `HarnessEventMirror.outcome` widen | Additive under the log's evolution rules | (same change either way) | A strict external reader of the JSON Schema sees new enum values; `SCHEMA_VERSION` stays 1 |

**Recommendation:** keep B1 non-breaking in Phase 08 (Q1 "keep"), make the B3
tightening (Q2 "yes"), and accept B2 and B4 as additive. If you choose to break
B1, Step 9 is replaced by the alternate Step 9b below, and the plan grows by
roughly one day of mechanical caller updates plus a re-run of the Phase 07
live cases.

## 12. Implementation steps

All steps are offline: no API key, no network, no cost. Each step is
test-first: write the failing tests named in its exit criteria, then the code,
then run the full suite. Each step is one commit and one beads issue.

Baseline on `main` at `a3a49e6`, with
`uv run --extra dev --extra openai pytest -q`: **333 passed, 8 skipped,
1 failed**. The failure is pre-existing and unrelated
([§18](#18-repository-notes-found-while-planning)). "Suite green" below means
no new failures against that baseline.

### Step 0: Decisions and ordering

1. Record your answers to Q1 to Q4 at the top of this file and change its
   status line.
2. If Q3 = "session logging first", finish session logging Step 4 and merge it
   before Step 5 here (Steps 1 to 4 here do not touch the loop and can run in
   parallel).
3. Create the `phase-08-async-approval` branch from `main` and the beads
   issues in [§13](#13-proposed-beads-issues).

**Exit:** answers recorded; baseline re-run and matching.

### Step 1: Contracts and errors (`approval.py`, `execution.py`)

Implement `PendingToolCall`, `ApprovalRequest`, `SuspendedRun`, the
fingerprint function, the four errors, and `ExecutionLimits.to_dict` /
`from_dict`.

**Exit (tests in new `test_approval_contracts.py`):** every validation rule
rejects bad input (empty ids, naive datetimes, `expires_at <= requested_at`,
negative step, a call in `calls` that is not in `pending_message`, a
request in which no call needs approval); `SuspendedRun` round-trips through
`json.dumps(to_dict())` and `from_dict` equal to the original; the fingerprint
is stable across dict ordering and changes when any of its four parts change;
inputs are never mutated.

### Step 2: `ApprovalStore` and `InMemoryApprovalStore`

**Exit (tests):** `put` then `claim` returns an equal deep copy; a second
`claim` returns `None`; a different principal's `claim` returns `None` and
leaves the record; `put` fails for a duplicate id and for a second pending
record in the same `(principal, session)`; `pending_for_session` returns the
request and ignores expired ones; expired records are pruned on every call;
two `claim`s run with `asyncio.gather` return exactly one record;
`validate_approval_store` rejects synchronous methods (same pattern as
`validate_session_store`, [`state.py::140`](../state.py#L140)).

### Step 3: Turn-shape validation (`state.py`)

Add `validate_partial_turn`. Per Q2, add the pairing rule to
`ConversationTurn`.

**Exit (tests):** table-driven cases for each rule in [§8](#8-sessionstore-turn-shape):
paired, unpaired call, extra result, wrong `call_id`, wrong order, a stray
`AssistantMessage` in a partial turn. All existing session tests pass
unchanged.

### Step 4: Events (`observability.py`, `session_log_schema.py`)

Add the four event types and the `pending` outcome; widen the session log
literals; regenerate `session_log.schema.json`.

**Exit (tests):** the `Literal` and the `__post_init__` set are equal (new
test); `make_event` accepts each new type; the schema staleness test passes
after regeneration; all existing event tests pass unchanged.

### Step 5: Characterize, then extract the shared loop (`harness.py`)

1. **First**, add characterization tests for `run_agent` that pin today's
   exact event sequences and saved turns for: answer without tools; one tool;
   a two-call batch; approval granted; approval denied; missing handler;
   capability denied; step limit; tool-call limit; timeout during approval.
2. Then move the loop body into a private `_drive_run(state, ...)` that works
   on a private mutable `_RunState` (`current_turn`, `step`,
   `tool_calls_used`, `history_turns`, `run_id`, `limits`, `idempotency_key`).
   The batch-authorization branch takes a strategy: "await the handler"
   (`run_agent`) or "pause" (new entry points). No behavior change.

**Exit:** the characterization tests and the whole suite pass unchanged;
`run_agent`'s signature and return type are untouched (under Q1 "keep").

### Step 6: Pause (`start_agent_run`)

**Exit (tests in new `test_async_approval.py`, using `DemoModel`-style
scripted fakes):**

- a call needing approval returns `RunPaused`; **no** `tool.started` event,
  the tool's call counter is 0, and `session_store` was never saved;
- the store holds exactly one record whose `partial_turn` passes
  `validate_partial_turn` and does not contain the pending message;
- the event sequence equals [§9.2](#92-exact-sequences-pinned-by-tests);
- a batch with one approval call and one ordinary call pauses before the
  ordinary call runs, and the request lists both, flagged correctly;
- a capability failure anywhere in the batch fails the run as today, and
  nothing is stored;
- a batch over `max_tool_calls` fails instead of pausing;
- a failing `put` gives `run.failed` and nothing stored; a failing
  `run.paused` handler leaves no record (compensating claim);
- `SessionApprovalPendingError` when the session already has a pending record;
- `expires_at - requested_at == approval_ttl_seconds`; invalid TTLs rejected.

### Step 7: Resume (`resume_agent_run`)

**Exit (tests):** one test per row R1 to R9 in [§6](#6-resume-rules), plus:

- the saved `ConversationTurn` after a resumed run is equal to the one
  `run_agent` with an approving handler saves for the same script;
- the tool receives the same scoped idempotency key with and without a pause;
- carried budgets: a run that paused at step `max_steps - 1` gets exactly one
  more model call after resume; `tool_calls_used` continues;
- a fresh deadline: with a slow scripted model, the first segment uses most
  of `timeout_seconds` and the resumed segment still completes; a resumed
  segment that overruns raises `ExecutionTimeoutError`;
- a second approval in the resumed run (R7) pauses with a new id and the same
  `run_id`;
- a `SuspendedRun` serialized to JSON, loaded by a second store instance, and
  resumed there completes (simulates a durable store across a restart).

### Step 8: Settings, exports, demo

1. `Settings.approval_ttl_seconds` with the validation in [§10](#10-configuration);
   `.env.example` entry; tests in `test_settings.py` for default, env override
   and bounds.
2. Export `start_agent_run`, `resume_agent_run`, `RunCompleted`, `RunPaused`,
   `RunOutcome`, `ApprovalRequest`, `PendingToolCall`, `SuspendedRun`,
   `ApprovalStore`, `InMemoryApprovalStore` and the four errors from
   `__init__.py`.
3. Add a demo write tool, `save_note` (`requires_approval=True`,
   `supports_idempotency=True`, capability `notes:write`), to `tools.py` as a
   separate factory, `create_approval_demo_tools()`, so `create_demo_tools()`
   and the Phase 07 live cases are unchanged.
4. Add `approval_demo.py`: start a run, print the approval request, read
   `y`/`n` from stdin, resume, print the outcome. Offline, scripted model.

**Exit:** `uv run python -m intermediate_agentic_harness.approval_demo`
works offline for both answers; the existing demo is unchanged.

### Step 9: Documentation

Package README (new "Asynchronous approval" section, the A-decisions in plain
words, the application's responsibility for proving a person said yes),
ARCHITECTURE (§5 loop, §8 policy, §10 events, §11 state, §16 errors, §19 gaps,
code reference index), TUTORIAL (a new section that builds pause and resume
on the running example, with an updated diagram), RUNBOOK (expired, not-found,
stale and session-pending errors), `projected_changes.md` (Phase 08 row).
Also fix the stale status lines listed in ARCHITECTURE §19 item 10.

**Exit:** every code reference in the changed docs points at a real line;
the docs say nothing the code does not do.

### Alternate Step 9b: only if Q1 = "break"

Before Step 9: change `run_agent` to return `RunOutcome` and take
`approval_store`; remove `approval_handler`, `ApprovalHandler` and
`ApprovalRequiredError`; decide `execute_tool` per B1; update every caller
listed in B1; then re-run the Phase 07 live cases L0 to L5 behind the
Phase 07 gate (a billable run, so it needs your yes on cost first).

### Optional Step 11: live check L6 (only if Q4 = "yes")

**Gate before any billable call** (same as Phase 07): key in `OPENAI_API_KEY`
from a secret store or the git-ignored `.env`; project budget confirmed;
`gpt-6-luna` reachable. Then add L6 to `openai_evaluations.json`: the model is
asked to save a note, the run pauses, the test resumes with a yes, and the
answer must mention the saved note. One repeat. Results go to
`.live-results/` as in Phase 07.

## 13. Proposed beads issues

Not created yet: `bd` is not installed in the workspace where this plan was
written, and the beads database lives on your computer (Dolt, pushed to
`refs/dolt/data`). Create them in Step 0 with `bd create`, each blocking the
next unless noted.

| # | Title | Type | Blocked by |
| --- | --- | --- | --- |
| 1 | Phase 08: record Q1-Q4 answers and re-run baseline | task | none |
| 2 | Phase 08: approval contracts, errors and JSON round-trip | feature | 1 |
| 3 | Phase 08: ApprovalStore protocol and InMemoryApprovalStore | feature | 2 |
| 4 | Phase 08: partial-turn and ConversationTurn pairing validation | feature | 1 |
| 5 | Phase 08: approval and pause lifecycle events + session log schema | feature | 1 |
| 6 | Phase 08: characterize run_agent and extract shared loop | task | 1 (and session logging Step 4 if Q3 = first) |
| 7 | Phase 08: start_agent_run pauses on approval | feature | 3, 4, 5, 6 |
| 8 | Phase 08: resume_agent_run with expiry, principal and drift checks | feature | 7 |
| 9 | Phase 08: approval TTL setting, exports and offline approval demo | feature | 8 |
| 10 | Phase 08: docs for async approval | task | 9 |
| 9b | Phase 08: break run_agent to RunOutcome (only if Q1 = break) | feature | 9; blocks 10 |
| 11 | Phase 08: live L6 approval case (only if Q4 = yes; cost gate) | task | 9 |

## 14. Files

| File | Change |
| --- | --- |
| `src/intermediate_agentic_harness/approval.py` | new: types, store, errors |
| `src/intermediate_agentic_harness/harness.py` | shared loop, `start_agent_run`, `resume_agent_run`, outcome types |
| `src/intermediate_agentic_harness/state.py` | `validate_partial_turn`; `ConversationTurn` pairing (Q2) |
| `src/intermediate_agentic_harness/execution.py` | `ExecutionLimits.to_dict` / `from_dict` |
| `src/intermediate_agentic_harness/observability.py` | event types and outcome |
| `src/intermediate_agentic_harness/session_log_schema.py`, `session_log.schema.json` | widened literals, optional fields, regenerated schema |
| `src/intermediate_agentic_harness/settings.py`, `.env.example` | `approval_ttl_seconds` |
| `src/intermediate_agentic_harness/tools.py` | `create_approval_demo_tools()` |
| `src/intermediate_agentic_harness/approval_demo.py` | new offline demo |
| `src/intermediate_agentic_harness/__init__.py` | exports |
| `src/intermediate_agentic_harness/policy.py` | unchanged under Q1 "keep"; trimmed under "break" |
| `tests/intermediate_agentic_harness/test_approval_contracts.py` | new |
| `tests/intermediate_agentic_harness/test_async_approval.py` | new |
| `tests/intermediate_agentic_harness/test_contracts.py` | characterization tests; pairing cases |
| `tests/intermediate_agentic_harness/test_settings.py` | TTL setting |
| README, `docs/ARCHITECTURE.md`, `docs/TUTORIAL.md`, `RUNBOOK.md`, `projected_changes.md` | docs |

## 15. Acceptance criteria

1. A tool marked `requires_approval=True` never executes through
   `start_agent_run` / `resume_agent_run` without a `resume_agent_run(...,
   approved=True)` by the same `principal_id`, before `expires_at`, against an
   unchanged tool contract.
2. A paused run leaves no `SessionStore` write and no `tool.started` event.
3. Every turn the harness saves passes the pairing rule; a resumed run saves
   the same turn as an approving `run_agent` for the same script.
4. An approval id can be used once; concurrent resumes execute the batch at
   most once.
5. Human wait time is not charged to `timeout_seconds`; step and tool-call
   budgets are not reset by a pause.
6. Denied, expired, stale, not-found and session-pending cases each raise
   their typed error with the event sequence in [§6](#6-resume-rules).
7. A `SuspendedRun` survives a JSON round-trip and can be resumed by a fresh
   store instance.
8. Under Q1 "keep", every pre-existing test passes unchanged and `run_agent`'s
   signature is identical. Under "break", every caller is migrated and the
   Phase 07 live cases pass again.
9. `uv run --extra dev --extra openai pytest -q`, `ruff check` and `ty check`
   are clean apart from the pre-existing failure in §18 (or that failure is
   fixed separately first).
10. The offline approval demo works for yes and no; the docs match the code.

## 16. Risks

| Risk | Mitigation |
| --- | --- |
| A crash between `claim` and completion loses the paused turn | Same loss as a crash mid-run today. Tools with idempotency keys deduplicate if the app retries the whole request. A lease-based claim is a follow-up ([§17](#17-deferred-follow-ups)) |
| The loop refactor changes behavior silently | Characterization tests land before the refactor (Step 5) and must pass unchanged |
| `SuspendedRun` holds user content and tool arguments in clear text | In-memory only in Phase 08, deep-copied, pruned at `expires_at`; the README states it, as it does for `SessionStore` |
| An external store implements `claim` without atomicity | The protocol docstring states the compare-and-remove requirement; the in-memory store has a concurrency test that a custom store can copy |
| Merge conflicts with session logging Step 4 | Q3 ordering; Steps 1 to 4 here avoid `harness.py` entirely |
| The model's behavior after a long pause | Not a harness concern: the resumed request is the same message history; provider state is not used (`store=False`, Phase 07 D8) |

## 17. Deferred follow-ups

- Send a denial back to the model as a fixed, content-free tool result so it
  can answer ("I didn't send it"), instead of failing the run. Same design
  question as the Phase 07 "repair turn".
- Per-call decisions inside one batch.
- An approver distinct from the requester (role-based approval).
- A durable store (SQLite) and a lease on `claim` for crash recovery.
- Async approval for `execute_tool`.
- A wall-clock cap across all segments of one logical run.
- Removing the legacy `approval_handler` path, if Q1 = "keep" now.

## 18. Repository notes found while planning

These were noticed, not changed:

1. **One test fails on `main` today.**
   `tests/test_git_secrets_allowlist.py::test_every_prohibited_match_in_tracked_files_is_an_allowed_fake`
   flags three credential-like strings on lines 94 to 96 of the test file
   itself. It comes from the latest commit, `a3a49e6`. Worth a small fix
   before Phase 08 starts so "suite green" means green.
2. **The test suite needs the `openai` extra to collect.**
   `test_session_facts.py` imports `httpx2`, which arrives with the `openai`
   extra, so `uv run --extra dev pytest` stops with a collection error. The
   Phase 07 plan expected the core suite to run without the extra.
3. **No license file.** The repository has no `LICENSE` and no `license` field
   in `pyproject.toml`. Your standard is MIT; adding it is a one-file change
   outside this phase.
4. **Actions settings and zizmor.** The Actions settings could not be read
   from this workspace (the API path is blocked here), and there is no zizmor
   configuration or workflow. The one workflow, `secrets.yml`, already pins
   actions to full SHAs, sets `permissions: contents: read`, and checks out
   with `persist-credentials: false`. A zizmor run in CI would be a separate
   small change.
