# Per-session structured logging with structlog — implementation plan

Status: **approved; steps 1 to 3 done, steps 4 to 6 not yet implemented.** Written 2026-12-15; all
recommendations below were approved by the owner on 2026-12-15.

### Approved decisions (summary)

| Id | Decision |
| --- | --- |
| Naming | Files are named `<UTC timestamp>-<run_id>.jsonl`; `session_id` is a field on every line when present |
| L1 | Separate full-fidelity structlog channel; `HarnessEvent` and every existing contract stay unchanged (no schema change to existing types, D12); each `HarnessEvent` is mirrored as `harness.event` |
| L2 | `run_agent_recorded` / `execute_tool_recorded` wrappers; `run_agent` signature untouched |
| L3 | Ambient `ContextVar` logger, per-session structlog logger, no global `structlog.configure()` |
| L4 | Synchronous append, flush every line, `fsync` on close |
| L5 | Structural, processor and test-based secret redaction; prompts and tool output are not redacted |
| L6 | `HARNESS_SESSION_LOG_IS_ON` (default `false`), `HARNESS_SESSION_LOG_DIR` (default `logs/sessions`) |
| L6a | 7-day retention (`HARNESS_SESSION_LOG_RETENTION_DAYS=7`), pruned at session open |
| L7 | `structlog` as a core dependency, latest version, no pin |
| L8 | Typed pydantic event models with a generated JSON Schema (the new log's own contract, §4a) |
| §6.5 | SDK debug-log bridge first; the spike showed it lacks headers, so add an `httpx2` response event hook (option C); `with_raw_response` not needed |
| Risks | Accept clear-text logs (off by default, git-ignored, retention-limited), no per-step message dedup, no content-redaction option yet |

## 1. Goal

When the intermediate harness runs against a real model, every run leaves one
file that records **everything that happened**, as structured events, so a
person (or a script) can reconstruct the run end to end without re-running it.

- One file per run, from start until it completes **or** terminates (error,
  timeout, step/tool limit, cancellation, Ctrl-C).
- File name: `<UTC timestamp>-<run_id>.jsonl`, in a log directory.
- One JSON object per line, written with `structlog`.
- Full fidelity by default: prompts, answers, tool arguments and results, raw
  provider payloads, retries, policy decisions, limits, timings, tokens, errors
  with tracebacks. Secrets are the one thing that never gets written.

### Terminology (read this first)

The harness already uses the word *session* for something else:
`session_id` + `SessionStore` is a **conversation that spans several runs**.
What you described ("one end to end run until completion or termination") is
what the harness calls a **run**, identified by `run_id` (auto-generated UUID4
hex when not supplied).

| Your word | Harness concept | Identifier | In the file name |
| --- | --- | --- | --- |
| session (one end-to-end run) | run | `run_id` | yes: `<timestamp>-<run_id>.jsonl` |
| (not mentioned) | conversation | `session_id` | no; recorded inside as a field when present |

**Decision (approved):** name files by `run_id`. Rationale:
`session_id` is optional and, when set, shared by many runs, so
`<timestamp>-<session_id>` would put several runs in one name (the timestamp
would still keep them apart, but "which run was this" becomes ambiguous). The
code and docs will call the feature "session log" (your term) and state once
that it maps to `run_id`. `session_id`, when given, is on every line so
conversation-level grouping is a `jq` filter away.

## 2. What exists today, and the constraint it creates

- `observability.py` defines `HarnessEvent` (10 lifecycle event types) and
  `emit_event`. It carries **metadata only**: byte counts, durations, token
  counts, attempts, error type names. By design (decision D12 and the Phase 07
  results record) it never carries prompts, answers, tool arguments or tool
  output, and it is a frozen public contract with tests.
- `run_agent` / `execute_tool` already call `emit_event` at every lifecycle
  point, which is a convenient single choke point.
- Nothing is written to disk. `.live-results/*.jsonl` is a per-test summary
  (no content), not a run log.
- Gaps against "absolutely everything": message content, tool arguments and
  results, retrieval excerpts, the exact provider request and raw response
  (including reasoning items), retry attempts and backoff sleeps, the error
  message and traceback (only `error_type` is kept), context trimming, session
  store load/save, policy details, the configuration and tool registry the run
  used, SDK-level HTTP logs.

**Constraint:** D12 says `run_agent`, `HarnessEvent`, `Model` and friends stay
unchanged. This plan respects it (see decisions L1 and L2). The new log is a
second, richer channel next to `HarnessEvent`, not a replacement for it.

## 3. Design decisions

Each decision lists the sound options and ends with a recommendation.

### L1. Where the full-fidelity data lives

| Option | What it means | Verdict |
| --- | --- | --- |
| A. Put payloads into `HarnessEvent` | Add `content`, `arguments`, `raw` fields | Breaks D12 and the metadata-only contract that makes the event stream safe to ship to metrics systems. |
| B. Separate structlog channel | New module logs rich events; `HarnessEvent` stays as is | Keeps the safe summary stream and adds the full record. |
| C. Only mirror `HarnessEvent` into structlog | Cheap, but content is still missing | Does not meet "absolutely everything". |

**Recommendation: B**, plus mirror every `HarnessEvent` into the log from
`emit_event` (one line, no drift, automatic parity with the public stream).

### L2. How a run opens and closes its file

| Option | What it means | Verdict |
| --- | --- | --- |
| A. New optional `recorder` argument on `run_agent` | Matches the existing DI style (`event_handler`, `retriever`, ...) | Changes the `run_agent` signature, which D12 freezes. Additive, but still an exception to a stated rule. |
| B. Wrapper `run_agent_recorded(...)` in a new module | Same arguments as `run_agent` plus a recorder; opens the file, logs `session.started`, calls `run_agent(..., run_id=run_id)`, logs `session.finished` in `finally` | `run_agent` keeps its signature. Callers pass `run_id` already supported today. |
| C. Global configure-once, auto-open inside `run_agent` | Hidden global state, file opened from deep inside | Hard to test; surprising side effects for library users. |

**Recommendation: B.** It honours D12, is explicit, and the real-LLM entry
point (`openai_demo.py`) is the only caller that needs it. The deep call sites
(`harness.py`, `reliability.py`, `openai_model.py`, `policy.py`) log through an
**ambient** helper (L3), so no argument is threaded through the code.

### L3. Ambient logger: a `ContextVar`, not a global structlog config

The package must not call `structlog.configure()` (that would take over the
application's logging) and must not print anything when logging is off
(structlog's default config prints to stdout, which would pollute the offline
demo and tests).

- A `ContextVar[SessionLog | None]` holds the active session's logger.
- `log_event(event)` (module-level, takes a typed event model, see §4a) looks it up; if
  there is none it returns immediately. So all instrumented code is a no-op
  unless a recorder opened a session, and concurrent runs
  (`asyncio.gather`) each see their own file because asyncio tasks copy the
  context.
- Each session builds its **own** logger with
  `structlog.wrap_logger(structlog.WriteLogger(file), processors=[...])`. No
  global state, no shared counters.

**Recommendation:** exactly this. Alternative considered and rejected: one
global router keyed by `run_id` (more moving parts, and a global that tests
must reset).

### L4. File I/O: synchronous append, flush every line

| Option | Verdict |
| --- | --- |
| A. Synchronous write + flush per line | Simple, strictly ordered, survives a crash or kill with everything up to the last line. A local append takes well under a millisecond against model calls that take seconds. |
| B. `QueueHandler`/`QueueListener` background thread | Non-blocking, but loses buffered lines on hard termination, which is exactly when you need the log. More machinery. |

**Recommendation: A.** `os.fsync` once when the session closes. Revisit B only
if profiling shows event-loop stalls (very large payloads on slow disks).

### L5. Redaction

"Everything" excludes credentials. Defence in depth:

1. Structural: the API key is a `SecretStr`; the settings snapshot uses
   `model_dump()`, which masks it. The key is never passed to a log call.
2. A processor scrubs (a) any value whose key is `authorization`, `api_key`,
   `x-api-key`, `openai_api_key` (case-insensitive), and (b) any occurrence of
   the literal configured key and the pattern `sk-[A-Za-z0-9_-]{16,}` anywhere
   in string values (replaced by `[REDACTED]`).
3. A test plants a fake key, runs the full bridge including SDK debug logging,
   and asserts the key appears nowhere in the file.

**Recommendation:** all three. Prompts and tool output are **not** redacted
(you asked for everything); see §8 for the consequences.

### L6. Turning it on

Follows the project's settings rules (one source of config, boolean names that
read as true sentences, `false` as the safe default).

| Setting (env var) | Field | Default |
| --- | --- | --- |
| `HARNESS_SESSION_LOG_IS_ON` | `session_log_is_on: bool` | `false` |
| `HARNESS_SESSION_LOG_DIR` | `session_log_dir: Path` | `logs/sessions` |
| `HARNESS_SESSION_LOG_RETENTION_DAYS` | `session_log_retention_days: int` (`ge=1`) | `7` |

`Settings.session_recorder()` builds the recorder (same pattern as
`execution_limits()` and `retry_policy()`), returning a no-op recorder when
`session_log_is_on` is false. `openai_demo.py` uses it; `.env.example` ships
`HARNESS_SESSION_LOG_IS_ON=true` (commented guidance: set it for real-model
runs). Offline tests and the offline demo stay silent by default.

**Recommendation:** default `false` in code (the safe default, keeps offline
runs and CI free of files), `true` in your `.env`.

### L6a. Retention: 7 days

Session files older than `session_log_retention_days` (default **7**) are
deleted automatically.

| Option | Verdict |
| --- | --- |
| A. Prune when a session opens | No scheduler or daemon; cleanup happens exactly when new files are being created, so the directory cannot grow unchecked while the harness is in use. The cost is one directory listing per run. |
| B. Background timer or OS scheduled task | More moving parts, and a task that runs when the harness does not is pointless. |
| C. Manual cleanup only | Does not meet the requirement. |

**Recommendation: A.** Rules, all covered by tests:

- Age is taken from the UTC timestamp in the **file name**, not the file's
  modified time (copying or touching a file must not change its fate). A file
  whose name does not match `<timestamp>-<run_id>.jsonl` is never touched, so
  nothing else in the directory can be deleted.
- Cutoff is `now - retention_days` (7 x 24 h), computed in UTC.
- The file for the session being opened is never a candidate.
- Pruning is best-effort: a file that cannot be deleted (open elsewhere,
  permissions) is skipped with a `retention.skipped` line in the new session's
  log; it never blocks or fails the run.
- Each pass logs `retention.pruned` (count, bytes freed, the deleted names,
  the cutoff) as the second line of the new session, so deletions are auditable.
- Only runs when logging is on; with it off, nothing is created or deleted.
- A long-running process that opens many sessions prunes at each open; that is
  cheap and idempotent.

### L7. Dependency

`structlog` 26.1.0 (latest on PyPI as of 2026-12-15; confirmed with
`pip index versions structlog`). Add as a **core** dependency, not an extra:
it is small and pure Python, and the ambient helper is imported by
`harness.py`, so an optional extra would force import guards through the
offline path. Add with `uv add structlog` (latest, no pin; nothing known that
requires a cap), which updates `pyproject.toml` and `uv.lock`.

## 4. Log format

JSON Lines (`.jsonl`), UTF-8, one event per line, keys sorted for diffability.

Fields present on **every** line (added by processors):

| Field | Meaning |
| --- | --- |
| `timestamp` | UTC ISO-8601 with microseconds (`TimeStamper(fmt="iso", utc=True)`) |
| `seq` | 1, 2, 3, ... strictly increasing per file; gaps mean lost lines |
| `elapsed_ms` | Monotonic milliseconds since `session.started` (immune to clock changes) |
| `event` | Dotted event name from the catalog (§5) |
| `level` | `debug`, `info`, `warning`, `error` |
| `run_id` | This run |
| `session_id` | Conversation id, when the run has one |
| `step` | Model turn index, when applicable |
| `schema_version` | Integer, on `session.started` only; bump when fields change meaning |

Rules:

- Event names are the discriminator values of the typed event models (§4a);
  a test fails if the catalog below and the models drift.
- Values are JSON-native. Anything else goes through a `default=` fallback that
  stores `repr()` plus the type name rather than raising.
- Exceptions use structlog's `dict_tracebacks` (structured frames, locals off)
  under `exception`, plus `error_type` and `error_message` as plain fields.
- **Logging must never break or change a run.** The sink swallows its own
  failures (disk full, bad path, unserialisable value), writes one warning to
  `stderr`, and counts the loss in `session.finished.dropped_events`.
- Large values are written in full. No truncation by default (decision: you
  asked for everything). The byte size is added next to each large field as
  `<field>_bytes` so a reader can skim without loading the text.

## 4a. The logging contract

This is the promise the file makes to anyone who reads it (you, `jq`, DuckDB, a
future viewer, a test). §5 lists *which* events exist; this section fixes *what
every event looks like* and what is guaranteed about a whole file.

### How the contract is expressed (decision L8)

| Option | Verdict |
| --- | --- |
| A. Free-form: `log_event("model.request", step=1, ...)` plus a registry of names | Cheap, but nothing stops a typo in a field name, a field changing type, or a call site forgetting a field. The contract lives only in prose. |
| B. Typed: one frozen pydantic model per event, a discriminated union (`event` is the discriminator), `log_event(ModelRequest(step=1, ...))` | The contract is code. Wrong or missing fields fail in tests, `ty` checks call sites, and JSON Schema is generated from the same models. pydantic is already a dependency (settings). |

**Recommendation: B.** New module `session_log_schema.py` holds the models and
`SessionLogLine` (the union). A committed `session_log.schema.json`, generated
from them, is checked by a test so the schema file cannot drift from the code.
`log_event` accepts one model instance; if constructing it fails (a bug in a
call site), the failure is swallowed and counted in `dropped_events`, because a
logging bug must never break a run. In tests it is re-raised so the bug is
found. (This replaces the `log_event(name, **fields)` signature sketched in
L3 and §6.3.)

### Envelope: on every line

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `event` | string | yes | Dotted name, `domain.action`, lowercase, from the registry |
| `timestamp` | string | yes | UTC, ISO-8601, microseconds, ends in `Z` (`2026-12-15T15:30:45.123456Z`) |
| `seq` | integer | yes | Starts at 1, increases by exactly 1 per line |
| `elapsed_ms` | number | yes | Monotonic ms since `session.started`; never decreases |
| `level` | string | yes | `debug` \| `info` \| `warning` \| `error` (closed set) |
| `run_id` | string | yes | The original id, even if the file name had to sanitise it |
| `session_id` | string | when the run has one | Conversation id |
| `step` | integer >= 0 | when it applies | Model turn index |
| `schema_version` | integer | `session.started` only | Starts at 1 |

Everything else is event-specific and is defined by that event's model.

### Field rules

1. **Absent means not applicable; `null` means unknown.** A field that does not
   apply to an event is omitted, never written as `null`. `null` is reserved for
   "applies, but the value is not known" (for example `usage: null` when the
   provider returned no token counts; the harness already refuses to invent
   numbers).
2. **Units are in the name.** Durations `*_ms` (number), sizes `*_bytes`
   (integer, UTF-8 bytes of the JSON/text), limits and counts plain integers,
   `*_seconds` only for configured values copied from settings.
3. **Closed sets are enums** and documented: `outcome` (`success`, `failure`,
   `cancelled`, `timeout`, `limit_exceeded`, `interrupted`, plus the existing
   lifecycle outcomes `allowed`, `denied`), `finish_reason` (the normalised set
   the harness already validates), `level`.
4. **Text is verbatim.** Prompts, answers, tool output and excerpts are stored
   exactly as the harness saw them, with JSON escaping only. A large text field
   `foo` gets a sibling `foo_bytes`. No truncation.
5. **Reuse existing shapes, do not invent new ones.** Messages use
   `message_to_dict`, tool specs use `ToolSpec.to_dict`, tool calls use
   `{call_id, name, arguments}`, limits and retry policy use their dataclass
   field names. Provider payloads are stored under `raw` as
   `model_dump(mode="json")`, untouched, so provider vocabulary never leaks
   into harness fields.
6. **Errors have one shape** wherever they appear:
   `error: {type, module, message, retryable, transient, cause?, traceback?}`.
   `type` is the class name, `retryable` says whether the harness considers a
   retry safe, `cause` repeats the shape for `__cause__`, `traceback` is
   structlog's structured form. Provider errors add `status_code`, `code`,
   `request_id`.
7. **Secrets** are replaced by the literal `[REDACTED]`; the key's name stays,
   so a reader can see that something was removed.
8. **IDs** are opaque strings: `run_id`, `session_id`, `call_id`,
   `provider_request_id`. Nothing parses them.
9. **No binary, no NaN/Infinity** (`allow_nan=False`). Non-serialisable values
   are stored as `{"repr": "...", "type": "..."}`.

### Correlation keys (how events pair up)

| Pair | Joined on |
| --- | --- |
| `model.request` and `model.response` / `model.error` | `step` + `attempt` |
| `provider.request` and `provider.response` / `provider.error` | `step` + `attempt` |
| `tool.requested`, `policy.checked`, `approval.*`, `tool.attempt_*`, `tool.result` / `tool.error` | `call_id` (+ `attempt` for attempts) |
| `harness.event` and the detail events around it | `step`, `call_id` |
| `retry.*` | `operation` + `attempt` |

### Guarantees about a whole file

1. One file, one `run_id`. The first line is `session.started`, `seq` = 1.
2. `seq` is contiguous. A gap means a lost line, and `session.finished` reports
   `dropped_events`.
3. The last line is `session.finished` **unless the process was killed**; its
   absence is the defined signal of abrupt termination.
4. Every line is a complete, self-contained JSON object terminated by `\n`;
   a reader can drop a truncated final line and still trust the rest.
5. `elapsed_ms` is non-decreasing. `timestamp` is for humans and correlation
   with other systems; **`seq` is the authority for ordering** (clocks can jump).
6. Never more than one `session.started` or `session.finished`.

### Invariants a test can check (the validator)

`validate_session_file(path)` (in `session_log_schema.py`, also used by the
tests) checks the envelope, each line against the union, and:

- `seq` is 1..N with no gaps; `elapsed_ms` is non-decreasing.
- Every `model.request` has exactly one `model.response` or `model.error` with
  the same `step` and `attempt` (except when the run ended in between, which
  `session.finished.outcome` must explain).
- Every `tool.requested` ends in exactly one `tool.result` or `tool.error`,
  or is explained by a policy denial, limit or termination.
- `session.finished.tokens` equals the sum of the `model.response` usage in the
  file.
- The `harness.event` lines equal, in order, the events a plain `event_handler`
  received.
- No string anywhere contains the configured API key.

### Evolution rules

- **Additive** (new optional field, new event name): same `schema_version`.
  Readers must ignore fields and events they do not know.
- **Breaking** (rename, remove, retype, change meaning or a unit): bump
  `schema_version` and note it in the schema file's changelog.
- Old files are never rewritten; the 7-day retention means at most one
  schema generation is in the directory after an upgrade.

### What it looks like

```jsonl
{"event":"session.started","timestamp":"2026-12-15T15:30:45.123456Z","seq":1,"elapsed_ms":0.0,"level":"info","run_id":"9f1c...","schema_version":1,"entry":"run_agent","user_request":"When is version 2.4 planned?","principal_id":"local-evaluation","limits":{"max_steps":5,"timeout_seconds":240.0},"tools":[{"name":"search_notes","input_schema":{"type":"object"}}],"python":"3.12.8"}
{"event":"model.request","timestamp":"2026-12-15T15:30:45.130002Z","seq":4,"elapsed_ms":6.9,"level":"debug","run_id":"9f1c...","step":0,"attempt":1,"messages":[{"role":"system","content":"..."}],"input_bytes":1840}
{"event":"model.error","timestamp":"2026-12-15T15:30:46.201118Z","seq":6,"elapsed_ms":1078.1,"level":"warning","run_id":"9f1c...","step":0,"attempt":1,"error":{"type":"TransientOperationError","message":"OpenAI rate limit reached.","retryable":true,"transient":true,"cause":{"type":"RateLimitError","status_code":429,"request_id":"req_..."}}}
{"event":"tool.result","timestamp":"2026-12-15T15:30:47.500000Z","seq":14,"elapsed_ms":2376.9,"level":"info","run_id":"9f1c...","step":0,"call_id":"call_1","name":"search_notes","result":"v2.4 is planned for March.","output_bytes":27,"duration_ms":3.2}
{"event":"session.finished","timestamp":"2026-12-15T15:30:48.900000Z","seq":21,"elapsed_ms":3776.9,"level":"info","run_id":"9f1c...","outcome":"success","answer":"Version 2.4 is planned for March.","steps":2,"tool_calls":1,"model_attempts":3,"tokens":{"input":585,"output":79,"total":664,"reasoning":9},"duration_ms":3776.9,"dropped_events":0}
```

(Illustrative; field values are examples, and the model objects in the code are
the authority.)

## 5. Event catalog ("everything")

Every `HarnessEvent` is also mirrored automatically as `harness.event` with all
its fields (single line in `emit_event`).

**Session**

| Event | When | Key fields |
| --- | --- | --- |
| `session.started` | Wrapper entry, first line | `entry` (`run_agent` or `execute_tool`), `user_request`, `principal_id`, `capabilities`, `limits` (all), `retry_policy`, `settings` (masked), `model` (class and the adapter's config), `model_id` and `reasoning_effort` (top-level, always present; null means none sent), `harness_git_sha`, `harness_git_dirty`, `harness_version` (null when unknown), `tools` (name, description, full input schema, required capabilities, `requires_approval`, `supports_idempotency`), `has_retriever`, `has_session_store`, `has_approval_handler`, `has_idempotency_key`, `system_prompt`, environment (`python`, `platform`, `pid`, `argv`, `cwd`, package versions of harness, openai, structlog, git commit and dirty flag if available) |
| `session.finished` | `finally`, last line | `outcome` (`success`, `failure`, `cancelled`, `timeout`, `limit_exceeded`, `interrupted`), `answer`, `error_*`, `exception`, `steps`, `tool_calls`, `model_attempts`, `tokens` (input, output, total, reasoning), `duration_ms`, `dropped_events`, `log_file` |

**Context**

| Event | Key fields |
| --- | --- |
| `context.history_loaded` | turn count, bytes, the turns |
| `context.retrieval` | query, limit, every source (id, score, full excerpt), bytes |
| `context.trimmed` | which turn was dropped, bytes before and after, limit |
| `context.assembled` | per step: full message list, tool specs, `context_bytes`, limit |

**Model**

| Event | Key fields |
| --- | --- |
| `model.request` | `step`, `attempt`, messages, tool specs, `input_bytes` |
| `model.response` | `step`, `attempt`, content or tool calls (full), `finish_reason`, usage, `provider_request_id`, `response_bytes`, `duration_ms` |
| `model.error` | `step`, `attempt`, error class and message, mapped class, whether transient, traceback |
| `provider.request` | OpenAI adapter: the exact `responses.create` kwargs from `build_request` (model id, store, `max_output_tokens`, reasoning effort, strict flags, ...) |
| `provider.response` | raw `response.model_dump(mode="json")` (status, all output items including reasoning items, usage with `reasoning_tokens`), `_request_id`, latency |
| `provider.error` | SDK exception class, message, `status_code`, `code`, `request_id`, body when present |
| `provider.http_response` | from the `httpx2` response event hook (§6.5): status, URL without query, all response headers (rate-limit, `openai-processing-ms`, `retry-after`), request id, latency. Response headers only, never request headers |
| `stdlib.log` | records from the `openai`, `httpx2` and `httpcore2` loggers (method, URL, status, request id, SDK retry notes), captured by the bridge in §6.5 |

**Reliability**

| Event | Key fields |
| --- | --- |
| `retry.attempt_failed` | `operation` (`model` or `tool:<name>`), `attempt` of `max`, error class and message |
| `retry.sleeping` | `delay_seconds`, next attempt |
| `retry.exhausted` | attempts used, final error |
| `retry.skipped` | not safe to retry (non-idempotent tool): why |

**Policy and tools**

| Event | Key fields |
| --- | --- |
| `tool.requested` | `call_id`, `name`, full `arguments`, `arguments_bytes` |
| `tool.validated` | schema validation and size check result |
| `policy.checked` | principal, required capabilities, missing capabilities, `requires_approval`, decision |
| `approval.requested` / `approval.decided` | arguments shown to the approver, decision, approver latency |
| `tool.attempt_started` / `tool.attempt_finished` | `attempt`, scoped idempotency key (hash only), duration |
| `tool.result` | `call_id`, full result text, `output_bytes` |
| `tool.error` | error class and message, traceback |

**Retention**

| Event | Key fields |
| --- | --- |
| `retention.pruned` | `retention_days`, `cutoff`, `deleted` (file names), `bytes_freed` |
| `retention.skipped` | file name, reason (error class and message) |

**State and limits**

| Event | Key fields |
| --- | --- |
| `session_store.loaded` / `session_store.saved` | session id, principal id, turn count, bytes, duration |
| `limit.exceeded` | which limit, observed value, configured value |
| `run.timeout` | configured seconds, what was in flight (elapsed time is the envelope's `elapsed_ms`) |
| `run.cancelled` | what was in flight |

**Lifecycle mirror:** `harness.event` (one line per `HarnessEvent`).

## 6. Implementation

Repo conventions followed: `src/` layout, absolute imports, tests under the
existing top-level `tests/intermediate_agentic_harness/` (the repo has not
moved to co-located tests; this plan does not change that), `ruff` and `ty`
clean, Hatch/Hatchling untouched.

### 6.1 Step 1: spike (no production code)

Answer three unknowns with a throwaway script in the scratchpad, using a fake
`responses` client and one real call if a key is available:

1. What do the `openai` / `httpx` / `httpcore` loggers emit at `DEBUG` (do
   they include request bodies, response headers, anything secret)?
2. Does `response.model_dump(mode="json")` round-trip every output item type
   the adapter accepts, including reasoning items?
3. Does a `ContextVar` set in the wrapper reach the SDK's logger calls and the
   adapter inside `asyncio.timeout` and `retry_operation`? (Expected: yes.)

Record findings in `plans/SESSION_LOGGING_STEP1_FINDINGS.md` (same pattern as
the Phase 07 findings file). Redaction rules in L5 are finalised from this.

### 6.2 Step 2: dependency and settings

- `uv add structlog` (after `date +%F`; latest version, currently 26.1.0).
- `settings.py`: add `session_log_is_on`, `session_log_dir`,
  `session_log_retention_days`, `session_recorder()`. Update `.env.example`, `.gitignore` (`logs/`), README
  configuration table. Extend `test_settings.py`.

### 6.3 Step 3: core module `session_log.py`

New module `src/intermediate_agentic_harness/session_log.py`:

- `SessionRecorder`: holds directory, `retention_days` and redaction values;
  `open(run_id, ...)` prunes expired files (L6a), then returns the session
  context manager. `NullRecorder` does nothing.
- `SessionLog`: owns the file handle, `seq`, start time, dropped counter, the
  structlog logger. File name built as
  `f"{started:%Y%m%dT%H%M%S%fZ}-{run_id}.jsonl"` (Windows-safe, sorts
  chronologically). `run_id` is validated against `[A-Za-z0-9_-]+` before use in
  a path (callers can pass any string today, so a `/` or `..` must not reach
  the filesystem; otherwise it is replaced and the original stays in the
  `run_id` field).
- Processor chain: `merge_contextvars`, add `seq` and `elapsed_ms`,
  `add_log_level`, `TimeStamper`, redaction, `dict_tracebacks`,
  `JSONRenderer(sort_keys=True, default=_fallback)`.
- `log_event(event: SessionLogEvent)` and `session_active()` helpers; ambient
  `ContextVar`.
- Event models, `SessionLogLine` union, `validate_session_file`, generated
  `session_log.schema.json` and `schema_version = 1` live in the new
  `session_log_schema.py` (§4a).

Retention tests (use a fake clock passed to the recorder; no sleeping): a file
8 days old is deleted, 6 days 23 h is kept, exactly 7 days is kept; unrelated
and malformed names are untouched; the new session's own file is never
deleted; a file that cannot be deleted is skipped and the run proceeds;
`retention.pruned` lists exactly what was removed; nothing is pruned when
logging is off; age follows the file name, not mtime.

Tests (offline, in the new `test_session_log.py`): file name pattern, valid
JSON per line, `seq` strictly increasing, first and last event, secrets scrubbed
(fake key at every nesting level), unserialisable values handled, unwritable
directory does not raise, hostile `run_id` stays inside the directory,
concurrent sessions isolated, no output and no files when no session is open.

**Step 3 as built (deviations from the sketch above):** event models are named
`ModelRequested` / `ModelResponded` (to avoid clashing with the harness's
`ModelResponse`); `log_context(step=..., attempt=...)` binds fields that events
declaring them pick up, so deep call sites such as the OpenAI adapter need not be
passed the step; `NullRecorder` is the off switch and `Settings.session_recorder()`
returns it; the timestamp is formatted by the session (injectable clock) rather
than by structlog's `TimeStamper`; pydantic turns NaN into `null` before
rendering, so a NaN value is written as `null` (unknown) instead of dropping the
line; `run.timeout` has no elapsed field (the envelope's `elapsed_ms` is it).

### 6.4 Step 4: the wrapper and the harness call sites

- `run_agent_recorded(...)` (and `execute_tool_recorded`) in a new
  `recorded.py`: same arguments as the wrapped function plus
  `recorder: SessionRecorder`; resolves `run_id` up front, opens the session,
  logs `session.started`, calls the original with that `run_id`, logs
  `session.finished` in `finally` (handles `BaseException`, so
  `KeyboardInterrupt` still produces `outcome="interrupted"`). `run_agent`'s
  signature is untouched.
- `observability.emit_event`: add the `harness.event` mirror.
- `harness.py`: add `log_event` calls at the points in §5: assembled context,
  trimming, retrieval, model request/response/error per attempt, tool
  requested/validated/result/error, policy checked, session store load/save,
  limit exceeded, timeout, cancellation. Each is one line and a no-op without a
  session. No control flow changes.
- `reliability.py`: `retry_operation` gains an optional keyword-only
  `operation: str = "operation"` label used only for logging; emits the four
  `retry.*` events. Existing callers keep working.
- `policy.py`: `policy.checked` and approval events.

Tests: run `DemoModel` through `run_agent_recorded` and assert the exact event
sequence for the success path; a tool failure; a transient model error followed
by success (retry events and two attempts); a permanent error; a timeout; a
step limit; a tool-call limit; a denied policy; an approval granted and denied;
cancellation; and `session_store` + retriever paths. A parity test asserts that
the `harness.event` lines equal, in order and count, the events captured by a
plain `event_handler` for the same run. A catalog test asserts every emitted
event name is registered.

### 6.5 Step 5: provider and SDK capture

- `openai_model.py`: `provider.request` (the `build_request` result),
  `provider.response` (`model_dump(mode="json")`), `provider.error` (raw SDK
  exception details before `map_error`). Fixed-text exception policy in the
  adapter is unchanged: raw model text goes to the log, never into exception
  messages.
- Stdlib bridge: a `logging.Handler` subclass installed on the `openai`,
  `httpx2` and `httpcore2` loggers (the SDK's transport is `httpx2`; the spike
  corrected the names) for the duration of the session (levels set to `DEBUG`,
  restored on exit, no propagation change) that forwards records as
  `stdlib.log` events. Installed and removed by the session context manager so
  it never leaks across runs. The spike showed these logs carry only method,
  URL, status, request id and retry notes: no bodies, headers or keys.
- HTTP response headers: `_default_client` passes
  `http_client=httpx2.AsyncClient(event_hooks={"response": [hook]})`; the hook
  emits `provider.http_response` (status, URL without query, response headers,
  request id, latency). It never logs request headers (they include
  `Authorization`). An injected fake client has no hook, which is correct offline.

Options for HTTP-level detail (updated after the spike; approved
recommendation was "A first, B only if needed"; the spike shows A is not enough
for headers, so the third option below is the one that meets the need):

| Option | Verdict |
| --- | --- |
| A. SDK debug logging via the bridge | Kept, but yields only status, URL and request id. No headers. |
| B. `client.responses.with_raw_response.create` | Gives headers, but changes the `ResponsesClient` protocol and every fake in `openai_fakes.py`. Not needed. |
| C. `httpx2` response event hook in `_default_client` | Gives all response headers and latency, no protocol or fake changes, runs in the caller's context. |

**Recommendation: A plus C.** This is the "move beyond A if the spike shows
missing headers" branch of the approved recommendation.

Tests: with the fake client (`openai_fakes.py`), assert request and response
payloads are logged and equal to what was sent and received; the key never
appears; an SDK error produces `provider.error` and then the mapped
`model.error`.

### 6.6 Step 6: entry point, docs, live verification

- `openai_demo.py`: build the recorder from settings, call
  `run_agent_recorded`, print the log file path at the end.
- README section "Session logs": location, naming, the event catalog link,
  `jq` and DuckDB recipes (for example
  `jq -c 'select(.event=="model.response") | {step, finish_reason, usage}' file.jsonl`
  and `SELECT event, count(*) FROM read_json_auto('logs/sessions/*.jsonl') GROUP BY 1`),
  privacy warning (§8).
- Extend the opt-in live test (`test_openai_live.py`) to run with a recorder and
  assert: file exists, `session.started` first, `session.finished` last,
  provider request ids equal those in `.live-results`, token totals equal the
  provider usage, no secret in the file. Runs only under the existing `live`
  marker (billable, opt-in).

### 6.7 Verification checklist (Gate)

- `uv run pytest` (offline suite) green; no files created and no stdout output
  with logging off.
- `uv run ruff check` and `uv run ty check` clean (all ty rules as errors, per
  the global rules).
- A real run with `HARNESS_SESSION_LOG_IS_ON=true` produces
  `logs/sessions/<timestamp>-<run_id>.jsonl`; open it and confirm by eye that
  you can answer: what was asked, what the model saw each step, what it said,
  what tools ran with what arguments and results, why anything was denied, every
  retry and its cause, tokens and cost drivers, and how and why the run ended.
- Kill the process mid-run (`Stop-Process`) and confirm the file is intact up to
  the last event and lacks `session.finished` (that absence is the signal of an
  abrupt termination; documented in the README).
- Two concurrent runs produce two files with no cross-contamination.
- Retention: backdate a sample file's name by 8 days, start a run, and confirm
  it is gone and `retention.pruned` names it.
- `uv build` still excludes tests; `uv.lock` updated.

## 7. Files touched

| File | Change |
| --- | --- |
| `pyproject.toml`, `uv.lock` | add `structlog` |
| `src/intermediate_agentic_harness/session_log.py` | new: recorder, session, ambient `log_event` |
| `src/intermediate_agentic_harness/session_log_schema.py`, `session_log.schema.json` | new: typed event models, validator, generated JSON Schema |
| `src/intermediate_agentic_harness/recorded.py` | new: `run_agent_recorded`, `execute_tool_recorded` |
| `src/intermediate_agentic_harness/settings.py` | three settings, `session_recorder()` |
| `src/intermediate_agentic_harness/harness.py` | `log_event` calls only |
| `src/intermediate_agentic_harness/observability.py` | `harness.event` mirror in `emit_event` |
| `src/intermediate_agentic_harness/reliability.py` | optional `operation` label, `retry.*` events |
| `src/intermediate_agentic_harness/policy.py` | `policy.checked`, approval events |
| `src/intermediate_agentic_harness/openai_model.py` | `provider.*` events |
| `src/intermediate_agentic_harness/openai_demo.py` | use the recorder |
| `.env.example`, `.gitignore`, `README.md` | config, ignore `logs/`, docs |
| `tests/intermediate_agentic_harness/test_session_log.py`, `test_recorded.py`, extensions to `test_settings.py`, `test_openai_model.py`, `test_openai_live.py` | tests above |

Unchanged on purpose: `HarnessEvent`, `run_agent` and `execute_tool`
signatures, `Model`, `ModelResponse`, `ModelUsage`, `Message` types (D12).

## 8. Risks and things to decide

- **Sensitive data on disk.** Logs hold full prompts, retrieved documents, tool
  output and model answers, in clear text. Mitigations in this plan: `logs/` is
  git-ignored, off by default, secrets scrubbed, and the README states it.
  Not in this plan: encryption or access control (retention is in, L6a). On Windows the
  files inherit the folder's permissions; keep the log dir inside the user
  profile. **Recommendation:** accept this for local development; if the
  harness ever runs on shared or production hosts, add a
  `session_log_redacts_content` option then, not now (YAGNI).
- **Disk growth and retention.** One file per run; a run with reasoning items
  and a 128 KiB context per step can reach a few MB. Files are deleted after 7
  days (L6a), which also limits how long clear-text prompts stay on disk. The
  trade-off: a session you want to keep longer must be copied out within 7
  days, and pruning only happens when a new session starts, so on a machine
  that stops running the harness the last files stay until the next run.
  **Recommendation:** accept both; raise `HARNESS_SESSION_LOG_RETENTION_DAYS`
  per environment when needed.
- **Duplicated data.** `model.request` repeats the whole conversation each step
  (the model really did receive it each step, and a self-contained step is
  worth more than the bytes). **Recommendation:** keep duplication; it makes
  each step independently readable. If size matters later, log message
  hashes plus deltas.
- **`ContextVar` and threads.** Context does not follow plain
  `threading.Thread` or `run_in_executor` calls. The harness is async and
  single-threaded today; tools that spawn threads would log nothing from there.
  Documented, not worked around.
- **Provider debug logs.** The bridge relies on SDK logging behaviour that is
  version-dependent (`openai` 3.70.0 today). The Step 1 spike pins what is
  confirmed; a test guards the secret scrubbing so an SDK change cannot leak a
  key silently.

## 9. Out of scope (deliberately)

- Replacing or extending `HarnessEvent`.
- Console log rendering, OpenTelemetry/trace export, a log viewer UI, a
  cross-session index file, size-based rotation, log shipping. Each is easy to
  add on top of the JSONL files later.
- Logging for the `toy_agentic_harness` package.

## 10. Suggested order of work (one beads issue each)

1. Spike and findings note (§6.1).
2. Dependency and settings (§6.2).
3. `session_log.py` with its tests (§6.3).
4. Wrapper and harness, reliability, policy call sites with tests (§6.4).
5. Provider and SDK capture (§6.5).
6. Demo, README, live verification (§6.6, §6.7).
