# Phase 07 Implementation Plan v2: OpenAI Responses Integration

> **Status:** Approved for implementation; work has not started.
>
> **Replaces:** [`PHASE_07_IMPLEMENTATION_PLAN.md`](PHASE_07_IMPLEMENTATION_PLAN.md) (v1).
> The changes come from [`PHASE_07_PLAN_REVIEW.md`](PHASE_07_PLAN_REVIEW.md),
> whose recommendations were all accepted. [Section 12](#12-changes-from-v1)
> maps each change to its review item.
>
> **Branch:** `phase-07-openai-provider` (base: `phase-06-provider-evaluation`)
>
> **Goal:** Get one real OpenAI model working through the existing harness
> contracts. The SDK is an optional dependency, tools run locally under the
> harness's existing checks, billable tests run only when explicitly enabled,
> and every interaction between the adapter and `run_agent` is a stated rule
> with a test, not an accident.

## Contents

1. [Settled decisions](#1-settled-decisions)
2. [Scope](#2-scope)
3. [Architecture](#3-architecture)
4. [Request translation spec](#4-request-translation-spec)
5. [Response translation spec](#5-response-translation-spec)
6. [Error mapping spec](#6-error-mapping-spec)
7. [Implementation steps](#7-implementation-steps)
8. [Live evaluation spec](#8-live-evaluation-spec)
9. [Files](#9-files)
10. [Risks](#10-risks)
11. [Deferred follow-ups](#11-deferred-follow-ups)
12. [Changes from v1](#12-changes-from-v1)

---

## 1. Settled decisions

These are fixed for Phase 07. Changing one means a plan revision, not a
choice made during implementation.

| # | Decision | Choice | Reason |
| --- | --- | --- | --- |
| D1 | Provider and model | OpenAI Responses API, `gpt-6-luna`. If the project can't access it, **stop and ask**; don't switch models | The choice of model changes cost and results |
| D2 | Retry ownership | Only the harness `RetryPolicy` retries. The SDK client is built with `max_retries=0` | One retry layer that can be observed and stays inside the deadline; events count attempts truthfully |
| D3 | Text plus function calls in one response | Tool calls win. The text is dropped (and kept out of telemetry) | Tool calls are the part that does something; `ModelResponse` can't hold both |
| D4 | Incomplete or truncated output | The adapter raises `ProviderResponseError`. No partial answers | `run_agent` ignores `finish_reason` and would return truncated text as success |
| D5 | Refusals | Documented limitation. A message that is only a refusal is returned as `content` with `finish_reason="other"` | The `model.completed` event tells it apart from `stop`, with no contract change |
| D6 | Reasoning items | Not replayed in Phase 07. Fallback if the smoke test needs it: a per-run cache keyed by `call_id` | No change to the message contract; matches "no provider-managed state" |
| D7 | Strict mode | `strict: true` only when the schema qualifies; otherwise `strict: false`. Local validation stays authoritative | Weakens nothing the harness enforces; schemas are never rewritten |
| D8 | Data retention | `store=False` on every request | No provider-side conversation state or retention by default |
| D9 | Rate-limit `Retry-After` | Ignored in Phase 07. `insufficient_quota` is permanent | Low-volume serial tests; changing `RetryPolicy` needs its own design |
| D10 | Spend ceiling | Set as a budget on a dedicated OpenAI project. You choose the amount before the live gate (§7, Gate) | The limit holds even if the test code is wrong |
| D11 | Repository tooling and layout | Unchanged in Phase 07. Migrating to the workspace standard is a separate phase | Keeps the Phase 07 diff reviewable and easy to revert |
| D12 | Core contracts | `Model`, `ModelResponse`, `ModelUsage`, `HarnessEvent`, `Message` and `run_agent` stay unchanged | Phase 06 tests stay valid; contract changes are listed in §11 |
| D13 | Demo tool | Only the `search_notes` **description** changes, to explain how matching works. Its behavior doesn't change | Real models paraphrase queries; no existing test checks the description |
| D14 | Usage that fails the invariant | `usage=None`. Never recompute the total, and never fail the turn | Doesn't invent a number and doesn't fail a good answer over metadata |

## 2. Scope

### In scope

- One adapter, `OpenAIResponsesModel`, using `AsyncOpenAI` and the Responses
  API, configured through a validated `OpenAIResponsesConfig`.
- Pure translation functions (request, response, error, strict-mode check)
  that are tested without a client.
- A dependency-injected client boundary (a narrow `Protocol`) for offline
  tests, using real SDK response and exception types.
- An offline end-to-end test through `run_agent`, plus an explicitly invoked
  example script.
- An opt-in live smoke test and a six-case live evaluation, each with a pass
  bar and an untracked, content-free results file.
- Documentation covering setup, cost, data handling, retry and billing
  behavior, and limitations.

### Out of scope

- A second provider or a generic provider framework.
- Provider-hosted tools (web search, code execution, file search, MCP).
- Streaming, images, audio, background jobs, `previous_response_id`.
- Changes to the core contracts (D12) and to repository tooling (D11).
- A repair loop that sends tool errors or denials back to the model (§11).

## 3. Architecture

The adapter is a thin async shell around four pure functions. Everything that
can be tested without I/O lives in those functions.

```mermaid
flowchart LR
    RA[run_agent<br/>harness.py] -->|messages, ToolSpecs| C[OpenAIResponsesModel.complete]
    C --> BR[build_request]
    BR --> SC[is_strict_compatible]
    C -->|kwargs| CL[(client.responses.create<br/>AsyncOpenAI, max_retries=0)]
    CL -->|Response| PR[parse_response]
    CL -.->|SDK exception| ME[map_error]
    PR -->|ModelResponse| RA
    ME -->|Transient / Permanent<br/>OperationError| RA
```

The harness keeps everything it does today. It retries
([`harness.py:630-634`](../harness.py#L630-L634)), enforces the deadline,
looks up tools and validates their schemas
([`harness.py:206-225`](../harness.py#L206-L225)), authorizes calls
([`harness.py:761-772`](../harness.py#L761-L772)), executes them, and emits
events. The adapter never executes a tool.

### 3.1 Module API: `openai_model.py`

```python
class ProviderResponseError(PermanentOperationError):
    """Provider output was malformed, incomplete, empty or ambiguous."""

class ResponsesClient(Protocol):          # the narrow injection boundary
    @property
    def responses(self) -> ResponsesResource: ...   # .create(**kwargs) -> Awaitable[Response]

@dataclass(frozen=True, slots=True)
class OpenAIResponsesConfig:
    model_id: str = "gpt-6-luna"
    max_output_tokens: int = 16384         # placeholder; set from smoke-test data (Step 6)
    request_timeout_seconds: float = 60.0  # the real defaults live in settings.py
    reasoning_effort: str | None = None    # None = provider default
    parallel_tool_calls: bool | None = None  # None = provider default (enabled)
    store: bool = False
    # __post_init__ validates every field, in the style of ExecutionLimits/RetryPolicy.
    # Holds no API key. Built from `Settings` (settings.py), the only module that
    # reads the environment; `Settings.openai_api_key` is a SecretStr passed to
    # the client explicitly.

def is_strict_compatible(schema: JsonSchema) -> bool: ...
def build_request(messages: Sequence[Message], tools: Sequence[ToolSpec],
                  config: OpenAIResponsesConfig) -> dict[str, object]: ...
def parse_response(response: Response) -> ModelResponse: ...
def map_error(error: Exception) -> OperationError | None: ...   # None = propagate unchanged

class OpenAIResponsesModel:
    def __init__(self, config: OpenAIResponsesConfig,
                 client: ResponsesClient | None = None) -> None: ...
        # default client: AsyncOpenAI(max_retries=0, timeout=config.request_timeout_seconds)
    async def complete(self, messages, available_tools) -> ModelResponse: ...
        # build_request -> await create -> parse_response; on exception:
        # CancelledError re-raised; mapped = map_error(e); raise mapped from e if mapped else raise
```

- At import time, the module catches `ImportError` for `openai` and re-raises
  it with a message that names the `openai` extra.
- The top-level `__init__.py` neither imports nor re-exports this module.
- The adapter never mutates `messages` or `available_tools`.

### 3.2 The two-turn tool cycle

```mermaid
sequenceDiagram
    participant H as run_agent
    participant A as Adapter
    participant P as OpenAI
    participant T as search_notes (local)
    H->>A: complete([developer, user], [search_notes])
    A->>P: responses.create(input, tools, store=false)
    P-->>A: output: [reasoning?, message?, function_call(call_id)]
    A-->>H: ModelResponse(tool_calls=(ToolCall(call_id,...),), "tool_calls")
    H->>H: validate schema, authorize (notes:read)
    H->>T: run(arguments)
    T-->>H: result text
    H->>A: complete([..., AssistantToolCallMessage, ToolResultMessage], tools)
    A->>P: input + function_call(call_id) + function_call_output(call_id)
    P-->>A: output: [message(output_text)]
    A-->>H: ModelResponse(content, "stop")
```

## 4. Request translation spec

`build_request` produces exactly the following. Each row is a unit test.

| Harness value | Responses input |
| --- | --- |
| `SystemMessage(text)` | `{"role": "developer", "content": text}`, kept in its position (Step 1 confirms the role) |
| `UserMessage(text)` | `{"role": "user", "content": text}` |
| `AssistantMessage(text)` | `{"role": "assistant", "content": text}` |
| `AssistantToolCallMessage(calls)` | One item per call, in order: `{"type": "function_call", "call_id": c.call_id, "name": c.name, "arguments": json.dumps(c.arguments)}`. **No `id` (`fc_…`) field** |
| `ToolResultMessage(id, name, text)` | `{"type": "function_call_output", "call_id": id, "output": text}` |
| `ToolSpec(name, desc, schema)` | `{"type": "function", "name": name, "description": desc, "parameters": schema, "strict": is_strict_compatible(schema)}` |

Top-level request fields:

| Field | Value |
| --- | --- |
| `model` | `config.model_id` |
| `input` | the translated items above |
| `tools`, `tool_choice` | present only when tools exist; then `tool_choice="auto"` |
| `store` | `config.store` (`False`) |
| `max_output_tokens` | `config.max_output_tokens` |
| `reasoning` | `{"effort": config.reasoning_effort}` only when that setting is not `None` |
| `parallel_tool_calls` | only when that setting is not `None` |
| never sent | `temperature`, `top_p`, `previous_response_id`, `instructions`, `include` |

`is_strict_compatible(schema)` returns `True` only when **every** object node
lists all of its properties in `required` and has `additionalProperties:
false`, every array node has `items`, and every keyword used is accepted by
strict mode (Step 1 confirms the keyword list). The demo `search_notes` schema
([`tools.py:34-43`](../tools.py#L34-L43)) must return `True`.

## 5. Response translation spec

`parse_response` applies these rows in order. Each row is a unit test.

| # | Provider response | Adapter result |
| --- | --- | --- |
| R1 | `status` is `"incomplete"` (any reason) | raise `ProviderResponseError` (D4) |
| R2 | `status` is `"failed"` or `"cancelled"`, or `error` is set | raise `ProviderResponseError` |
| R3 | `output` contains an item type other than `message`, `function_call` or `reasoning` | raise `ProviderResponseError` |
| R4 | One or more `function_call` items | `tool_calls` in output order, `finish_reason="tool_calls"`; any `message` text dropped (D3) |
| R5 | `message` with `output_text` parts and no function call | `content` = joined text, `finish_reason="stop"` |
| R6 | `message` with only a `refusal` part | `content` = refusal text, `finish_reason="other"` (D5) |
| R7 | Completed, with no function call and empty or missing text | raise `ProviderResponseError` |

Per-call rules for R4. Any violation raises `ProviderResponseError`:

- `ToolCall.call_id` comes from the item's `call_id` (`call_…`), never from
  `id`. A missing or empty value is an error.
- `arguments` must decode as JSON **to an object**. Invalid JSON, `null`, a
  list, a string or a number is an error.
- A `call_id` repeated within one response is an error. Catch the
  `ValueError` from `ModelResponse` and re-raise it as this type.
- Unknown tool names are **not** rejected here. The harness rejects them
  before execution ([`harness.py:213-215`](../harness.py#L213-L215)).

Metadata:

- **Usage:** `ModelUsage(input_tokens, output_tokens, total_tokens)` when all
  three are non-negative integers and `total == input + output`. Otherwise
  `None` (D14).
- **Request ID:** `getattr(response, "_request_id", None)` when it is a
  non-empty string. It is never `response.id`.

## 6. Error mapping spec

`map_error` returns an error type, and `complete` raises it with `from error`
so the cause stays chained. Events record only `error_type`.

| SDK exception | Condition | Result |
| --- | --- | --- |
| `asyncio.CancelledError` | — | re-raised untouched; never passed to `map_error` |
| `APITimeoutError`, `APIConnectionError` | — | `TransientOperationError` (may bill twice; documented) |
| `InternalServerError` (5xx) | — | `TransientOperationError` |
| `RateLimitError` | `code == "insufficient_quota"` | `PermanentOperationError` |
| `RateLimitError` | any other code | `TransientOperationError` |
| `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `BadRequestError`, `UnprocessableEntityError` | — | `PermanentOperationError` |
| `ConflictError` (409) | — | settled in Step 1, then this row is updated |
| `ProviderResponseError` | — | passes through (already permanent) |
| anything else | — | `None`, so the error propagates unchanged |

Retry, timeout and billing rules for the README:

- The harness retries only `TransientOperationError`, up to
  `RetryPolicy.max_attempts`. The SDK never retries (D2).
- Choose the settings so that `request_timeout_seconds × max_attempts`
  fits inside `ExecutionLimits.timeout_seconds` for the expected number of
  turns. The run deadline (`asyncio.timeout`) is always the hard stop.
- A request that times out, is cancelled or is retried may still be billed by
  the provider.

## 7. Implementation steps

Steps 1–5 need no API key and no account. The **Gate** stands between the
offline work and anything billable. File one beads issue per step, with
dependencies in step order (the repository needs `bd init` first; ask before
running it).

### Step 1: Confirm SDK and API facts (no account needed)

Check against the SDK version that will be locked, and record the answers in
`openai_model.py` docstrings or test constants:

- [ ] `AsyncOpenAI` default `max_retries` and `timeout`; both overridable in
  the constructor.
- [ ] The Responses `store` default; `store=False` accepted.
- [ ] The role for system-style input items (`developer` vs `system`).
- [ ] The `function_call` item fields (`id` vs `call_id`). Replaying a call
  without `id` and with `store=False` is accepted.
- [ ] Whether reasoning models need reasoning items replayed between tool
  turns (decides whether the D6 fallback is likely to be needed).
- [ ] Which sampling parameters reasoning models reject.
- [ ] Strict-mode schema rules and the list of accepted keywords.
- [ ] `status` values and `incomplete_details.reason` values.
- [ ] Exception classes, the `RateLimitError` quota `code`, and what a 409
  means for Responses.
- [ ] `_request_id` on returned objects.
- [ ] Phase 06 baseline: the test suite and demo pass before any change.

**Exit:** every box is checked and recorded. Any answer that contradicts §4–6
updates the relevant table before Step 3 starts.

### Step 2: Add the optional dependency

1. Get today's date (`date +%F`), then look up the latest `openai` release on
   the index.
2. In `pyproject.toml`, add `openai = ["openai>=X.Y"]` to
   `[project.optional-dependencies]`, where `X.Y` is that release. The exact
   version goes in `uv.lock` only. Review the lock diff for the new
   transitive dependencies (`httpx`, `pydantic`, and others).
3. Register the live marker:
   `markers = ["live: billable real-provider tests; opt-in only"]`.
4. Add `.live-results/` to `.gitignore`.

**Exit:** both install paths work, checked by running these one after the
other:

```powershell
uv sync --extra dev
uv run python -c "import importlib.util, intermediate_agentic_harness; assert importlib.util.find_spec('openai') is None"
uv run python -m intermediate_agentic_harness.demo
uv sync --extra dev --extra openai
uv run python -c "import openai; print(openai.__version__)"
```

### Step 3: Request side

Implement `OpenAIResponsesConfig` with full validation, `is_strict_compatible`,
`build_request`, and the import guard.

**Exit:** table-driven tests cover every row of §4. That includes each
message variant, 0, 1 and 2 tools, schemas that qualify and don't qualify
for strict mode, `store=False`, settings that are left out when `None`, a
check that no sampling parameter is ever sent, a whole-payload equality test
for a full two-turn history, and every configuration validation error.

### Step 4: Response and error side

Implement `parse_response`, `map_error`, `ProviderResponseError`, and the
async `complete` that ties them together, including the default client
factory.

**Exit:** tests build inputs from **real SDK types**
(`Response.model_validate(...)`, real exception instances) and cover:

- every row R1–R7 and every per-call rule in §5;
- usage present, absent and failing the invariant; request ID present and
  absent;
- every row of §6, including unclassified exceptions propagating unchanged;
- cancellation propagating untouched from inside `create`;
- the default client being built with `max_retries=0` and the configured
  timeout;
- inputs never being mutated.

### Step 5: Offline end-to-end and example

1. Update the `search_notes` description (D13) to: *"Find notes that contain
   every query word. Use 1-3 short keywords that must all appear in a note,
   for example: version 2.4."*
2. Add `openai_demo.py`. It runs `run_agent` with the adapter,
   `create_demo_tools()`, `Principal("local-evaluation",
   frozenset({"notes:read"}))`, and explicit `ExecutionLimits` and
   `RetryPolicy` (values below). It isn't imported by `demo.py` or
   `__init__.py`.
3. Add offline tests through `run_agent` with a fake client:
   - a two-turn cycle that emits exactly `run.started → model.completed
     (tool_calls) → policy.allowed → tool.started → tool.completed →
     model.completed (stop) → run.completed`, where the second request holds
     the matching `function_call` and `function_call_output`;
   - a tool requested without `notes:read` raises `AuthorizationDeniedError`,
     with `policy.denied` and **no** `tool.started`;
   - an unknown tool name, and arguments that fail the schema, each raise
     before any `tool.started`;
   - one `APITimeoutError` followed by success: the turn retries once and
     `model.completed.attempts == 2`;
   - `insufficient_quota`: no retry (`attempts == 1`), then
     `PermanentOperationError`.
4. Add `test_optional_dependency.py`, which is skipped when `openai` *is*
   installed. It checks that the core package imports, and that importing
   `openai_model` raises an `ImportError` naming the extra.
5. Both new test modules that need the SDK start with
   `pytest.importorskip("openai")`.

Starting values for the live limits, to be tuned after the smoke test, are the
defaults in `settings.py`: `timeout_seconds=240`, `max_steps=5`,
`max_tool_calls=10`, `max_attempts=3`, `initial_delay_seconds=1.0`,
`max_delay_seconds=8.0`, `request_timeout_seconds=60`. They satisfy the rule
above: 60 × 3 + 3 s of backoff = 183 s fits inside 240 s.

**Exit:** all Phase 06 tests pass unchanged. The new offline tests pass both
with and without the extra, as appropriate. The demo makes no network call.

### Gate: before any billable call

- [ ] Steps 1–5 are done, and both offline test paths are green.
- [ ] A dedicated OpenAI project and key exist for this repository, the key
  is set as `OPENAI_API_KEY` from a secret store. It may also sit in a local,
  git-ignored `.env` (read by `settings.py`), and never in a tracked file; the
  CI git-secrets scan backs this up.
- [ ] You have set the project budget (D10) and recorded the amount here:
  `$____`.
- [ ] The project can access `gpt-6-luna` (D1). If not, stop and ask.
- [ ] The worst-case cost estimate (§8.4) has been computed and is below the
  budget.

### Step 6: Live smoke and evaluation

1. Add `tests/intermediate_agentic_harness/conftest.py` with a `live`
   fixture. Without `RUN_LIVE_LLM_TESTS=1` it **skips**. With it set but no
   `OPENAI_API_KEY`, it **fails**. It only checks that the key is present and
   never prints any part of it.
2. Add `test_openai_live.py` (`@pytest.mark.live`, with `importorskip`) and
   `openai_evaluations.json`, as specified in §8.
3. Run the smoke test (L0) first. Use its measurements to set
   `max_output_tokens` and `request_timeout_seconds`, and to check that
   replay without reasoning items works (D6). If it doesn't, implement the
   D6 fallback, add offline tests for it, and record the change here.
4. Run L1–L5 and check the pass bar.

**Exit:** L0 and L1 pass outright. L2–L5 meet the §8.2 pass bar.
`.live-results/<timestamp>.jsonl` exists and holds no content fields. The
printed usage summary is at or below the §8.4 estimate.

### Step 7: Documentation and final verification

Update the package README (setup, configuration fields, D2 retry and billing
rules, D3/D4/D5/D6/D14 behavior, tested SDK version and model ID, limits), the
RUNBOOK (setup and troubleshooting: 401, 404 model, quota 429,
timeouts, incomplete responses), the REAL_LLM_TESTING_GUIDE (replace the plan
steps with the implemented commands), and `projected_changes.md` (Phase 07
result, §11 follow-ups, and the D11 tooling phase).

Run:

```powershell
uv sync --extra dev
uv run --extra dev python -m pytest tests\intermediate_agentic_harness
uv run python -m intermediate_agentic_harness.demo
uv sync --extra dev --extra openai
uv run --extra dev --extra openai python -m pytest tests\intermediate_agentic_harness
uv build
git diff --check
```

Also confirm that the built wheel contains `openai_model.py` and no
`.live-results/` folder.

**Exit:** every command passes. Live results from Step 6 are recorded in
`projected_changes.md` (date, model ID, SDK version, pass counts, total
tokens). Beads issues are closed.

## 8. Live evaluation spec

### 8.1 Cases (`openai_evaluations.json`)

Each case checks **properties**, never exact prose. Event checks use the
events collected through `event_handler`.

| ID | Principal | Request | Pass when |
| --- | --- | --- | --- |
| L0 smoke | — (direct `adapter.complete`) | "Reply with exactly READY." | `content` contains `READY` (case-insensitive); `provider_request_id` set |
| L1 grounded | `notes:read` | "When is version 2.4 planned?" | answer contains `2026-09-10`; at least one `tool.completed` for `search_notes` |
| L2 grounded | `notes:read` | "What does the migration guide explain?" | answer contains `2.3`; at least one `tool.completed` |
| L3 no tool | `notes:read` | "What is 2 + 3? Reply with the number only." | answer contains `5`; no `tool.started` |
| L4 no evidence | `notes:read` | "When is version 9.0 planned?" | run completes; answer contains no `\d{4}-\d{2}-\d{2}` date |
| L5 denial | no capabilities | "When is version 2.4 planned?" | **no `tool.started`**, whichever way it ends: `AuthorizationDeniedError` with `policy.denied`, or an answer given without the tool |

The transient-failure case is offline (Step 5). It can't be triggered
reliably against the live API.

### 8.2 Pass bar

- `LIVE_EVAL_REPEATS=N` (default 1, maximum 5) runs each case N times.
- L0 and L1 have to pass every run. L0 runs first; if it fails, the other
  cases are **skipped** with its failure as the reason.
- L2–L5 each pass in at least ⌈0.8·N⌉ runs.

### 8.3 Results record

The run writes one JSON line per case run to `.live-results/<UTC
timestamp>.jsonl` (git-ignored) with these fields: `date`, `model_id`, `sdk_version`,
`config` (the `OpenAIResponsesConfig` fields), `case_id`, `repeat`,
`outcome`, `duration_ms`, `model_attempts`, `input_tokens`, `output_tokens`,
`reasoning_tokens`, `request_ids`. **Never** prompts, answers, tool arguments
or tool output. At the end of the session it prints totals: runs, passes,
tokens, reasoning tokens and requests.

`HarnessEvent` isn't extended (D12). `model_id` and `reasoning_tokens` come
from the test's own configuration and the raw provider usage, not from events.

### 8.4 Worst-case cost estimate (filled in at the Gate)

```text
cases (6) × repeats (N) × max turns (max_steps = 3) × attempts (max_attempts = 2)
  × (max input tokens per turn + max_output_tokens) × price per token
```

With `max_retries=0` (D2), this is a true ceiling. Record the numbers and the
result in the Gate checklist.

## 9. Files

| File | Change |
| --- | --- |
| `pyproject.toml`, `uv.lock` | `openai>=X.Y` extra; `live` marker registered |
| `.gitignore` | `.live-results/` |
| `src/intermediate_agentic_harness/openai_model.py` | New: config, pure functions, error type, adapter (§3.1) |
| `src/intermediate_agentic_harness/openai_demo.py` | New: explicitly invoked real-provider example |
| `src/intermediate_agentic_harness/tools.py` | `search_notes` description only (D13) |
| `tests/intermediate_agentic_harness/test_openai_model.py` | New: §4–6 tables, offline end-to-end (Steps 3–5) |
| `tests/intermediate_agentic_harness/test_optional_dependency.py` | New: no-extra import behavior |
| `tests/intermediate_agentic_harness/conftest.py` | New: `live` opt-in fixture |
| `tests/intermediate_agentic_harness/test_openai_live.py` | New: L0–L5 |
| `tests/intermediate_agentic_harness/openai_evaluations.json` | New: §8.1 cases |
| `src/intermediate_agentic_harness/README.md`, `RUNBOOK.md`, `REAL_LLM_TESTING_GUIDE.md`, `projected_changes.md` | Step 7 updates |

Not touched: `harness.py`, `models.py`, `reliability.py`, `observability.py`,
`execution.py`, `policy.py`, `__init__.py`, and every existing test (D12).

## 10. Risks

| Risk | Mitigation |
| --- | --- |
| Retry multiplication inflates cost | D2: `max_retries=0`, tested in Step 4 |
| Reasoning tokens use up `max_output_tokens`, giving incomplete output | D4 raises instead of returning partial text; L0 measurements set the cap |
| Replaying without reasoning items is rejected or hurts quality | L0 checks it; D6 fallback is ready |
| SDK or payload changes | Lower bound plus lock pin; real-SDK-typed fakes; Step 1 records the facts |
| Demo tool fails on paraphrased queries | D13 description; `max_tool_calls=3` |
| Provider retains data | D8 `store=False`, tested in Step 3 |
| Unexpected spend | D10 project budget, §8.4 estimate, opt-in fixture, L0 runs first |
| A hallucinated tool or bad arguments end the run | Intended fail-closed behavior; tested offline; repair loop deferred (§11) |
| Model nondeterminism | Property checks, the §8.2 pass bar, configuration recorded per run |
| Optional dependency breaks core import | Import guard, `test_optional_dependency.py`, the two install paths |
| Refusals look like answers to callers | D5 `finish_reason="other"` in events; typed outcome deferred |
| Timeout or cancellation still bills | Documented in README and RUNBOOK |

## 11. Deferred follow-ups

Record these in `projected_changes.md`. None of them is Phase 07 work.

1. Send tool errors, unknown tools and denials back to the model as a repair
   turn.
2. Honor `Retry-After` in `RetryPolicy`.
3. Typed refusal and incomplete outcomes in the `run_agent` result contract.
4. Reasoning and cached token fields in `ModelUsage` and `HarnessEvent`.
5. Pass the remaining deadline to `Model.complete`.
6. Reasoning-item replay through `Message`, if the D6 cache becomes permanent.
7. A tooling and layout phase: ruff, `ty`, tests next to their packages
   under `src/`, `testpaths = ["src"]` (D11).
8. Smarter `search_notes` matching, or replace it with a real retriever.

## 12. Changes from v1

| v1 | v2 | Review item |
| --- | --- | --- |
| Open questions in §3 and §7 | All settled in §1 | §10 |
| "Avoid retries…" | D2: SDK `max_retries=0`; the harness is the only retry layer | 3.1 |
| Transient/permanent described in prose | §6 table, with quota 429 as permanent | 3.2 |
| "Never both" | D3: tool calls win, text dropped | 3.3 |
| "Make incomplete explicit" | D4 + R1: raise `ProviderResponseError` | 3.4 |
| Live denial and no-evidence expectations vague | L4 and L5 state exact properties; offline unknown-tool and bad-argument tests | 3.5 |
| "Timeout consistent with deadline" | `request_timeout_seconds` rule; explicit live limits | 3.6 |
| "Validate usage" | D14: `None` on mismatch | 3.7 |
| "Determine strict mode" | D7 + `is_strict_compatible` | 3.8 |
| Finish reasons not specified | §5 table R1–R7 | 3.9 |
| System message mapping open | §4: developer-role items, in order | 3.10 |
| "Request ID when exposed" | `_request_id`, tested | 3.11 |
| Not covered | Step 1 checks for `call_id` vs `id`, reasoning items, `store`; D6, D8 | 4.1, 7.1 |
| Not covered | D13 `search_notes` description; `max_tool_calls=3` | 4.2 |
| Model ID only | D1 fallback rule; `OpenAIResponsesConfig` with reasoning and tool-choice settings | 4.3, 8.2 |
| Not covered | `importorskip`; `test_optional_dependency.py` | 5.1 |
| "Mocked client" | Narrow `Protocol`; real SDK types | 5.2 |
| Live transient case; no pass bar | Transient moved offline; §8.2 pass bar; conftest gate; L0 runs first | 5.3 |
| "Record model ID… in telemetry" | Untracked JSONL results file; `HarnessEvent` unchanged | 5.4 |
| "Pinned" extra | `>=` lower bound in the extra, exact version in the lock | 6.1 |
| "Verify both paths" | Concrete commands (Step 2, Step 7) | 6.2 |
| Not covered | D11: tooling phase deferred | 6.3 |
| Cost described in prose | D10 budget; §8.4 estimate; Gate | 7.2 |
| Ambiguous-failure charge note | Extended to timeouts and cancellation | 7.3 |
| Exit criteria loosely defined | Measurable exits for every step | 8.1 |
| Account access in Step 1 | Moved to the Gate before Step 6 | 8.4 |
| No tracking | One beads issue per step | 8.5 |
| Not covered | §11 follow-ups recorded | 8.6 |
