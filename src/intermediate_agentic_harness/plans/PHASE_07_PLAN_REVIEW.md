# Review: Phase 07 Implementation Plan (OpenAI Responses Integration)

> **Reviewed document:** [`PHASE_07_IMPLEMENTATION_PLAN.md`](../PHASE_07_IMPLEMENTATION_PLAN.md)
> (commit `41351b3`, branch `phase-07-openai-provider`)
>
> **Review date:** 2026-12-15
>
> **Method:** I read the plan against the code it will plug into:
> [`harness.py`](../harness.py), [`models.py`](../models.py),
> [`reliability.py`](../reliability.py), [`execution.py`](../execution.py),
> [`observability.py`](../observability.py), [`policy.py`](../policy.py),
> [`tools.py`](../tools.py), the Phase 06 tests and golden set,
> [`pyproject.toml`](../../../pyproject.toml), and the
> [Real LLM Testing Guide](../REAL_LLM_TESTING_GUIDE.md). Statements about the
> OpenAI SDK and Responses API come from the SDK's long-standing behavior and
> are marked **verify**. Step 1 of the plan should confirm them against the SDK
> version that actually gets locked.

## Contents

1. [Verdict](#1-verdict)
2. [Priority summary](#2-priority-summary)
3. [Mismatches between the plan and the harness contracts](#3-mismatches-between-the-plan-and-the-harness-contracts)
4. [Provider-behavior assumptions to settle before coding](#4-provider-behavior-assumptions-to-settle-before-coding)
5. [Testing gaps](#5-testing-gaps)
6. [Dependencies, packaging and tooling](#6-dependencies-packaging-and-tooling)
7. [Security, data handling and cost](#7-security-data-handling-and-cost)
8. [Plan structure and exit criteria](#8-plan-structure-and-exit-criteria)
9. [Proposed amendments, by plan section](#9-proposed-amendments-by-plan-section)
10. [Decisions for the user, with recommendations](#10-decisions-for-the-user-with-recommendations)

---

## 1. Verdict

The plan is well scoped and careful. It keeps the SDK optional, keeps
authorization in the harness, makes live tests opt-in, refuses
success-shaped fallbacks and is honest about what it doesn't claim. Those are
the right instincts, and most of the plan should stay as it is.

Its main weakness is that it describes the adapter in isolation. It doesn't
work through how the adapter's choices interact with what `run_agent` already
does. Several of the plan's goals, such as making incomplete output explicit,
bounding retries and costs, and fitting inside the deadline, **can't be met by
the adapter alone**, because the harness:

- always retries model calls ([`harness.py:630-634`](../harness.py#L630-L634)),
  and the SDK retries on its own as well;
- never looks at `finish_reason` before it returns `content` as the final
  answer ([`harness.py:713-744`](../harness.py#L713-L744));
- requires a response to hold text *or* tool calls but never both
  ([`models.py:337-340`](../models.py#L337-L340)), while the Responses API can
  return both in one response;
- ends the whole run on the first unknown tool, bad argument or denied call
  ([`harness.py:213-215`](../harness.py#L213-L215),
  [`harness.py:761-772`](../harness.py#L761-L772)), with no repair turn;
- has a 30-second default deadline
  ([`execution.py:9`](../execution.py#L9)), which may be short for a reasoning
  model running two or three turns.

The plan also leaves several decisions open ("determine whether…", "either…
or…"). Those should be settled in the plan before implementation starts. They
are not things to discover while writing code. Section 10 gives a
recommendation for each one.

None of these issues is a reason to drop the approach. They are amendments.
The P0 items in Section 2 should go into the plan before it is approved.

## 2. Priority summary

| ID | Priority | Finding | Action in short |
| --- | --- | --- | --- |
| [3.1](#31-retries-multiply-sdk-retries--harness-retries) | **P0** | SDK built-in retries multiply with harness retries (up to 9 billed attempts per turn) | Construct the client with `max_retries=0`; the harness owns retries |
| [3.2](#32-rate-limit-retries-are-useless-at-the-harness-backoff) | **P0** | Harness backoff (0.1 s to 1 s) is too short for 429s; `insufficient_quota` looks like a 429 | Treat a quota 429 as permanent; decide what to do with `Retry-After` |
| [3.3](#33-text-and-function-calls-in-one-response) | **P0** | `ModelResponse` can't hold text and tool calls together; the provider can return both | Decide the rule: tool calls win, the text is dropped and counted |
| [3.4](#34-truncated-output-becomes-a-successful-answer) | **P0** | A `length` or incomplete response with text would come back from `run_agent` as a successful answer | The adapter raises on `status == "incomplete"` |
| [4.1](#41-reasoning-items-store-and-item-ids-across-tool-turns) | **P0** | The plan never mentions reasoning items, `store`, or `fc_…` item IDs versus `call_…` IDs | Settle in Step 1; set `store=False` explicitly |
| [5.1](#51-the-default-test-run-will-fail-to-collect) | **P0** | `test_openai_model.py` imports `openai`, so the default (no-extra) test command fails during collection | `pytest.importorskip("openai")` at module top |
| [7.1](#71-data-retention-store-defaults-to-true) | **P0** | The Responses API stores responses by default (**verify**) | Send `store=False`; document it |
| [3.5](#35-unknown-tools-bad-arguments-and-denials-end-the-run) | P1 | One hallucinated tool name or bad argument ends the run; this shapes the live eval | Write eval expectations around this; don't add a repair loop in this phase |
| [3.6](#36-deadline-and-provider-timeout-are-not-wired-together) | P1 | The adapter can't see the remaining deadline; the default 30 s may be too short | Per-attempt SDK timeout below the run deadline; live tests set explicit limits |
| [3.7](#37-usage-invariant-and-missing-token-categories) | P1 | `total == input + output` is enforced; a mismatch would fail an otherwise good turn | Omit usage on a mismatch; don't fail the turn |
| [3.8](#38-strict-mode-decision-is-left-open) | P1 | The strict-mode choice is left open | Strict only when the schema qualifies; otherwise non-strict, with local validation still the authority |
| [3.9](#39-finish-reason-mapping-is-unspecified) | P1 | Responses has no `finish_reason`; the mapping isn't written down | Add a mapping table to the plan |
| [4.2](#42-the-demo-tool-is-brittle-against-a-real-model) | P1 | `search_notes` requires every query word to appear; real models paraphrase | Rewrite the tool description; budget for an extra search in the limits |
| [4.3](#43-model-id-and-reasoning-parameters) | P1 | Model ID unverified; no `reasoning.effort`, `tool_choice` or `parallel_tool_calls` settings | Add an explicit configuration object |
| [5.2](#52-fakes-should-use-real-sdk-types) | P1 | Hand-built fakes can drift from the SDK's real response shape | Build fake responses with SDK pydantic models |
| [5.3](#53-live-eval-design-cases-that-cannot-run-live-and-no-pass-bar) | P1 | A "transient failure" case can't be triggered live; no pass threshold for nondeterministic results | Move that case offline; set a pass bar |
| [6.1](#61-exact-pin-vs-lower-bound-for-an-optional-extra) | P1 | An exact pin inside a library extra causes conflicts for anyone who installs it | Lower bound in the extra; `uv.lock` holds the exact version |
| [7.2](#72-cost-controls-are-described-but-not-quantified) | P1 | Cost controls aren't quantified | Estimate before running; set a project budget; cap cases and turns |
| [3.10](#310-system-message-mapping) | P2 | The system-message mapping is left open | Developer-role input items, kept in order |
| [3.11](#311-request-id-source) | P2 | The request ID source isn't named | `response._request_id` (**verify**), tested |
| [5.4](#54-live-telemetry-has-no-home-for-model_id) | P2 | `HarnessEvent` has no `model_id` field | The live test writes the model ID to its own record; collect events with `event_handler` |
| [6.2](#62-verifying-both-install-paths) | P2 | "Verify both paths" doesn't say how | Concrete commands, given in the item |
| [6.3](#63-repository-tooling-is-behind-the-workspace-standard) | P2 | No lint or type check in the verification steps; repo layout differs from the workspace standard | Keep Phase 07 focused; file a separate tooling phase |
| [7.3](#73-cancellation-and-timeouts-can-still-bill) | P2 | A cancelled or timed-out request may still be billed | Document it next to the retry-charge note |
| [8.x](#8-plan-structure-and-exit-criteria) | P2 | Exit criteria aren't measurable; the configuration surface isn't defined; work isn't broken into tracked items | See Section 8 |

---

## 3. Mismatches between the plan and the harness contracts

### 3.1 Retries multiply: SDK retries × harness retries

**Evidence.** `run_agent` wraps every model call in
`retry_operation(..., safe_to_retry=True)`
([`harness.py:630-634`](../harness.py#L630-L634)), which tries up to
`RetryPolicy.max_attempts = 3` times
([`reliability.py:24-26`](../reliability.py#L24-L26)). `AsyncOpenAI` also
retries connection errors, 408, 409, 429 and 5xx on its own, by default
`max_retries=2` (**verify**). The plan says "avoid retries for malformed
output…" but never mentions the SDK's own retry layer.

**Why it matters.** One model turn could be sent up to 3 × 3 = 9 times. Each
send can be billed. The `attempts` count in `model.completed` and
`model.failed` events would show 1 to 3 while the provider actually saw up to
9 requests, so the telemetry the plan relies on to "review billable usage"
would undercount.

**Action.** Construct the client with `max_retries=0` in the adapter's
default factory. Also reject or warn on an injected client whose
`max_retries` is not 0, if the SDK exposes that setting. Add a unit test
asserting the default client is built with `max_retries=0`. Write in the
README that the harness `RetryPolicy` is the only retry layer.

**Options and recommendation.** (a) The harness owns retries and the SDK is
set to 0. (b) The SDK owns retries, and the adapter maps every error to
`PermanentOperationError` so the harness never retries. (c) Keep both.
**Recommendation: (a).** It keeps a single, observable retry policy that
already sits inside the run deadline, and the events count attempts
correctly. (b) hides attempts from telemetry. (c) multiplies cost.

### 3.2 Rate-limit retries are useless at the harness backoff

**Evidence.** The harness backoff starts at 0.1 s and is capped at 1.0 s
([`reliability.py:24-26`](../reliability.py#L24-L26),
[`reliability.py:60-65`](../reliability.py#L60-L65)). It has no way to honor
`Retry-After`. In the OpenAI API, `RateLimitError` (HTTP 429) covers both
short-term rate limiting and `insufficient_quota` (no credit or budget left),
told apart by the error `code` (**verify**).

**Why it matters.** Mapping every 429 to `TransientOperationError` means a
quota failure is retried three times for nothing, and a real rate limit is
retried within about 1 s, which almost never helps. Both burn deadline time.

**Action.** In the error-mapping table, add:

| SDK exception | Condition | Maps to |
| --- | --- | --- |
| `APITimeoutError`, `APIConnectionError` | — | `TransientOperationError` (note the double-charge risk) |
| `InternalServerError` (5xx) | — | `TransientOperationError` |
| `RateLimitError` | `code == "insufficient_quota"` | `PermanentOperationError` |
| `RateLimitError` | any other code | `TransientOperationError` |
| `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `BadRequestError`, `UnprocessableEntityError` | — | `PermanentOperationError` |
| `ConflictError` (409) | — | decide in Step 1 (**verify** what it means for Responses) |
| anything else | — | propagate unchanged |

Chain the original exception (`raise ... from error`) so the status code and
request ID stay available while debugging. The events record only
`error_type`, so nothing sensitive reaches telemetry.

**On `Retry-After`. Options:** (a) ignore it for now and document that the
harness backoff is not tuned for rate limits; (b) give `RetryPolicy` a way to
take a server-suggested delay. **Recommendation: (a) for Phase 07.** Live
tests run serially at low volume, so 429s should be rare. (b) changes a core
contract shared by tools and models and deserves its own design. Record (b)
as a follow-up.

### 3.3 Text and function calls in one response

**Evidence.** `ModelResponse.__post_init__` rejects a response that carries
both `content` and `tool_calls`
([`models.py:337-340`](../models.py#L337-L340)). The plan says "never both"
but doesn't say what the adapter does when the provider *sends* both. With the
Responses API, an `output` list can hold a `message` item (for example a short
preamble such as "Let me search the notes") together with one or more
`function_call` items, plus `reasoning` items.

**Why it matters.** Without a rule, the implementer has to choose between
raising, which fails runs that would otherwise succeed and makes the live eval
flaky, and quietly dropping the text, which conflicts with the plan's "never
fabricate or hide" stance.

**Options.** (a) If any `function_call` item is present, return only the tool
calls and drop the message text. (b) Raise `PermanentOperationError` when both
are present. (c) Change `ModelResponse` to allow both.
**Recommendation: (a), written into the plan as a deliberate rule.** The
tool calls are the actionable part of the turn. The harness already rebuilds
history only from tool calls ([`harness.py:640-645`](../harness.py#L640-L645)),
and preamble text has no effect on the outcome. Document it, cover it with a
unit test, and leave the dropped text out of telemetry, in line with the
redaction rules. (c) changes a contract that the Phase 06 tests depend on, and
(b) penalizes normal model behavior.

### 3.4 Truncated output becomes a "successful" answer

**Evidence.** When `response.content is not None`, `run_agent` returns it at
once ([`harness.py:713-744`](../harness.py#L713-L744)). `finish_reason` only
goes into the `model.completed` event. If the adapter returns a partial answer
with `finish_reason="length"`, the caller receives it as a normal `str`
answer.

**Why it matters.** The plan's Step 4.4 ("make refusal/incomplete… explicit")
can't be done through `finish_reason`, because nothing reads it. This is
especially likely with a reasoning model. Reasoning tokens count against
`max_output_tokens`, so a low cap set "for cost" can give `status:
"incomplete"` with little or no visible text (**verify**).

**Options.** (a) The adapter raises `PermanentOperationError` (or a subclass,
see 8.3) when `status == "incomplete"`, whatever partial output came back.
(b) Return partial content with `finish_reason="length"` and rely on callers
to check events. (c) Teach `run_agent` to reject `length`.
**Recommendation: (a).** It meets the plan's "no success-shaped result"
promise without changing the core harness, and the `model.failed` event
records `error_type`. Keep `finish_reason="length"` and `"content_filter"`
for the narrow case where the provider reports one of them but the response
is otherwise complete, if such a case exists. Record (c) as a possible later
contract change.

### 3.5 Unknown tools, bad arguments and denials end the run

**Evidence.** An unknown tool name raises `ValueError`
([`harness.py:213-215`](../harness.py#L213-L215)). An argument that fails the
schema raises in `_validate_against_schema`
([`harness.py:217`](../harness.py#L217)). A missing capability raises
`AuthorizationDeniedError` ([`harness.py:761-772`](../harness.py#L761-L772)).
None of these is retried, and none is sent back to the model.

**Why it matters.** This is a sound, fail-closed design, but the plan's live
evaluation section reads as if the model might "handle" a denial or a
no-evidence result. In this harness a denial **is** a run failure
(`AuthorizationDeniedError` from `run_agent`). An adapter bug that turns
`"query"` into `"Query"` also shows up as a run failure that looks like a
model failure.

**Action.**
- In Step 6, state each live case's expected outcome as one of: answer that
  contains X, `AuthorizationDeniedError` before any `tool.started` event,
  `ExecutionLimitExceededError`, and so on.
- Add an offline test showing that a provider-requested unknown tool raises
  before execution, and that a provider-requested tool with arguments that
  fail the schema raises before execution. The plan covers only the
  unauthorized case.
- Don't add a "send the error back to the model" repair loop in Phase 07. It's
  a real feature, but it changes harness semantics and belongs in its own
  phase. List it under follow-ups.

### 3.6 Deadline and provider timeout are not wired together

**Evidence.** The plan says to "configure provider-side request timeout
consistently with the harness's overall execution deadline." But
`Model.complete` receives only `messages` and `available_tools`
([`models.py:370-377`](../models.py#L370-L377)), so the adapter can't know how
much of the run deadline is left. The default `timeout_seconds` is 30
([`execution.py:9`](../execution.py#L9)). The SDK's default request timeout is
600 s (**verify**).

**Why it matters.** The `asyncio.timeout` around the run still ends the call,
so the SDK timeout isn't a correctness issue. It matters for retries. If one
attempt can use the whole run deadline, the harness retry never gets to run.
A 30 s run deadline with a reasoning model doing two or three turns may also
time out on ordinary requests and get logged as flakiness.

**Action.**
- Add `request_timeout_seconds` to the adapter configuration and validate
  that it's finite and positive. Write down the rule: `request_timeout_seconds
  × RetryPolicy.max_attempts` should fit within `timeout_seconds` for the turn
  count you expect.
- Live tests and the example pass explicit `ExecutionLimits` (the guide
  already suggests `timeout_seconds=45, max_steps=3, max_tool_calls=2`) and
  explicit `RetryPolicy`. They should never rely on the defaults.
- Measure the first smoke test's latency, then set the timeout from data.
- Don't add a deadline parameter to `Model.complete` in this phase. That would
  break the Phase 06 protocol, and the plan rightly avoids that.

### 3.7 Usage invariant and missing token categories

**Evidence.** `ModelUsage` and `HarnessEvent` both require `total_tokens ==
input_tokens + output_tokens`
([`models.py:322-325`](../models.py#L322-L325),
[`observability.py:86-97`](../observability.py#L86-L97)). Responses usage
also reports `output_tokens_details.reasoning_tokens` and
`input_tokens_details.cached_tokens` (**verify**).

**Why it matters.** The plan says to "validate integer counts and totals" but
not what happens when validation fails. If the adapter builds `ModelUsage`
directly, a provider total that doesn't add up (for example from a future
token category) raises `ValueError` and fails a good turn over metadata.

**Options.** (a) If the counts don't satisfy the invariant, set
`usage=None`. (b) Recompute `total = input + output`. (c) Raise.
**Recommendation: (a).** (b) fabricates a number the provider didn't report,
and (c) fails a correct answer over metadata. Add a unit test for it. Leave
reasoning and cached tokens out of `ModelUsage` in Phase 07, since adding them
changes both the response and event contracts. Do have the live eval record
them in its own result file (5.4), because reasoning tokens are where a
reasoning model's cost goes.

### 3.8 Strict-mode decision is left open

**Evidence.** The harness schema subset allows optional properties
(`required` ⊆ `properties`) and `additionalProperties` that defaults to
`True` ([`models.py:74-91`](../models.py#L74-L91)). OpenAI strict mode
requires every property to be listed in `required`, `additionalProperties:
false` on every object, and `items` on every array (**verify**). The demo
`search_notes` schema meets all of these
([`tools.py:34-43`](../tools.py#L34-L43)).

**Options.** (a) Send `strict: true` when the schema qualifies and `strict:
false` otherwise, with local validation still the authority. (b) Reject any
tool whose schema doesn't qualify. (c) Rewrite schemas so they qualify (for
example by making optional fields nullable).
**Recommendation: (a).** Local validation in `_prepare_tool_call` runs before
execution either way, so non-strict mode weakens nothing that the harness
enforces. The plan's worry about "silently weakening" applies to (c), which
should stay forbidden. Add a pure function `is_strict_compatible(schema) ->
bool` with table-driven tests. Note that `title` and `description` keywords
inside nested schemas should be checked against the strict-mode keyword list
as well.

### 3.9 Finish-reason mapping is unspecified

The Responses API has no `finish_reason` field. Its outcome comes from
`status`, `incomplete_details.reason` and the item types in `output`
(**verify**). Put this table in the plan so the implementation and the tests
share one definition:

| Provider result | Adapter returns |
| --- | --- |
| `status == "completed"` and at least one `function_call` item | `tool_calls`, `finish_reason="tool_calls"` (text dropped, per 3.3) |
| `status == "completed"`, `message` with `output_text` and no function call | `content`, `finish_reason="stop"` |
| `status == "completed"`, `message` containing only a `refusal` part | `content` = refusal text, `finish_reason="other"` (see 10, decision 5) |
| `status == "incomplete"` (any reason) | raise `PermanentOperationError` subclass (3.4) |
| `status in {"failed", "cancelled"}` or `error` present | raise `PermanentOperationError` subclass |
| `completed` with no usable item, or text that is empty after joining | raise `PermanentOperationError` subclass |
| Unknown `output` item type | ignore `reasoning`; raise on anything else not listed |

### 3.10 System-message mapping

The harness always places a single `SystemMessage(SYSTEM_PROMPT)` first
([`harness.py:121-125`](../harness.py#L121-L125)), but `Message` allows a
system message at any position.

**Options.** (a) Map each `SystemMessage` to an input item with role
`developer` (or `system`), kept in order. (b) Pull the first system message
out into `instructions` and reject any others.
**Recommendation: (a).** It's a total function over every valid `Message`
sequence and keeps message order intact, with no hidden assumption about
where `run_agent` puts the prompt. Confirm in Step 1 which role the chosen
model expects.

### 3.11 Request-ID source

The SDK attaches the `x-request-id` header to returned objects as
`response._request_id` (**verify**). This is a different value from
`response.id` (`resp_…`), and the plan is right to keep the two apart. Name
the attribute in the plan, read it with `getattr(..., "_request_id", None)`,
and test both the present and absent cases. Note that the attribute is
nominally private, so an SDK upgrade could break it. The pinned lock version
and the test would catch that.

---

## 4. Provider-behavior assumptions to settle before coding

### 4.1 Reasoning items, `store`, and item IDs across tool turns

This is the largest omission. The plan doesn't mention any of the following,
and each one affects whether a multi-turn tool call works:

1. **`function_call` items carry two IDs** (**verify**): `id` (`fc_…`, the
   item ID) and `call_id` (`call_…`, the correlation ID). `ToolCall.call_id`
   has to be the `call_id`, and `function_call_output.call_id` has to match
   it. When replaying a past call as input, decide whether to send the `fc_…`
   item ID at all. The harness doesn't store it, and replaying it with
   `store=False` can cause "item not found" errors (**verify**).
2. **Reasoning items.** For reasoning models, OpenAI recommends sending the
   previous turn's reasoning items back alongside the function-call items. In
   stateless mode (`store=False`) that means asking for
   `include=["reasoning.encrypted_content"]` and replaying the encrypted
   blobs (**verify**). `AssistantToolCallMessage` has nowhere to keep opaque
   provider items.
3. **`store`.** See 7.1.

**Options for reasoning items.**
(a) Don't replay them. Send only `function_call` and `function_call_output`
items, check in the live smoke test that the second turn works, and document
any quality cost.
(b) Keep a bounded, per-adapter-instance cache keyed by `call_id`, holding
encrypted reasoning items for replay within a run.
(c) Add an opaque `provider_state` field to `AssistantToolCallMessage`.
(d) Use `previous_response_id`, which is out of scope because it's
provider-managed state.
**Recommendation: (a) for Phase 07, with (b) as the named fallback** if the
live smoke test shows that the API rejects requests without reasoning items or
that tool-use quality drops clearly. (a) needs no contract change and matches
the plan's "no provider-managed conversation state" scope. (c) changes the
serialized message format that Phase 05 persists, and (d) is excluded by the
plan.

**Action.** Add these three items to Step 1's checklist. Add a
"replay without reasoning items" assertion to the live smoke test.

### 4.2 The demo tool is brittle against a real model

**Evidence.** `search_notes` returns a note only when **every** non-stopword
query term appears in it ([`tools.py:11-30`](../tools.py#L11-L30)). The
stopword list is seven words. A natural model query such as `"version 2.4
release date"` returns `"No matching notes found."`, because "release" and
"date" don't appear in the note.

**Why it matters.** The plan's main exit check ("one end-to-end read-only
tool run passes") and the "grounded answer" eval case would fail because of
the toy tool, not the adapter. The model would probably retry with another
query, which uses up `max_tool_calls` (the guide suggests 2) and can end in
`ExecutionLimitExceededError`.

**Options.** (a) Change only the tool's `description` to tell the model how
matching works (for example: "Use 1–3 short keywords that must all appear in
a note, such as `version 2.4`."). (b) Change the matching logic to match any
word or score by overlap. (c) Leave it and accept flaky results.
**Recommendation: (a).** No Phase 06 test asserts on the `search_notes`
description, and the golden set's tool queries would still match. It
improves the live run without changing behavior that existing tests rely on.
Set `max_tool_calls` to at least 3 in live tests so one reformulated query
doesn't end the run. Record (b) as a possible change for when a real
retriever arrives.

### 4.3 Model ID and reasoning parameters

- The plan rightly flags that "GPT Luna 6.2" isn't a catalog name. It
  doesn't say what happens if the account can't access `gpt-6-luna`. Name a
  fallback model (or "stop and ask") in Step 1 so the work doesn't stall.
- If the model is a reasoning model, sampling parameters (`temperature`,
  `top_p`) may be rejected (**verify**). The adapter shouldn't send them.
- Missing settings that affect cost and behavior: `reasoning.effort`,
  `max_output_tokens`, `tool_choice` (`"auto"`), `parallel_tool_calls`, and
  `store`. Put them in one validated configuration object (8.2) with
  documented defaults, rather than scattering them through call sites.

**Recommendation on `parallel_tool_calls`:** leave it at the provider default
(enabled). The harness already handles several calls per turn
([`harness.py:746-791`](../harness.py#L746-L791)), and the plan explicitly
asks for multi-call tests.

---

## 5. Testing gaps

### 5.1 The default test run will fail to collect

The plan's first verification command is
`uv run --extra dev python -m pytest tests\intermediate_agentic_harness`,
which runs without the `openai` extra. A `test_openai_model.py` that imports
`openai` at module level, directly or through `openai_model.py`, will raise
`ModuleNotFoundError` during collection and fail the whole run.

**Action.** Start both new test modules with
`openai = pytest.importorskip("openai")`, and only then import the adapter.
Add one test that runs **without** the extra and checks two things: `import
intermediate_agentic_harness` works, and `import
intermediate_agentic_harness.openai_model` raises an `ImportError` whose
message names the extra (`pip install toy-agentic-harness[openai]` or the uv
equivalent). Skip that test when `openai` *is* installed.

### 5.2 Fakes should use real SDK types

The plan says "injectable async client" but doesn't say what the fake
returns. If the tests build `SimpleNamespace` objects or dicts, the parser is
tested against the author's idea of the response shape, which is the usual
way adapter tests pass while production breaks.

**Action.**
- Define a narrow `Protocol` for what the adapter needs (an object with
  `responses.create(**kwargs) -> Awaitable[Response]`). The adapter depends on
  the Protocol, and the default factory builds `AsyncOpenAI(max_retries=0,
  timeout=...)`.
- Build fake responses with the SDK's own models (for example
  `openai.types.responses.Response.model_validate({...})`), so field names and
  types are checked by the pinned SDK.
- Have the fake record the `kwargs` it receives, and compare them with whole
  expected request dicts, as the plan's "exact request payload" exit asks.
- Build real SDK exception instances in the error-mapping tests. They need an
  `httpx.Response` and request (**verify** constructor signatures), so don't
  subclass them loosely.

### 5.3 Live eval design: cases that cannot run live, and no pass bar

- **Transient failure** can't be triggered reliably against the live API.
  Move it to the offline suite, where a fake raises `APITimeoutError` and the
  test asserts a retry happened. If one live check is still wanted, point a
  separate client at an unroutable `base_url` with a tiny timeout. That makes
  no billable call, so it doesn't really need to be in the live suite.
- **Denial** needs no live model call to prove that nothing executed when
  the model requested the tool *and* the principal lacked the capability. The
  live version costs a call and depends on the model choosing the tool. Keep
  it live only if the goal is to watch real model behavior, and assert on
  events (`policy.denied`, no `tool.started`), not on answer text.
- **No pass threshold.** Nondeterministic cases need a rule. Suggested:
  each case runs once by default, and `LIVE_EVAL_REPEATS=N` (default 1, max
  5) runs it N times. A case passes if it meets its property check in at
  least ⌈0.8·N⌉ runs. The smoke test and the single end-to-end run have to
  pass outright.
- **Marker hygiene.** Register a `live` marker in
  `[tool.pytest.ini_options].markers` (and consider `--strict-markers`). Put
  the opt-in check in a `conftest.py` fixture, not in each test, so "skip
  without opt-in" and "fail when opted in without a key" stay consistent.
- **Ordering.** Make the smoke test a precondition, so the end-to-end cases
  are skipped with a clear reason if it fails. That keeps one key or access
  problem from producing N separate failures and N charges.

### 5.4 Live telemetry has no home for `model_id`

The plan says to "record model ID, case ID, outcome, latency, usage, and
request ID." `HarnessEvent` has `provider_request_id` and token counts but no
`model_id` or `case_id` field ([`observability.py:33-50`](../observability.py#L33-L50)).

**Recommendation:** don't change `HarnessEvent` in this phase. The live test
collects events through `event_handler`, then writes one JSON line per case
(model ID, configuration hash, case ID, outcome, latency, token totals from
the events, reasoning tokens from the raw usage, request IDs) to an
**untracked** results path. Add that path to `.gitignore`, which today covers
only build and cache folders. It should never contain prompts, answers or
tool output.

### 5.5 Smaller test additions

- A test that a `ToolSpec` with a schema that doesn't qualify for strict mode
  is sent with `strict: false` (per 3.8), and that local validation still
  rejects bad arguments.
- A test that the adapter does not mutate the `messages` or tools it receives.
  The harness passes deep copies ([`harness.py:621-624`](../harness.py#L621-L624)),
  but the adapter shouldn't depend on that.
- A test for duplicate `call_id`s in one provider response. `ModelResponse`
  rejects them ([`models.py:347-349`](../models.py#L347-L349)). Make sure the
  adapter turns that into the adapter's own error type, not a bare
  `ValueError`.
- A test that `arguments` given as the JSON string `"null"`, a list or a
  number raises. The plan says "require an object". Make that a
  parametrized test.
- Reuse the Phase 06 golden cases
  ([`golden_evaluations.json`](../../../tests/intermediate_agentic_harness/golden_evaluations.json))
  as the first two live cases, checked with `expected_answer` as a substring
  of the final answer. That links the offline and live suites at no extra
  design cost.

---

## 6. Dependencies, packaging and tooling

### 6.1 Exact pin vs lower bound for an optional extra

The plan says to add "a pinned, reviewed `openai` SDK version." For a
*library's* optional extra, an exact `==` pin forces that version on every
consumer and causes resolver conflicts. Reproducibility already comes from
`uv.lock`.

**Recommendation:** in `[project.optional-dependencies]` use
`openai = ["openai>=X.Y"]`, where `X.Y` is the latest release on the day the
dependency is added (check the date and the index first: `date +%F`, then
`uv pip index versions openai` or `uv add --optional openai openai`). The
exact resolved version lives in `uv.lock`. Record that version in the README
as "tested with". This is also the first third-party runtime dependency the
distribution has had (`dependencies = []`). Note in the plan that it brings
`httpx`, `pydantic` and others into the extra, and review the lock diff for
that.

### 6.2 Verifying both install paths

"Verify both installation paths" needs concrete steps. `uv sync` removes
extras that weren't requested, so run the two paths one after the other:

```powershell
uv sync --extra dev                    # SDK absent
uv run python -c "import importlib.util, intermediate_agentic_harness; assert importlib.util.find_spec('openai') is None"
uv run --extra dev python -m pytest tests\intermediate_agentic_harness
uv run python -m intermediate_agentic_harness.demo

uv sync --extra dev --extra openai     # SDK present
uv run python -c "import intermediate_agentic_harness.openai_model"
uv run --extra dev --extra openai python -m pytest tests\intermediate_agentic_harness
```

Also check that `uv build` output doesn't include `plans/` or test fixtures
that weren't meant to ship. The wheel currently packages the whole
`src/intermediate_agentic_harness` directory, Markdown files included.

### 6.3 Repository tooling is behind the workspace standard

The repository has no ruff, no type checker and no lint step. It keeps tests
in a top-level `tests/`, relies on `pythonpath = ["src"]`, and pins
`hatchling==1.33.0` in `build-system`. The workspace standard asks for ruff
(with relative imports banned), `ty` with every rule set to error, tests
placed next to their packages under `src/`, and `testpaths = ["src"]`.

**Options.** (a) Bring the repository up to the standard inside Phase 07.
(b) Follow the repository's current conventions in Phase 07 and file a
separate "tooling and layout" phase. (c) Add only a `ty`/ruff check limited
to the new module.
**Recommendation: (b).** Phase 07 already touches a provider boundary, a new
dependency and a live-test harness. Moving every test file at the same time
would hide the real diff and make the phase harder to review and revert.
Name the follow-up phase in the roadmap so it isn't forgotten. If (c) is
cheap, it's a reasonable extra. A strictly typed adapter is especially useful
when parsing SDK unions.

---

## 7. Security, data handling and cost

### 7.1 Data retention: `store` defaults to true

The Responses API stores responses by default, unless the project has a
zero-data-retention arrangement (**verify**). The plan mentions "review
provider data controls" but doesn't set anything. Add `store=False` to every
request by default, as a configuration field, and assert it in the
request-payload unit test. This also fits the plan's stated scope of "no
provider-managed conversation state."

### 7.2 Cost controls are described but not quantified

**Action.** Before the first live batch:
1. Set a monthly budget or limit on the OpenAI project used for testing.
   Use a dedicated project and key for this repository.
2. Compute a worst-case estimate in the plan: cases × repeats × max turns
   (`max_steps`) × harness attempts (`max_attempts`) × (`input + max_output`
   tokens) × current price. With `max_retries=0` (3.1), that's the true
   ceiling.
3. Set `max_output_tokens` high enough that reasoning doesn't truncate the
   answer (see 3.4). Measure it in the smoke test rather than guessing.
4. Print a usage summary at the end of the live session (total tokens,
   reasoning tokens, request count) so the plan's "billable usage is
   reviewed" exit step has something to look at.

### 7.3 Cancellation and timeouts can still bill

A request that `asyncio.timeout` cancels may already have been processed and
billed by the provider. Add this to the plan's existing note that "retry
after ambiguous failure may charge again."

### 7.4 Secret handling details

The plan's secret handling is good. Two additions:
- The adapter must never put the client, its headers or its configuration in
  an exception message or `repr`. Give the configuration dataclass a
  `__repr__` that leaves out any `api_key`, or better, don't keep the key in
  the configuration at all and let the SDK read `OPENAI_API_KEY`.
- The live `conftest.py` should check only whether the key is present
  (`bool(os.environ.get(...))`) and never print it, not even partly masked.

---

## 8. Plan structure and exit criteria

### 8.1 Make exit criteria measurable

Several exits are hard to check ("passes with the configured real model",
"billable usage is reviewed"). Suggested replacements:

- **Step 3 exit:** a pure `build_request(messages, tools, config) -> dict` is
  covered by table-driven tests for each `Message` variant, 0, 1 and 2 tools,
  strict-qualifying and non-qualifying schemas, and `store=False`.
- **Step 4 exit:** a pure `parse_response(Response) -> ModelResponse` is
  covered for every row of the 3.9 table and the 3.2 error table.
- **Step 5 exit:** a mocked two-turn run through `run_agent` emits exactly
  the event sequence `run.started → model.completed(tool_calls) →
  policy.allowed → tool.started → tool.completed → model.completed(stop) →
  run.completed`, and the second request holds the matching
  `function_call_output`.
- **Step 6 exit:** the smoke test passes, the end-to-end run passes, and
  each eval case meets the 5.3 pass bar. The results JSONL exists and holds no
  content fields. Total cost is at or below the 7.2 estimate.

Splitting the adapter into pure `build_request` and `parse_response`
functions plus a thin async `complete` is itself a recommendation. Most tests
then need no fake client at all.

### 8.2 Define the configuration surface

Add an `OpenAIResponsesConfig` frozen dataclass with `__post_init__`
validation, following the style of `ExecutionLimits` and `RetryPolicy`. It
should hold `model_id`, `max_output_tokens`, `request_timeout_seconds`,
`reasoning_effort | None`, `store=False`, and `parallel_tool_calls | None`.
`OpenAIResponsesModel(config, client=None)` builds the default client when
none is given. The plan should list these fields so the review covers the
API, not only the behavior.

### 8.3 Name the adapter's error types

The plan says that malformed responses go "through the existing error
boundary" and that unknown exceptions propagate. Define
`ProviderResponseError(PermanentOperationError)` for malformed, incomplete,
empty or ambiguous provider output. Callers can then tell "the provider sent
garbage" apart from "the provider refused the request," and the harness still
won't retry it. Every adapter-raised error should be an `OperationError`
subclass, except programming errors.

### 8.4 Decouple offline work from account access

Step 1 puts "confirm the user's API project has access" ahead of all other
work. Steps 2–5 need no account. Reorder so that Step 1 covers only the
SDK and documentation checks, and account and model access becomes a gate in
front of Step 6. Implementation can then proceed while access is being
arranged.

### 8.5 Track the work as issues

The workspace uses beads (`bd`) for tracking, but this repository has no
`.beads/` folder. Once the plan is approved, file one issue per plan step and
one per P0/P1 amendment below, with dependencies (for example "5.1
importorskip" blocks "Step 7 verification"). That gives the "exit status"
in `projected_changes.md` something concrete to point to.

### 8.6 Follow-ups to record now, not do now

- Return tool errors, unknown tools and denials to the model as a repair turn
  (3.5).
- Honor `Retry-After` in `RetryPolicy` (3.2).
- A distinct refusal or incomplete outcome in the `run_agent` result contract
  (3.4, 10.5).
- Reasoning and cached token fields in `ModelUsage` and `HarnessEvent` (3.7).
- Pass the remaining deadline to `Model.complete` (3.6).
- Repository tooling and layout phase (6.3).

---

## 9. Proposed amendments, by plan section

| Plan section | Amendment |
| --- | --- |
| §2 Assumptions | Add: the harness owns retries (SDK `max_retries=0`); `store=False`; no reasoning-item replay in Phase 07 (4.1, fallback named) |
| §3 Provider boundary | Add the narrow client Protocol, the `OpenAIResponsesConfig` fields (8.2) and the split into pure build and parse functions (8.1) |
| §3 Message/tool translation | System messages become developer-role items (3.10); `call_id` vs `fc_` ID rule (4.1); strict mode only when the schema qualifies (3.8); tool calls win over preamble text (3.3) |
| §3 Response metadata and errors | Insert the finish-reason table (3.9) and the error table (3.2); usage omitted on mismatch (3.7); `_request_id` source (3.11); `ProviderResponseError` (8.3); raise on incomplete (3.4) |
| §4 Step 1 | Add verification of: SDK retry and timeout defaults, `store` default, reasoning-item requirements, item-ID replay, sampling-parameter support, the 429 quota code; name a fallback model. Move account access to a gate before Step 6 (8.4) |
| §4 Step 2 | Lower bound in the extra, exact version in the lock (6.1); concrete two-path commands (6.2) |
| §4 Step 3 | Default client `max_retries=0`; `request_timeout_seconds` rule (3.6) |
| §4 Step 5 | `importorskip` (5.1); SDK-typed fakes (5.2); unknown-tool and bad-argument tests (3.5); exact event-sequence exit (8.1) |
| §4 Step 6 | Rewrite the `search_notes` description and set `max_tool_calls ≥ 3` (4.2); explicit `ExecutionLimits`/`RetryPolicy`; move the transient case offline; pass bar; registered marker plus conftest gate; smoke test as precondition; untracked JSONL results (5.3, 5.4) |
| §4 Step 7 | Add a cost-estimate check and the usage summary (7.2) |
| §6 Risks | Add rows: retry multiplication, reasoning-token truncation, tool brittleness, data retention default, item-ID replay errors |
| §7 Checklist | Add the decisions in Section 10 |

## 10. Decisions for the user, with recommendations

1. **Model ID.** Confirm `gpt-6-luna`, and name the fallback if the project
   lacks access. *Recommendation:* `gpt-6-luna`, with "stop and ask" as the
   fallback rather than switching models on our own, because model choice
   changes cost and results.
2. **Who owns retries.** *Recommendation:* the harness; SDK `max_retries=0`
   (3.1).
3. **Text plus tool calls in one response.** *Recommendation:* tool calls
   win, and the text is dropped and documented (3.3).
4. **Incomplete or truncated output.** *Recommendation:* the adapter raises
   `ProviderResponseError`; no partial answers (3.4).
5. **Refusals.** The plan offers "documented limitation" or "typed result."
   *Recommendation:* keep it a documented limitation in Phase 07, but map a
   refusal-only message to `finish_reason="other"` so the `model.completed`
   event tells it apart from a normal `stop`. That gives observability at no
   contract cost. Add a typed refusal outcome together with the follow-up for
   incomplete outcomes (8.6).
6. **Reasoning-item replay.** *Recommendation:* don't replay in Phase 07, and
   keep the per-run cache as the fallback if the smoke test shows it's needed
   (4.1).
7. **Strict mode.** *Recommendation:* strict only when the schema qualifies;
   otherwise non-strict, with local validation as the authority (3.8).
8. **Tooling and layout migration.** *Recommendation:* a separate phase, not
   part of Phase 07 (6.3).
9. **Live-test spend ceiling.** Choose a dollar ceiling for the Phase 07 live
   runs. *Recommendation:* set it on the OpenAI project itself, so the limit
   doesn't depend on test code being correct (7.2).
