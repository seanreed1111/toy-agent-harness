# Real LLM Testing Guide

> **Update (Phase 07):** the adapter and tests described below now exist on
> branch `phase-07-openai-provider`. Implemented commands:
>
> ```console
> uv sync --extra dev --extra openai
> uv run --extra dev --extra openai python -m pytest tests/intermediate_agentic_harness   # offline
> # PowerShell, billable: $env:RUN_LIVE_LLM_TESTS = "1"; $env:LIVE_EVAL_REPEATS = "1"
> uv run --extra dev --extra openai python -m pytest tests/intermediate_agentic_harness/test_openai_live.py -s
> uv run --extra openai python -m intermediate_agentic_harness.openai_demo
> ```
>
> The steps below are the original plan and are kept for background.

This guide lays out the work needed to call a real model through the Phase 6
harness. It is an implementation plan, not a provider adapter: this branch
still has no provider SDK, API credentials, or live-model test.

## First: confirm the model name

“GPT Luna 6.2” is not the exact name in the current OpenAI model catalog.
The catalog lists **GPT-6 Luna**, with API model ID `gpt-6-luna`, and a
separate **GPT-6.2 Sol**, with API model ID `gpt-6.2-sol`. If “GPT Luna 6.2”
means a different model or provider, confirm its exact API model ID and
endpoint before building the adapter. Model names, availability, access, and
pricing can change; recheck the provider's current documentation and your
account access when setting this up.

For OpenAI, the official model page says GPT-6 Luna supports the Responses API
and function calling. The Responses API is the recommended starting point for
the tool-calling adapter described below.

- [OpenAI model catalog](https://developers.openai.com/api/docs/models)
- [GPT-6 Luna model details](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [GPT-6.2 Sol model details](https://developers.openai.com/api/docs/models/gpt-6.2-sol)
- [Responses API function calling](https://developers.openai.com/api/docs/guides/function-calling)

## What exists here and what is missing

The harness already defines the provider-neutral `Model.complete` protocol,
typed messages and tool specifications, `ModelResponse`, normalized finish
reasons, token usage, request IDs, retries, deadlines, and lifecycle events.
It also has an offline fake adapter and deterministic evaluation examples.

The real-provider integration still needs:

1. An optional provider SDK dependency and secure API credentials.
2. A concrete async adapter that translates between provider request/response
   types and this package's typed contracts.
3. Adapter unit tests and an opt-in live API smoke test.
4. A real-model evaluation run using only safe, authorized tools.

Keep the provider SDK optional so users of the demo and core harness do not
need it installed.

## Setup sequence

### 1. Confirm account, API access, and budget

For OpenAI, create an API project/key and confirm the project can access
`gpt-6-luna`. API usage is billed separately from a ChatGPT subscription.
Check the current pricing, rate limits, project budget, and data controls
before sending prompts or tool results.

- [OpenAI API quickstart and key setup](https://developers.openai.com/api/docs/quickstart)
- [Production best practices and key handling](https://developers.openai.com/api/docs/guides/production-best-practices)
- [API data controls](https://developers.openai.com/api/docs/guides/your-data)

Use an API key from a local secret manager or another approved secret
injection mechanism. Expose it to the process as `OPENAI_API_KEY`; do not
commit it, put it in source, or paste it into a tracked `.env` file. Avoid
persisting a personal key in a shared machine-level environment. Never include
the key in logs or evaluation results.

### 2. Add the SDK as an optional extra

When ready to implement the integration, add the official SDK as an optional
project dependency and refresh the lock file:

```powershell
uv add --optional openai openai
uv sync --extra dev --extra openai
```

This should create an `openai` optional extra in `pyproject.toml`; verify that
the generated dependency and lockfile changes are limited to that purpose.
The normal `uv sync --extra dev` path should continue to work without the SDK.
Use `AsyncOpenAI` in the adapter so network I/O does not block the harness's
async execution loop.

Select the exact model ID through configuration rather than hard-coding it in
multiple places. For the current Luna model, the value is `gpt-6-luna`.

### 3. Prove the credentials and model work independently

Before writing the adapter, make one small, direct Responses API request. This
separates account, key, network, and model-access problems from harness bugs:

```powershell
uv run python -c "from openai import OpenAI; r = OpenAI().responses.create(model='gpt-6-luna', input='Reply with exactly READY.'); print(r.output_text)"
```

The SDK reads `OPENAI_API_KEY` from the process environment. The expected
result is a short `READY` response. This call incurs provider usage. Do not
continue until access and billing are understood.

### 4. Implement the adapter boundary

Add a provider-specific module, for example
`src/intermediate_agentic_harness/openai_model.py`, with an async class such
as `OpenAIResponsesModel` that implements `Model.complete(messages,
available_tools)`. Its responsibilities should stay limited to translation
and provider I/O:

1. Translate every typed message to the Responses API input format:
   - text messages preserve their roles and content;
   - assistant tool-call messages become function-call input items;
   - tool results become function-call-output items with the original
     `tool_call_id`.
2. Translate each `ToolSpec` to a provider function definition using only its
   name, description, and JSON schema. The provider receives no Python
   callable. Check provider strict-schema requirements against the harness's
   supported schema subset; do not silently drop schema constraints.
3. Await the SDK request with the configured model ID and reasonable
   provider-side timeout/output-token limits. The harness's `ExecutionLimits`
   enforces its own deadline, steps, tool-call counts, and byte limits; it does
   not currently impose a provider token or monetary-cost budget.
4. Parse the response. Convert function-call items to `ToolCall` values,
   JSON-decode their arguments, preserve call IDs, and return a
   `ModelResponse` containing tool calls. Otherwise return the generated text
   as `content`. Reject malformed or ambiguous provider responses explicitly;
   never return an empty or success-shaped fallback.
5. Normalize finish reasons to `stop`, `tool_calls`, `length`,
   `content_filter`, or `other`. Map usage to `ModelUsage(input_tokens,
   output_tokens, total_tokens)` only when counts are available and valid.
   Attach the provider request ID when the SDK exposes it.
6. Map only known transient provider failures to `TransientOperationError`
   and known permanent failures to `PermanentOperationError`. Let cancellation
   propagate. Do not use a broad catch that converts programming or parsing
   bugs into retryable errors.

`ModelResponse` does not currently have a distinct refusal outcome. A provider
refusal returned as text will be treated as ordinary answer content by
`run_agent`; if the application needs refusal-specific policy or telemetry,
extend the response contract explicitly rather than inferring it from answer
wording.

The harness calls `complete` once per model turn and supplies the full typed
message history each time. The adapter must correctly serialize previous
assistant tool calls and matching tool results; it must not execute a
function-call request itself. The harness remains responsible for tool
authorization, approval, validation, execution, retries, and call limits.

For the first integration, expose only the existing read-only `search_notes`
tool. Do not enable provider-hosted web search, code execution, or other
provider tools: those are separate capabilities and do not pass through this
harness's local tool registry and authorization checks.

### 5. Add offline adapter tests before live tests

Add tests that run without credentials or network access. Mock the SDK's
async response boundary and verify:

- text messages and tool schemas are serialized correctly;
- multiple provider function calls become correctly correlated `ToolCall`s;
- matching tool results are included on the next model turn;
- invalid JSON, unknown fields, missing call IDs, and incomplete responses
  are surfaced explicitly;
- finish reason, usage, and request ID are mapped or omitted as appropriate;
- known transient failures are retryable, while permanent and unclassified
  failures are not;
- cancellation and the overall run deadline are respected.

Keep these tests in the normal test suite. Live tests should be separately
opted in (for example with an explicit `RUN_LIVE_LLM_TESTS=1` flag), require a
configured key, and never run automatically in CI or on a regular `pytest`
invocation.

### 6. Run a real harness request with a safe tool

After the adapter and offline tests exist, wire it into a small example. The
following shows the intended call shape; `OpenAIResponsesModel` is not
implemented in this branch yet:

```python
answer = await run_agent(
    "When is version 2.4 planned? Search the available notes.",
    model=OpenAIResponsesModel(model_id="gpt-6-luna"),
    available_tools=create_demo_tools(),
    principal=Principal("local-evaluation", frozenset({"notes:read"})),
    limits=ExecutionLimits(
        timeout_seconds=45,
        max_steps=3,
        max_tool_calls=2,
    ),
)
```

Start without session persistence or retrieval, use only non-sensitive
questions, and inspect the answer and tool-call events. Then test a request
that does not need the tool, a request that does, a denied tool call, and a
provider timeout. A model's decision to request a tool is not authorization;
the existing principal and policy checks must still decide whether the local
tool may run.

### 7. Evaluate the real model and control spend

The current golden set tests the fake adapter, not model quality. Add a
separate real-model evaluation set with representative requests and explicit
checks for:

- whether the correct tool is requested when needed;
- whether the final answer is supported by tool output;
- whether the model avoids unsupported claims when evidence is absent;
- whether unauthorized requests fail without executing a tool;
- latency, retries, token usage, incomplete/refusal outcomes, and failure
  behavior.

Real model results can vary. Record the exact model ID, date, prompt/config
version, case ID, outcome, usage, and request ID; avoid exact-string assertions
unless the task is intentionally deterministic. Review provider price/rate
limits and set provider-side token limits before running a batch. Harness byte
and step limits do not cap provider billing.

## Completion checklist

- [ ] Confirm the provider, exact model ID, endpoint support, API access, and
  billing.
- [ ] Store the API key outside the repository and expose it only to the
  process that runs the integration.
- [ ] Add the SDK as an optional extra; keep the no-provider install working.
- [ ] Implement the async adapter and validate all provider input/output
  conversions.
- [ ] Pass offline adapter and existing harness tests without network access.
- [ ] Pass a one-request API smoke test, then a read-only end-to-end harness
  test.
- [ ] Add application-specific, access-controlled evaluations and inspect
  usage, latency, and redacted events.

## Current answer about “GPT Luna 6.2”

The OpenAI catalog currently documents `gpt-6-luna` (GPT-6 Luna) and
`gpt-6.2-sol` (GPT-6.2 Sol) as different model IDs; it does not list a model
named “GPT Luna 6.2.” Confirm which one you mean before making a billable call.
This guide uses `gpt-6-luna` only as the example.
