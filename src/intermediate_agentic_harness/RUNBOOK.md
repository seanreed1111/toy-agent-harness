# Runbook: Using the Intermediate Agentic Harness

This guide covers setting up the Phase 6 branch, running its deterministic
demo and tests, implementing a model-provider adapter, and diagnosing common
contract failures.

## What this branch provides

The intermediate harness runs a bounded asynchronous agent loop with typed
messages, structured tool calls, authorization, retries, redacted lifecycle
events, optional session state, and optional retrieval. Phase 6 adds normalized
provider response metadata and an offline adapter/evaluation suite.

The included demo and Phase 6 test adapter are deterministic. Neither sends
requests to a model provider or needs credentials.
For the provider integration plan, model ID notes, and real-model test
sequence, see the [real LLM testing guide](REAL_LLM_TESTING_GUIDE.md).

## 1. Set up the project

Requirements:

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Git, if you are cloning the repository

This runbook assumes you have the `phase-06-provider-evaluation` branch checked
out. From the repository root, verify the branch and install the development
dependencies:

```powershell
git branch --show-current
uv sync --extra dev
```

The branch name should be `phase-06-provider-evaluation`. The project requires
Python 3.12 or newer and declares pytest as a development dependency. If `uv`
cannot find a suitable interpreter, select an already-installed Python 3.12+
interpreter explicitly:

```powershell
uv sync --python "C:\path\to\python.exe" --extra dev
```

Replace the example path with the installed interpreter's path. The core
package has no provider SDK or other runtime dependency.

## 2. Run the demo

From the repository root:

```powershell
uv run python -m intermediate_agentic_harness.demo
```

Expected output:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

The demo exercises the harness using a scripted `DemoModel` and the in-memory
`search_notes` tool. It makes no model-provider or network calls.

## 3. Run Phase 6 evaluations and tests

Run the offline provider contract and golden evaluation cases:

```powershell
uv run --extra dev python -m pytest tests/intermediate_agentic_harness/test_provider_evaluation.py -v
```

The cases in
[`../../tests/intermediate_agentic_harness/golden_evaluations.json`](../../tests/intermediate_agentic_harness/golden_evaluations.json)
check the built-in release-date and migration-guide questions. The adapter test
asserts expected tool choice, answer facts, normalized finish reasons, token
usage, provider request IDs, and retry behavior after a classified transient
failure.

Run the complete intermediate package suite:

```powershell
uv run --extra dev python -m pytest tests/intermediate_agentic_harness
```

Build both distributions:

```powershell
uv build
```

## 4. Implement a provider adapter

Implement the public `Model` protocol in
[`models.py`](models.py). Its asynchronous `complete` method receives typed
`Message` and `ToolSpec` sequences and must return a `ModelResponse`.

Return exactly one response form:

- `ModelResponse(content="...")` for a final answer; or
- `ModelResponse(tool_calls=(ToolCall(...), ...))` for one or more structured
  tool calls.

Map the provider's finish reason to one of `stop`, `tool_calls`, `length`,
`content_filter`, or `other`. If the provider reports token usage, construct a
`ModelUsage` with non-negative integer input and output token counts and a
`total_tokens` value equal to their sum. Set `provider_request_id` when the
provider supplies a non-empty request identifier. Omit metadata that is not
available.

The adapter should translate known temporary failures into
`TransientOperationError` and known permanent failures into
`PermanentOperationError`. The harness retries only classified transient
failures, subject to `RetryPolicy` and the run deadline. Unclassified
exceptions propagate without retry. Do not return provider SDK objects or
unvalidated tool-call payloads from `complete`.

To test an adapter in an application:

1. Provide representative `Message` and `ToolSpec` inputs.
2. Verify final answers and structured tool calls map correctly to
   `ModelResponse`.
3. Verify usage and finish metadata are normalized or omitted.
4. Verify provider errors map to the appropriate typed exceptions.
5. Run representative golden cases through `run_agent`, including tool
   authorization and failure/retry cases.

The Phase 6 offline adapter is a contract example, not a live vendor adapter.
The small golden set catches deterministic integration regressions; it does
not measure the quality of arbitrary language models. Evaluate each real
provider/model against representative, authorized application data.

## 5. Interpret model lifecycle events

Pass an asynchronous `event_handler` to `run_agent` to receive correlated
events. A successful `model.completed` event includes `finish_reason`,
`input_tokens`, `output_tokens`, `total_tokens`, and `provider_request_id`
when the adapter supplies those values. Failed-call events report outcome,
attempt count, duration, and exception class.

Events do not contain prompt text, tool arguments, tool results, answers, or
provider exception messages. Treat provider request IDs as operational
metadata and apply the application's own telemetry access and retention
policies.

## 6. Run against OpenAI (optional, billable)

See the Phase 07 section of the [README](README.md). Offline tests need no key;
live tests need `RUN_LIVE_LLM_TESTS=1` and `OPENAI_API_KEY`.

## Troubleshooting

- **`ModuleNotFoundError`:** Run commands from the repository root and confirm
  `uv sync --extra dev` completed successfully.
- **Wrong branch:** `git branch --show-current` should report
  `phase-07-openai-provider`.
- **Invalid model result:** Ensure `complete` returns a `ModelResponse` with
  either answer content or a non-empty tuple of structured `ToolCall` values.
- **Invalid finish reason:** Normalize the provider's value to one of the
  supported `ModelFinishReason` values.
- **Invalid token usage:** Supply non-negative integer input/output/total
  counts, with total equal to input plus output.
- **No retry after a provider error:** Only `TransientOperationError` is
  retried. Permanent and unclassified exceptions are not retried; check the
  adapter's error mapping and the caller's `RetryPolicy`.
- **Golden tests pass but a live model behaves poorly:** The offline cases
  validate the harness contract, not model quality. Add application-specific
  evaluations and run them against the real provider/model.
- **No real model response is available:** Install the extra
  (`uv sync --extra dev --extra openai`) and set `OPENAI_API_KEY`; the adapter
  is `openai_model.py`. Without the extra it raises an `ImportError` naming it.
- **401 (`AuthenticationError`):** The key is missing, wrong or revoked. The
  adapter maps it to a permanent error; fix the key, do not retry.
- **404 (model not found):** The project can't use `gpt-6-luna`. Stop and
  confirm access; do not silently switch models.
- **429 quota (`insufficient_quota`):** Permanent: the budget or credit is
  spent. Other 429s are transient and retried by the harness.
- **Timeouts:** Transient and retried, and each attempt may be billed. Check
  that `request_timeout_seconds x max_attempts` fits the run timeout.
- **`ProviderResponseError`:** The response was incomplete, failed, empty, or
  malformed (for example a raised `max_output_tokens` cap). Raise the cap or
  check the request ID in the events.

For phase deliverables, benefits, technical details, and limitations, see the
[README](README.md).
