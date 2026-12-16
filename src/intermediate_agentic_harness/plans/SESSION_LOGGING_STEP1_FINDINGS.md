# Session logging, step 1 findings (spike)

Date: 2026-12-15. Plan: `SESSION_LOGGING_STRUCTLOG_PLAN.md` §6.1.
Environment: Python 3.14.8 (the project venv's interpreter), `openai` 3.70.0,
`httpx2` 2.18.1, `httpcore2` 2.18.1, `structlog` 26.1.0 (installed only in a
scratch venv; the project was not changed).
Method: throwaway scripts against `openai.AsyncOpenAI` with an
`httpx2.MockTransport` (no network, nothing billed). **No real API call was
made**: there is no `.env` and no `OPENAI_API_KEY` in this environment. Real
responses may carry headers or fields the mock did not, so the live run in
step 6 re-checks items marked "re-verify live".

## Answers to the three questions

### 1. What do the SDK and transport loggers emit?

Much less than the plan assumed, and the logger names were wrong.

- The SDK now uses **`httpx2` / `httpcore2`**, not `httpx` / `httpcore`.
  Loggers: `openai` (and children such as `openai._base_client`), `httpx2`,
  `httpcore2.connection`, `httpcore2.http11`, `httpcore2.http2`,
  `httpcore2.proxy`, `httpcore2.socks`.
- At `DEBUG`, one successful call produced exactly five records:
  `Building HTTP request: method=POST retries_taken=0`,
  `Sending HTTP Request: POST`,
  `HTTP Request: POST https://api.openai.com/v1/responses "HTTP/1.1 200 OK"`
  (from `httpx2`, INFO), `HTTP Response: POST 200`, `request_id: req_abc`.
  Retry decisions appear as `Retrying request in %f seconds` (INFO) and
  `... retries left` (DEBUG), but the harness sets `max_retries=0`, so the SDK
  never retries.
- By deliberate SDK design (comments in `_base_client.py`) the logs contain
  **no request body, no prompt text, no headers and no key**. The test
  confirmed neither the fake key nor the prompt text appears in any record.
- **Response headers (rate limits, `openai-processing-ms`, `retry-after`) are
  not logged by the SDK.** The plan's option A therefore yields only status,
  URL and request id.
- `httpcore2` trace records are not emitted unless a `trace` extension is
  supplied, so the connection-level loggers add nothing useful.

### 2. Does `model_dump(mode="json")` capture the whole response?

Yes. `response.model_dump(mode="json")` is JSON-safe (`allow_nan=False`
passes), round-trips through `Response.model_validate` unchanged, and includes
the reasoning item (`id`, `summary[].text`, `encrypted_content`, `status`),
the full usage (`output_tokens_details.reasoning_tokens`,
`input_tokens_details.cached_tokens`, `cache_write_tokens`), `status`, `model`,
`error` and about 40 top-level keys, most of them `null`. `_request_id` is not
in the dump; it is a private attribute, so it must be read separately (as the
adapter already does). Reasoning text is only present as the summary the
provider returns; the harness never requests encrypted content (`store=False`).

### 3. Does a `ContextVar` reach the adapter and the SDK's logging?

Yes. A value set before `asyncio.timeout(...)` was visible inside every SDK log
record emitted during the awaited call. Two concurrent tasks under
`asyncio.gather` each saw only their own value (5 records each, none crossed).
So the ambient-session design (L3) and a stdlib bridge both work.

## Extra facts needed for step 5

- **Raw headers are available two ways.**
  (a) `client.responses.with_raw_response.create(...)` returns an object with
  `.headers`, `.status_code` and `.parse()`; the parsed `Response` still has
  `_request_id`. It changes the call shape, so the `ResponsesClient` protocol
  and the fakes in `openai_fakes.py` would change.
  (b) An `httpx2.AsyncClient(event_hooks={"response": [hook]})` passed as
  `http_client=` sees every response's status, URL and **all** headers
  (including `x-request-id`, `openai-processing-ms`, rate-limit and
  `retry-after`). The hook runs inline in the caller's context, so it can write
  to the session log directly. The request headers visible to a hook include
  `Authorization`, so the hook must log response headers only.
- **SDK errors expose what `provider.error` needs:** `status_code`, `code`,
  `request_id`, `body` (parsed error object) and `response.headers`
  (`retry-after`). A timeout (`APITimeoutError`) has none of them, which is
  fine; fields are simply absent (contract rule: absent means not applicable).
- The adapter builds its own client in `_default_client` (`openai_model.py`), so
  option (b) can be added there without touching the protocol; an injected fake
  client simply has no hook, which is correct for offline tests.

## Decisions this changes in the plan

| Plan item | Change |
| --- | --- |
| §6.5 loggers | Bridge `openai`, `httpx2`, `httpcore2` (not `httpx`, `httpcore`) |
| §6.5 HTTP detail | Option A alone is not enough for headers. **Use the `httpx2` response event hook in `_default_client`** (b above) for response headers; keep the bridge for the retry and status lines. `with_raw_response` (B) is not needed |
| L5 redaction | SDK logs are clean today, so the stdlib bridge is low risk; the scrubber stays as defence in depth against SDK changes |
| Event catalog | Add `provider.http_response` (status, URL without query, response headers, request id, latency); `stdlib.log` stays for the bridge |
| `model_dump` | Store as `raw`; drop nothing, accept the null-heavy keys (verbatim rule) |

## Re-verify live (step 6)

- A real response's headers pass through the event hook (names and casing).
- A real 429 and a real timeout give the error fields noted above.
- The reasoning item and `reasoning_tokens` from the real model match the
  `.live-results` figures.
