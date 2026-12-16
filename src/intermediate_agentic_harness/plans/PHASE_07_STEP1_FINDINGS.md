# Phase 07 Step 1: SDK and API findings

Checked 2026-12-15 against `openai==3.70.0` (latest on PyPI that day), Python
3.14.8, by importing the SDK in a scratch venv and reading its types and
source. No account or network call was used.

## Verified from the SDK

| Checklist item | Finding | Effect on §4–6 |
| --- | --- | --- |
| `AsyncOpenAI` defaults, overridable | Default `max_retries=2`, `timeout=Timeout(connect=5.0, read=600, write=600, pool=600)`. Both are constructor arguments; `max_retries=0, timeout=12.5` took effect. | None. D2 holds; the adapter must pass `max_retries=0` explicitly. |
| `store` | `responses.create(store=...)` is accepted (default is the `Omit` sentinel, so the server default applies). | None. D8 sends `store=False` on every request. |
| Developer vs system role | `EasyInputMessageParam.role` accepts `user`, `assistant`, `system`, `developer`. | None. §4 `developer` mapping is valid. |
| `function_call` item fields | `call_id`, `name`, `arguments`, `type` are required; `id` is optional. | None. Confirms `call_id` is the key and that omitting `id` is schema-valid. Whether the server accepts a replay without `id` with `store=False` is a live check (below). |
| `status` values | `completed`, `failed`, `in_progress`, `cancelled`, `queued`, `incomplete`. | R1/R2 cover `incomplete`, `failed`, `cancelled`. **`in_progress` and `queued` are not covered by any row.** Proposed: treat any status other than `completed` as `ProviderResponseError`. Update R1/R2 at Step 4. |
| `incomplete_details.reason` | `max_output_tokens`, `max_messages`, `content_filter`, `steered`, `reasoning_deadline_exceeded`. | None. R1 raises for any reason. |
| Exception classes | All of `APITimeoutError`, `APIConnectionError`, `InternalServerError`, `RateLimitError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `BadRequestError`, `UnprocessableEntityError`, `ConflictError` exist. `APITimeoutError` subclasses `APIConnectionError`. The status errors subclass `APIStatusError`. `APIError` has an optional string `.code`. | None. |
| `_request_id` | Set as a private attribute on returned models by `add_request_id` (`_models.py`); may be `None`. | None. `getattr(..., None)` plus non-empty-string check is right. |
| Sampling parameters exist | `temperature` and `top_p` are accepted parameters on `create`. | None. §4 already never sends them. |
| Phase 06 baseline | `uv run --extra dev pytest -q`: 118 passed. Demo runs. | None. |

## Not verifiable offline

These depend on server behaviour that the SDK does not define. The plan's
current assumptions stay in force and each is confirmed at Step 6 (the live
smoke test), after the Step 5 cost checkpoint.

- Whether `gpt-6-luna` is accessible to the project (D1: stop and ask if not).
- Whether a replayed `function_call` without `id` is accepted with `store=False`.
- Whether reasoning models need reasoning items replayed between tool turns
  (decides whether the D6 fallback is needed).
- Which sampling parameters reasoning models reject (moot while none are sent).
- The strict-mode keyword list used by `is_strict_compatible`. Until
  confirmed, keep the check conservative: only `type`, `properties`,
  `required`, `additionalProperties`, `items`, `description`, `enum`.
- The `RateLimitError` quota `code` value (`insufficient_quota` assumed) and
  what a 409 means for Responses (the `ConflictError` row stays open; treat
  as permanent until observed).

## Confirmed live (Step 6, 2026-12-16, `openai` 3.70.0, `gpt-6-luna`)

- The project can use `gpt-6-luna` (L0 smoke test passed; request ID present).
- Replaying a `function_call` without `id` under `store=False`, with no
  reasoning items replayed, works: the two-turn cycle completed in L1, L2 and
  L4. **The D6 fallback is not needed.**
- The demo `search_notes` schema was accepted with `strict: true`.
- `model_attempts` in the results file is the sum of attempts over turns, so
  2 means a two-turn tool cycle with no retry; no live retry occurred.
- Not triggered live, so still assumed: `insufficient_quota` code, the 409
  meaning, which sampling parameters reasoning models reject (none are sent).
- Eval check change: L1 requires the answer to contain the date, but the model
  writes it in prose ("September 10, 2026"), not as `2026-09-10`. The check
  now accepts `2026-09-10`, `September 10, 2026` or `10 September 2026`.
  Everything else in §8.1 is unchanged.
- Cost: the six cases at `LIVE_EVAL_REPEATS=1` used about 1.1k input and 183
  output tokens (26 reasoning). `max_output_tokens=16384` and
  `request_timeout_seconds=60` were left unchanged: the largest answer was
  61 output tokens and the slowest case took 2.4 s.
