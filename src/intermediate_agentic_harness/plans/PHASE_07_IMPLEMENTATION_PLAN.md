# Phase 07 Implementation Plan: OpenAI Responses Integration

> **Status:** Draft for user review; implementation has not started
>
> **Branch:** `phase-07-openai-provider`
>
> **Base:** `phase-06-provider-evaluation`
>
> **Goal:** Call one real OpenAI model through the existing harness contracts,
> with an optional SDK dependency, safe local tool execution, and opt-in live
> evaluation.

## 1. Context and motivation

Phase 06 established a provider-neutral `Model` protocol, normalized
`ModelResponse` metadata, offline fake-adapter tests, and a small deterministic
golden set. It intentionally did not include a live SDK or network request.
The [Real LLM Testing Guide](../REAL_LLM_TESTING_GUIDE.md) describes the gap.

Phase 07 will implement the first concrete adapter so a developer can verify
the whole path:

1. The harness sends typed messages and registered tool schemas to a provider.
2. The provider returns text or structured function-call requests.
3. The adapter converts provider output to `ModelResponse` and `ToolCall`.
4. The harness authorizes, validates, and executes only local registered tools.
5. The adapter sends matching tool results back to the provider.
6. Tests and redacted events record whether the real model completed the task.

This phase is a real integration milestone, not a claim of production
readiness or model quality.

## 2. Proposed scope and assumptions

### In scope

- One provider-specific adapter using the official OpenAI Python SDK and
  Responses API.
- A configurable model ID; `gpt-6-luna` is the proposed first test model.
- The package's existing typed message, tool, retry, deadline, usage, and
  event contracts.
- A dependency-injected async client boundary for deterministic unit tests.
- Safe end-to-end execution with the existing read-only `search_notes` tool.
- A manually enabled live API smoke test and a small live evaluation set.
- Documentation for setup, cost, credentials, data handling, and limitations.

### Out of scope

- A second provider, generic provider framework, or cloud-provider deployment.
- Provider-hosted tools such as web search, code execution, file search, or MCP.
- Production credential storage, multi-tenant key management, or billing
  enforcement.
- Streaming, images, audio, background jobs, or provider-managed conversation
  state.
- Replacing the existing agent loop or changing default core dependencies.
- Claiming reliability, privacy, safety, or answer quality beyond tested
  behavior.

### Assumptions for review

- OpenAI Responses API is the first provider because the preceding real-model
  setup guide uses it.
- The first end-to-end run uses the existing local, read-only notes tool and
  no session store or retriever.
- SDK dependency stays optional; importing the base package must not require
  `openai` to be installed.
- Live tests are skipped unless an explicit opt-in flag and API key are
  present. CI and the default test suite must never make billable requests.
- The implementation will re-check provider documentation and account access
  before using any model ID. The current catalog lists GPT-6 Luna as
  `gpt-6-luna` and GPT-6.2 Sol as `gpt-6.2-sol`; it does not list “GPT Luna
  6.2.”

## 3. Design decisions

### Provider boundary

Add a module such as `src/intermediate_agentic_harness/openai_model.py`
containing `OpenAIResponsesModel`, implementing the existing asynchronous
`Model.complete(messages, available_tools) -> ModelResponse` protocol.
Use `AsyncOpenAI`, not a synchronous SDK call inside the event loop. Inject the
client where practical so tests can substitute a fake without networking.

Do not import/re-export the provider adapter from the package's top-level
`__init__.py`. Users of the core package and scripted demo must continue to
work when the optional SDK is absent. Importing the adapter module may give a
clear installation error if its optional dependency is missing.

### Message and tool translation

- Preserve conversation order and role/content for text messages. Translate
  system instructions using the Responses API's documented input/instructions
  format.
- Translate `AssistantToolCallMessage` to function-call input items, retaining
  each call ID, tool name, and JSON arguments.
- Translate `ToolResultMessage` to a function-call-output item using its
  matching `tool_call_id`.
- Translate `ToolSpec` name, description, and schema to provider function
  definitions. Never send local Python executors to the provider.
- Parse each provider function-call argument string as JSON and require an
  object. Construct `ToolCall` values so the harness's existing schema,
  registry, authorization, approval, and call-limit checks remain active.
- Preserve multiple calls and their IDs. Reject unknown tool names or
  malformed responses through the existing harness/provider error boundary;
  never return success-shaped fallback content.

The initial adapter should support the tool schema subset already defined in
`models.py`. Determine whether each schema is compatible with the provider's
strict mode. Either use strict mode only for compatible schemas or reject
unsupported definitions with a clear error; do not silently weaken or rewrite
validation constraints.

### Response metadata and errors

- Return provider text as `ModelResponse.content`, or structured calls as
  `ModelResponse.tool_calls`, but never both.
- Map available input/output/total usage to `ModelUsage` after validating
  integer counts and totals.
- Normalize finish reasons to the values supported by `ModelResponse`.
- Include the provider request ID when the SDK exposes it; do not confuse a
  response object ID with a request ID.
- Map only documented, known temporary provider failures to
  `TransientOperationError` and known permanent failures to
  `PermanentOperationError`. Let unknown exceptions propagate unchanged.
- Preserve `asyncio.CancelledError`. Configure provider-side request timeout
  consistently with the harness's overall execution deadline.
- Avoid retries for malformed output, invalid schema, credentials, or
  programming errors. A retry after an ambiguous network failure may cause an
  additional provider charge; document this behavior.

`ModelResponse` has no distinct refusal result. The first implementation
should preserve any provider refusal text as response content and document
that it is not separately flagged in `run_agent` outcomes. Adding a dedicated
refusal contract is not part of this phase unless the user requests it during
plan review.

## 4. Planned implementation steps

### Step 1: Verify integration prerequisites

1. Re-check the current OpenAI model catalog, Responses API, function-calling
   schema requirements, error classes, data controls, and prices.
2. Confirm the user's API project has access to the selected exact model ID.
3. Keep the provider key in an environment/secret manager; never write it to
   source, test fixtures, shell output, or Git.
4. Confirm the base Phase 6 test suite and demo pass before changes.

**Exit:** The concrete model ID, API, SDK version, and first safe test prompt
are recorded in implementation notes or test configuration; no credential is
present in the repository.

### Step 2: Add the optional SDK dependency

1. Add a pinned, reviewed `openai` SDK version as an optional extra in
   `pyproject.toml`.
2. Update `uv.lock`.
3. Verify both installation paths:
   - core/development setup without the provider extra;
   - explicit setup with the provider extra.
4. Keep credentials outside dependency files and lockfiles.

**Exit:** Installing and importing the core package does not require the SDK;
the provider adapter can be imported when the extra is installed.

### Step 3: Implement typed request conversion

1. Add `OpenAIResponsesModel` with an explicit `model_id` and injectable async
   SDK client.
2. Convert every supported typed message into the documented Responses API
   representation while preserving role, order, call IDs, and tool outputs.
3. Convert the available `ToolSpec` values to provider function schemas.
4. Reject unsupported schema keywords and incompatible strict schemas before
   sending a request.
5. Bound provider-side output tokens and request duration in adapter
   configuration. Do not imply that `ExecutionLimits` bounds API token cost:
   it currently bounds time, steps, calls, and bytes.

**Exit:** Focused unit tests verify exact request payloads for all message
variants, zero tools, one tool, multiple tools, and a completed tool-result
turn. Invalid schema conversion fails before provider I/O.

### Step 4: Implement response and failure conversion

1. Parse final text and one or more function-call items.
2. JSON-decode arguments, require object values, and preserve provider call
   IDs exactly.
3. Convert usage, finish reason, and request ID to normalized response
   metadata when present.
4. Make refusal/incomplete/empty/ambiguous responses explicit; never fabricate
   a normal answer when the provider did not return one.
5. Translate only known transient and permanent provider exceptions to the
   existing typed operation errors.
6. Verify cancellation remains cooperative and the request fits within
   `run_agent`'s execution deadline.

**Exit:** Unit tests cover text, tool calls, multiple calls, malformed JSON,
missing IDs, invalid/unsupported finish state, optional usage, request IDs,
transient errors, permanent errors, unclassified exceptions, and cancellation.

### Step 5: Add an offline harness example and contract tests

1. Add a small example that instantiates the adapter and calls `run_agent`
   with `create_demo_tools()` and a principal granted only `notes:read`.
2. Keep the example isolated from the default demo so the default run does not
   import the optional SDK or make network requests.
3. Add mocked-client tests that verify the full two-turn function-calling
   cycle: provider tool request, harness-side local tool execution, matching
   result, and provider final response.
4. Add a test proving an unauthorized provider-requested tool does not run.
5. Retain all existing phase tests unchanged unless an introduced API change
   requires a clearly documented breaking change and prior user approval.

**Exit:** Core tests run without credentials or network. A mocked end-to-end
test proves the real adapter's translation path without billing.

### Step 6: Add opt-in live smoke and evaluation tests

1. Add a separate live-test marker or explicit environment flag, such as
   `RUN_LIVE_LLM_TESTS=1`. Do not run these tests by default or in CI.
2. Skip with a clear reason if opt-in is absent; fail clearly if opted in but
   the API key/model configuration is missing.
3. First send a minimal text-only request to confirm connectivity and model
   access.
4. Then run one simple question through `run_agent` using only the
   read-only `search_notes` tool.
5. Add a small live evaluation set for tool choice, grounded answer content,
   no-evidence behavior, denial, transient failure, and latency/token
   reporting. Avoid brittle exact-text expectations for nondeterministic
   output.
6. Record model ID, case ID, outcome, latency, usage, and request ID. Redact
   prompts, tool data, answers, and secrets from telemetry.

**Exit:** The live suite performs no API calls unless explicitly enabled;
the opted-in smoke test and one end-to-end read-only tool run pass with the
configured real model.

### Step 7: Update docs and verify the full phase

Update the package README, runbook, real-LLM testing guide, and roadmap with
the adapter's actual installation/run instructions, tested model ID, known
limitations, and Phase 07 exit status.

Run:

```powershell
uv run --extra dev python -m pytest tests\intermediate_agentic_harness
uv run --extra dev --extra openai python -m pytest tests\intermediate_agentic_harness
uv run python -m intermediate_agentic_harness.demo
uv build
git diff --check
```

Run live tests separately and only after explicit configuration/approval.

**Exit:** Both dependency paths, default tests, demo, package build, and diff
checks pass. Live tests are individually recorded and billable usage is
reviewed.

## 5. Proposed files

| File | Planned change |
| --- | --- |
| `pyproject.toml`, `uv.lock` | Add the provider SDK as a pinned optional extra |
| `src/intermediate_agentic_harness/openai_model.py` | Implement async Responses adapter and translation/error mapping |
| `src/intermediate_agentic_harness/openai_demo.py` | Add an explicitly invoked real-provider example; never make it the default demo |
| `tests/intermediate_agentic_harness/test_openai_model.py` | Offline request/response, validation, error, and cancellation tests |
| `tests/intermediate_agentic_harness/test_openai_live.py` | Opt-in live smoke/evaluation tests |
| `tests/intermediate_agentic_harness/openai_evaluations.json` | Small, non-sensitive real-model evaluation cases |
| `src/intermediate_agentic_harness/README.md` | Explain benefits, setup, usage, cost, and limitations |
| `src/intermediate_agentic_harness/RUNBOOK.md` | Add provider-specific setup and troubleshooting |
| `src/intermediate_agentic_harness/REAL_LLM_TESTING_GUIDE.md` | Replace plan-only steps with implemented behavior |
| `src/intermediate_agentic_harness/projected_changes.md` | Record Phase 07 result and exit condition |

This is a proposal; revise filenames if repository structure suggests a better
fit during implementation.

## 6. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Provider payload/API changes | Pin SDK, isolate translation, test exact conversions, link current provider docs |
| Tool-call schema mismatch | Test schema conversion; reject unsupported schemas before network calls; retain local validation |
| Prompt/tool data disclosure | Start with non-sensitive local notes; review provider data controls; keep telemetry redacted |
| Unexpected cost or retries | Keep tests opt-in, set provider-side token limits, use small evaluations, document retry charges |
| Model nondeterminism | Assert properties and evidence rather than exact prose; record model/config for each run |
| Unauthorized tool action | Expose only registered tools; keep authorization and approval in the harness; test denial before execution |
| Optional dependency breaks core import | Keep provider module out of top-level imports; test install/use both with and without the extra |
| Provider refusal looks like an ordinary answer | Document current contract limitation; add a distinct refusal result only with explicit scope approval |

## 7. User review checklist

- [ ] Confirm OpenAI Responses API is the intended first provider.
- [ ] Confirm `gpt-6-luna` is the intended initial model, or specify another
  exact provider and model ID.
- [ ] Confirm the first live run should use only the existing read-only
  `search_notes` tool.
- [ ] Confirm live tests must remain opt-in and excluded from CI/default tests.
- [ ] Review whether provider refusal needs a distinct typed result in Phase 07
  or can remain a documented limitation.
- [ ] Approve the scope before implementation begins.

## References

- [OpenAI model catalog](https://developers.openai.com/api/docs/models)
- [GPT-6 Luna model details](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [GPT-6.2 Sol model details](https://developers.openai.com/api/docs/models/gpt-6.2-sol)
- [OpenAI function-calling guide](https://developers.openai.com/api/docs/guides/function-calling)
- [OpenAI Python quickstart](https://developers.openai.com/api/docs/quickstart)
- [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data)
