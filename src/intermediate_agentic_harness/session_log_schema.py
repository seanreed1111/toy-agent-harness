"""The session log contract: typed event models, the line envelope, a validator.

See ``plans/SESSION_LOGGING_STRUCTLOG_PLAN.md`` section 4a. One frozen pydantic
model per event; call sites build a model and hand it to
``session_log.log_event``. The writer adds the envelope (timestamp, seq,
elapsed_ms, level, run_id, session_id) so a call site cannot get it wrong.

Rules the models implement:

* A field that does not apply to an event is **absent** from the line. A field
  that applies but is unknown is written as ``null``. Models therefore dump with
  ``exclude_unset=True``: required fields are always set, optional fields appear
  only when the call site passed them (``None`` included).
* Units are in field names (``*_ms``, ``*_bytes``). Text is stored verbatim.
* ``extra="forbid"``: a misspelled field fails at the call site (and in the
  validator) instead of silently becoming a new field.

``python -m intermediate_agentic_harness.session_log_schema --write`` regenerates
``session_log.schema.json``; a test fails when the committed file is stale.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

SCHEMA_VERSION = 1
SCHEMA_PATH = Path(__file__).with_name("session_log.schema.json")

Level = Literal["debug", "info", "warning", "error"]
Outcome = Literal[
    "success",
    "failure",
    "cancelled",
    "timeout",
    "limit_exceeded",
    "interrupted",
]

Milliseconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
JsonObject = dict[str, Any]

# Keys the writer owns. Event models must not declare these.
ENVELOPE_KEYS = frozenset(
    {"timestamp", "seq", "elapsed_ms", "level", "run_id", "session_id"}
)


class Envelope(BaseModel):
    """Fields on every line, added by the writer."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$",
        description="UTC, ISO-8601, microseconds, ends in Z.",
    )
    seq: int = Field(ge=1, description="Starts at 1; a gap means a lost line.")
    elapsed_ms: Milliseconds
    level: Level
    run_id: str = Field(min_length=1)
    session_id: str | None = Field(
        default=None, description="Conversation id; absent when the run has none."
    )


class ErrorInfo(BaseModel):
    """The one shape an error has wherever it appears in the log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    module: str | None = None
    message: str
    retryable: bool = False
    transient: bool = False
    cause: "ErrorInfo | None" = None
    traceback: list[JsonObject] | None = None
    status_code: int | None = None
    code: str | None = None
    request_id: str | None = None
    body: Any = None


class SourceInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    score: float
    excerpt: str
    excerpt_bytes: Count


class TokenTotals(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: Count
    output: Count
    total: Count
    reasoning: Count | None = None


class LogEvent(BaseModel):
    """Base of every event model. Subclasses declare ``event`` and their fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: ClassVar[Level] = "info"

    def model_post_init(self, context: Any, /) -> None:
        # The discriminator has a default, so mark it as set to keep it in the
        # exclude_unset dump.
        self.__pydantic_fields_set__.add("event")


# --- Session --------------------------------------------------------------


class SessionStarted(LogEvent):
    event: Literal["session.started"] = "session.started"
    schema_version: int = SCHEMA_VERSION
    entry: Literal["run_agent", "execute_tool"]
    user_request: str | None = None
    user_request_bytes: Count | None = None
    call: JsonObject | None = None
    principal_id: str
    capabilities: list[str]
    limits: JsonObject
    retry_policy: JsonObject
    settings: JsonObject | None = None
    model: JsonObject | None = None
    model_id: str | None = Field(
        description="The model under test, e.g. gpt-6-luna; null if the model has none."
    )
    reasoning_effort: str | None = Field(
        description="Effort the adapter requests; null means none sent (provider default)."
    )
    harness_git_sha: str | None = Field(
        description="Short git SHA of the harness code; null when unknown."
    )
    harness_git_dirty: bool | None = Field(
        description="True when harness code differs from that commit; null when unknown."
    )
    harness_version: str | None = Field(
        description="Installed package version; null when not installed."
    )
    tools: list[JsonObject]
    system_prompt: str | None = None
    has_retriever: bool
    has_session_store: bool
    has_approval_handler: bool
    has_idempotency_key: bool
    environment: JsonObject

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self.__pydantic_fields_set__.add("schema_version")


class SessionFinished(LogEvent):
    event: Literal["session.finished"] = "session.finished"
    outcome: Outcome
    answer: str | None = None
    answer_bytes: Count | None = None
    error: ErrorInfo | None = None
    steps: Count
    tool_calls: Count
    model_attempts: Count
    tokens: TokenTotals | None = None
    duration_ms: Milliseconds
    dropped_events: Count
    log_file: str


class HarnessEventMirror(LogEvent):
    """One public ``HarnessEvent``, mirrored unchanged."""

    event: Literal["harness.event"] = "harness.event"
    event_type: str
    occurred_at: str
    step: Count | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    duration_ms: Milliseconds | None = None
    input_bytes: Count | None = None
    output_bytes: Count | None = None
    attempts: int | None = None
    outcome: Literal["allowed", "denied", "success", "failure", "cancelled"] | None = (
        None
    )
    error_type: str | None = None
    finish_reason: str | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None
    provider_request_id: str | None = None


# --- Context ----------------------------------------------------------------


class ContextHistoryLoaded(LogEvent):
    event: Literal["context.history_loaded"] = "context.history_loaded"
    turn_count: Count
    turns: list[Any]
    bytes: Count
    principal_id: str | None = None
    duration_ms: Milliseconds | None = None


class ContextRetrieval(LogEvent):
    event: Literal["context.retrieval"] = "context.retrieval"
    query: str
    limit: Count
    sources: list[SourceInfo]
    context_bytes: Count | None = None
    duration_ms: Milliseconds | None = None


class ContextTrimmed(LogEvent):
    event: Literal["context.trimmed"] = "context.trimmed"
    step: Count | None = None
    dropped_turn: Any
    bytes_before: Count
    limit_bytes: Count
    remaining_turns: Count


class ContextAssembled(LogEvent):
    level = "debug"
    event: Literal["context.assembled"] = "context.assembled"
    step: Count | None = None
    messages: list[Any]
    tools: list[Any]
    context_bytes: Count
    limit_bytes: Count


# --- Model and provider -------------------------------------------------------


class ModelRequested(LogEvent):
    level = "debug"
    event: Literal["model.request"] = "model.request"
    step: Count | None = None
    attempt: int = Field(ge=1)
    messages: list[Any]
    tools: list[Any]
    input_bytes: Count


class ModelResponded(LogEvent):
    event: Literal["model.response"] = "model.response"
    step: Count | None = None
    attempt: int = Field(ge=1)
    content: str | None = None
    tool_calls: list[JsonObject] | None = None
    finish_reason: str
    usage: JsonObject | None
    provider_request_id: str | None = None
    response_bytes: Count
    duration_ms: Milliseconds


class ModelError(LogEvent):
    level = "warning"
    event: Literal["model.error"] = "model.error"
    step: Count | None = None
    attempt: int = Field(ge=1)
    error: ErrorInfo
    duration_ms: Milliseconds


class ProviderRequest(LogEvent):
    level = "debug"
    event: Literal["provider.request"] = "provider.request"
    step: Count | None = None
    attempt: int | None = Field(default=None, ge=1)
    request: JsonObject


class ProviderResponse(LogEvent):
    level = "debug"
    event: Literal["provider.response"] = "provider.response"
    step: Count | None = None
    attempt: int | None = Field(default=None, ge=1)
    raw: JsonObject
    provider_request_id: str | None = None
    duration_ms: Milliseconds


class ProviderError(LogEvent):
    level = "warning"
    event: Literal["provider.error"] = "provider.error"
    step: Count | None = None
    attempt: int | None = Field(default=None, ge=1)
    error: ErrorInfo
    duration_ms: Milliseconds | None = None


class ProviderHttpResponse(LogEvent):
    level = "debug"
    event: Literal["provider.http_response"] = "provider.http_response"
    step: Count | None = None
    attempt: int | None = Field(default=None, ge=1)
    method: str
    url: str
    status_code: int
    headers: dict[str, str]
    request_id: str | None = None
    duration_ms: Milliseconds | None = None


class StdlibLog(LogEvent):
    level = "debug"
    event: Literal["stdlib.log"] = "stdlib.log"
    logger: str
    log_level: str
    message: str


# --- Reliability --------------------------------------------------------------


class RetryAttemptFailed(LogEvent):
    level = "warning"
    event: Literal["retry.attempt_failed"] = "retry.attempt_failed"
    operation: str
    attempt: int = Field(ge=1)
    max_attempts: int = Field(ge=1)
    error: ErrorInfo


class RetrySleeping(LogEvent):
    level = "warning"
    event: Literal["retry.sleeping"] = "retry.sleeping"
    operation: str
    attempt: int = Field(ge=1, description="The attempt that just failed.")
    delay_seconds: Seconds


class RetryExhausted(LogEvent):
    level = "error"
    event: Literal["retry.exhausted"] = "retry.exhausted"
    operation: str
    attempts: int = Field(ge=1)
    error: ErrorInfo


class RetrySkipped(LogEvent):
    event: Literal["retry.skipped"] = "retry.skipped"
    operation: str
    reason: str


# --- Policy and tools -----------------------------------------------------------


class ToolRequested(LogEvent):
    event: Literal["tool.requested"] = "tool.requested"
    step: Count | None = None
    call_id: str
    name: str
    arguments: JsonObject
    arguments_bytes: Count


class ToolValidated(LogEvent):
    level = "debug"
    event: Literal["tool.validated"] = "tool.validated"
    step: Count | None = None
    call_id: str
    name: str
    valid: bool
    error: ErrorInfo | None = None


class PolicyChecked(LogEvent):
    event: Literal["policy.checked"] = "policy.checked"
    step: Count | None = None
    call_id: str
    name: str
    principal_id: str
    capabilities: list[str]
    required_capabilities: list[str]
    missing_capabilities: list[str]
    requires_approval: bool
    decision: Literal["allowed", "denied"]
    reason: str | None = None


class ApprovalRequested(LogEvent):
    event: Literal["approval.requested"] = "approval.requested"
    step: Count | None = None
    call_id: str
    name: str
    arguments: JsonObject


class ApprovalDecided(LogEvent):
    event: Literal["approval.decided"] = "approval.decided"
    step: Count | None = None
    call_id: str
    name: str
    approved: bool
    duration_ms: Milliseconds | None = None


class ToolAttemptStarted(LogEvent):
    level = "debug"
    event: Literal["tool.attempt_started"] = "tool.attempt_started"
    step: Count | None = None
    call_id: str
    name: str
    attempt: int = Field(ge=1)
    idempotency_key_hash: str | None = None


class ToolAttemptFinished(LogEvent):
    level = "debug"
    event: Literal["tool.attempt_finished"] = "tool.attempt_finished"
    step: Count | None = None
    call_id: str
    name: str
    attempt: int = Field(ge=1)
    succeeded: bool
    duration_ms: Milliseconds


class ToolResult(LogEvent):
    event: Literal["tool.result"] = "tool.result"
    step: Count | None = None
    call_id: str
    name: str
    result: str
    output_bytes: Count
    attempts: int = Field(ge=1)
    duration_ms: Milliseconds


class ToolError(LogEvent):
    level = "error"
    event: Literal["tool.error"] = "tool.error"
    step: Count | None = None
    call_id: str
    name: str
    error: ErrorInfo
    attempts: int | None = Field(default=None, ge=1)
    duration_ms: Milliseconds | None = None


# --- State, limits, termination ---------------------------------------------------


class SessionStoreLoaded(LogEvent):
    event: Literal["session_store.loaded"] = "session_store.loaded"
    principal_id: str
    turn_count: Count
    bytes: Count
    duration_ms: Milliseconds | None = None


class SessionStoreSaved(LogEvent):
    event: Literal["session_store.saved"] = "session_store.saved"
    principal_id: str
    turn_count: Count
    bytes: Count
    duration_ms: Milliseconds | None = None


class LimitExceeded(LogEvent):
    level = "warning"
    event: Literal["limit.exceeded"] = "limit.exceeded"
    step: Count | None = None
    limit: str
    observed: float | None = None
    configured: float | None = None
    message: str


class RunTimeout(LogEvent):
    level = "warning"
    event: Literal["run.timeout"] = "run.timeout"
    configured_seconds: Seconds
    in_flight: str | None = None


class RunCancelled(LogEvent):
    level = "warning"
    event: Literal["run.cancelled"] = "run.cancelled"
    in_flight: str | None = None


# --- Retention ----------------------------------------------------------------------


class RetentionPruned(LogEvent):
    event: Literal["retention.pruned"] = "retention.pruned"
    retention_days: int = Field(ge=1)
    cutoff: str
    deleted: list[str]
    bytes_freed: Count


class RetentionSkipped(LogEvent):
    level = "warning"
    event: Literal["retention.skipped"] = "retention.skipped"
    file: str
    error: ErrorInfo


SessionLogEvent = Annotated[
    SessionStarted
    | SessionFinished
    | HarnessEventMirror
    | ContextHistoryLoaded
    | ContextRetrieval
    | ContextTrimmed
    | ContextAssembled
    | ModelRequested
    | ModelResponded
    | ModelError
    | ProviderRequest
    | ProviderResponse
    | ProviderError
    | ProviderHttpResponse
    | StdlibLog
    | RetryAttemptFailed
    | RetrySleeping
    | RetryExhausted
    | RetrySkipped
    | ToolRequested
    | ToolValidated
    | PolicyChecked
    | ApprovalRequested
    | ApprovalDecided
    | ToolAttemptStarted
    | ToolAttemptFinished
    | ToolResult
    | ToolError
    | SessionStoreLoaded
    | SessionStoreSaved
    | LimitExceeded
    | RunTimeout
    | RunCancelled
    | RetentionPruned
    | RetentionSkipped,
    Field(discriminator="event"),
]

EVENT_ADAPTER: TypeAdapter[SessionLogEvent] = TypeAdapter(SessionLogEvent)
EVENT_MODELS: dict[str, type[LogEvent]] = {
    cls.model_fields["event"].default: cls for cls in LogEvent.__subclasses__()
}
EVENT_NAMES = frozenset(EVENT_MODELS)

ErrorInfo.model_rebuild()


# --- JSON Schema ----------------------------------------------------------------------


def build_json_schema() -> dict[str, Any]:
    """The committed schema: the envelope plus the union of event models."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Session log line",
        "description": (
            "One JSON object per line: the envelope fields plus exactly one "
            "event model (discriminated by 'event')."
        ),
        "schema_version": SCHEMA_VERSION,
        "envelope": Envelope.model_json_schema(),
        "events": EVENT_ADAPTER.json_schema(),
    }


def render_json_schema() -> str:
    return json.dumps(build_json_schema(), indent=2, sort_keys=True) + "\n"


# --- Validator ---------------------------------------------------------------------------


def validate_session_file(path: Path, *, secrets: tuple[str, ...] = ()) -> list[str]:
    """Check a log file against the contract; return problems (empty = valid)."""
    problems: list[str] = []
    raw = path.read_bytes().decode("utf-8", errors="replace")
    if raw and not raw.endswith("\n"):
        problems.append("file does not end with a newline (truncated last line)")
    lines = [line for line in raw.split("\n") if line]
    if not lines:
        return ["file is empty"]

    parsed: list[tuple[JsonObject, LogEvent]] = []
    for number, line in enumerate(lines, start=1):
        try:
            data = json.loads(line)
        except ValueError as error:
            problems.append(f"line {number}: not valid JSON ({error})")
            continue
        if not isinstance(data, dict):
            problems.append(f"line {number}: not a JSON object")
            continue
        try:
            Envelope.model_validate(
                {k: v for k, v in data.items() if k in ENVELOPE_KEYS}
            )
            event = EVENT_ADAPTER.validate_python(
                {k: v for k, v in data.items() if k not in ENVELOPE_KEYS}
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            problems.append(f"line {number}: {where}: {first['msg']}")
            continue
        parsed.append((data, event))

    if problems or not parsed:
        return problems

    previous_seq = 0
    previous_elapsed = 0.0
    for data, _ in parsed:
        seq, elapsed = data["seq"], data["elapsed_ms"]
        if seq != previous_seq + 1:
            problems.append(f"seq jumps from {previous_seq} to {seq}")
        if elapsed < previous_elapsed:
            problems.append(f"elapsed_ms decreases at seq {seq}")
        previous_seq, previous_elapsed = seq, elapsed

    run_ids = {data["run_id"] for data, _ in parsed}
    if len(run_ids) != 1:
        problems.append(f"file mixes run ids: {sorted(run_ids)}")

    names = [str(data["event"]) for data, _ in parsed]
    counts = Counter(names)
    if names[0] != "session.started":
        problems.append("first event is not session.started")
    if counts["session.started"] != 1:
        problems.append("session.started must appear exactly once")
    if counts["session.finished"] > 1:
        problems.append("session.finished appears more than once")
    if counts["session.finished"] == 1 and names[-1] != "session.finished":
        problems.append("session.finished is not the last event")

    finished = next((e for _, e in parsed if isinstance(e, SessionFinished)), None)
    run_succeeded = finished is not None and finished.outcome == "success"

    if run_succeeded:
        requests = Counter(
            (getattr(e, "step", None), e.attempt)
            for _, e in parsed
            if isinstance(e, ModelRequested)
        )
        answers = Counter(
            (getattr(e, "step", None), e.attempt)
            for _, e in parsed
            if isinstance(e, (ModelResponded, ModelError))
        )
        for key in requests:
            if requests[key] != 1 or answers[key] != 1:
                problems.append(
                    f"model.request step/attempt {key} has no single response or error"
                )
        requested = {e.call_id for _, e in parsed if isinstance(e, ToolRequested)}
        resolved = {
            e.call_id for _, e in parsed if isinstance(e, (ToolResult, ToolError))
        }
        for call_id in sorted(requested - resolved):
            problems.append(f"tool.requested {call_id} never got a result or error")

    if finished is not None and finished.tokens is not None:
        total = 0
        for _, e in parsed:
            if isinstance(e, ModelResponded) and e.usage is not None:
                value = e.usage.get("total_tokens")
                if isinstance(value, int) and not isinstance(value, bool):
                    total += value
                elif value is not None:
                    problems.append(f"model.response usage.total_tokens is {value!r}")
        if total != finished.tokens.total:
            problems.append(
                f"session.finished tokens.total {finished.tokens.total} != "
                f"sum of model.response usage {total}"
            )

    text = raw
    for secret in secrets:
        if secret and secret in text:
            problems.append("a configured secret appears in the file")
    return problems


def main(argv: list[str]) -> int:
    if argv == ["--write"]:
        SCHEMA_PATH.write_text(render_json_schema(), encoding="utf-8", newline="\n")
        return 0
    if len(argv) == 2 and argv[0] == "--validate":
        problems = validate_session_file(Path(argv[1]))
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    print("usage: session_log_schema --write | --validate FILE", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
