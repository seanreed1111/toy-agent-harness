"""Per-run structured session logs, written with structlog.

One run, one file: ``<UTC timestamp>-<run_id>.jsonl``. See
``plans/SESSION_LOGGING_STRUCTLOG_PLAN.md``. The pieces:

* ``SessionRecorder`` (on) / ``NullRecorder`` (off): ``recorder.session(run_id)``
  is a context manager that prunes expired files, opens the file and makes it
  the *ambient* session for the current task.
* ``log_event(event)``: called from anywhere in the harness. A no-op unless a
  session is open, so instrumented code costs nothing when logging is off.
* Context does not follow plain threads: ``ThreadPoolExecutor`` workers and
  ``run_in_executor`` do not see the open session (``asyncio.to_thread`` does).
  Code that must log from such a thread should submit work through
  ``contextvars.copy_context().run``.
* ``log_context(step=..., attempt=...)``: binds fields that events declaring
  them (``step``, ``attempt``, ``call_id`` ...) pick up automatically, so deep
  call sites need not be handed them.

The package never calls ``structlog.configure()``: each session owns a private
structlog logger, so the application's own logging is untouched and nothing is
printed when logging is off. Logging never breaks a run: a failing write is
counted in ``dropped_events``, reported once on stderr, and the run goes on
(unless ``strict=True``, which tests use to surface instrumentation bugs).
"""

import contextlib
import contextvars
import dataclasses
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, TextIO

import structlog
from structlog.tracebacks import extract
from structlog.typing import EventDict, WrappedLogger

from intermediate_agentic_harness.session_log_schema import (
    ErrorInfo,
    Level,
    LogEvent,
    RetentionPruned,
    RetentionSkipped,
)

REDACTED = "[REDACTED]"
FILE_SUFFIX = ".jsonl"
_STAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
_FILE_NAME = re.compile(r"^(\d{8}T\d{6}\d{6}Z)-(.+)\.jsonl$")
_SAFE_RUN_ID = re.compile(r"[^A-Za-z0-9_-]")
_MAX_FILE_RUN_ID = 100
_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api_key",
        "api-key",
        "x-api-key",
        "openai_api_key",
        "cookie",
        "set-cookie",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "apikey",
        "private_key",
        "secret_key",
        "credentials",
        "bearer",
        "id_token",
    }
)
# Names that end like this are sensitive too (x-auth-token, api_token,
# openai-api-key). Matching by suffix, not substring, keeps usage fields such as
# input_tokens and max_output_tokens readable.
_SENSITIVE_SUFFIXES = (
    "_token",
    "_secret",
    "_secret_key",
    "_secret_access_key",
    "_password",
    "_api_key",
    "_private_key",
    "_credentials",
    "_authorization",
)
# Not "_key" alone: cache_key and idempotency_key are useful to read.
_SENSITIVE_NAMES = frozenset(name.replace("-", "_") for name in _SENSITIVE_KEYS)
_NAME_FIELDS = ("name", "key", "header")
_VALUE_FIELDS = ("value", "val")
_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
_MIN_SECRET_LENGTH = 8
_MAX_CAUSE_DEPTH = 5
MAX_RETENTION_DAYS = 36_500

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


# --- Redaction ---------------------------------------------------------------------


def _is_sensitive_name(name: object) -> bool:
    normalized = str(name).lower().replace("-", "_")
    return normalized in _SENSITIVE_NAMES or normalized.endswith(_SENSITIVE_SUFFIXES)


class Redactor:
    """Replaces secrets in any JSON-like structure with ``[REDACTED]``."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self._secrets = sorted(
            {s for s in secrets if len(s) >= _MIN_SECRET_LENGTH},
            key=len,
            reverse=True,
        )

    def scrub(self, value: Any, key: object = None) -> Any:
        if key is not None and value is not None and _is_sensitive_name(key):
            return REDACTED
        if isinstance(value, dict):
            scrubbed = {k: self.scrub(v, k) for k, v in value.items()}
            # {"name": "OPENAI_API_KEY", "value": "..."} style records.
            # Also {"header"|"key": ..., "val"|"value": ...}.
            for name_field in _NAME_FIELDS:
                name = value.get(name_field)
                if isinstance(name, str) and _is_sensitive_name(name):
                    for value_field in _VALUE_FIELDS:
                        if value.get(value_field) is not None:
                            scrubbed[value_field] = REDACTED
            return scrubbed
        if isinstance(value, (list, tuple)):
            # A [name, value] pair, as HTTP headers often are: match the name.
            if (
                len(value) == 2
                and isinstance(value[0], str)
                and _is_sensitive_name(value[0])
                and value[1] is not None
            ):
                return [value[0], REDACTED]
            return [self.scrub(item) for item in value]
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, REDACTED)
            return _KEY_PATTERN.sub(REDACTED, value)
        return value


# --- Errors -------------------------------------------------------------------------


def error_info(
    error: BaseException,
    *,
    retryable: bool | None = None,
    include_traceback: bool = True,
    _depth: int = 0,
) -> ErrorInfo:
    """Describe an exception in the log's single error shape."""
    # Imported here: reliability will import this module to log retries.
    from intermediate_agentic_harness.reliability import TransientOperationError

    transient = isinstance(error, TransientOperationError)
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    request_id = getattr(error, "request_id", None)
    body = getattr(error, "body", None)
    cause = error.__cause__ or error.__context__
    fields: dict[str, Any] = {
        "type": type(error).__name__,
        "module": type(error).__module__,
        "message": str(error),
        "retryable": transient if retryable is None else retryable,
        "transient": transient,
    }
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        fields["status_code"] = status_code
    if isinstance(code, str):
        fields["code"] = code
    if isinstance(request_id, str):
        fields["request_id"] = request_id
    if isinstance(body, (dict, list, str)):
        fields["body"] = body
    if cause is not None and _depth < _MAX_CAUSE_DEPTH:
        fields["cause"] = error_info(cause, include_traceback=False, _depth=_depth + 1)
    if include_traceback and error.__traceback__ is not None:
        trace = extract(type(error), error, error.__traceback__, show_locals=False)
        fields["traceback"] = dataclasses.asdict(trace)["stacks"]
    return ErrorInfo(**fields)


# --- The session ----------------------------------------------------------------------


def _fallback(value: object) -> object:
    """Last resort for values JSON cannot represent: never raise, never lose type."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(repr(item) for item in value)
    return {"repr": repr(value), "type": type(value).__name__}


class SessionLog:
    """One open session file. Create through ``SessionRecorder.session``."""

    def __init__(
        self,
        *,
        run_id: str,
        session_id: str | None,
        path: Path | None,
        stream: TextIO | None,
        redactor: Redactor,
        clock: Clock,
        monotonic: Callable[[], float],
        strict: bool,
        after_started: Iterable[LogEvent] = (),
    ) -> None:
        self.run_id = run_id
        self.session_id = session_id
        self.path = path
        self.dropped_events = 0
        self._stream = stream
        self._clock = clock
        self._monotonic = monotonic
        self._started_at = monotonic()
        self._strict = strict
        self._lock = threading.RLock()
        self._seq = 0
        self._warned = False
        self._after_started = list(after_started)
        self._redactor = redactor
        self._logger: Any = None
        if stream is not None:
            self._logger = structlog.wrap_logger(
                structlog.WriteLogger(file=stream),
                processors=[
                    self._add_envelope,
                    structlog.processors.add_log_level,
                    self._redact,
                    structlog.processors.JSONRenderer(
                        sort_keys=True,
                        ensure_ascii=False,
                        allow_nan=False,
                        default=_fallback,
                    ),
                ],
                wrapper_class=structlog.make_filtering_bound_logger(0),
                cache_logger_on_first_use=False,
            )

    @property
    def is_recording(self) -> bool:
        return self._logger is not None

    # structlog processors -------------------------------------------------------

    def _add_envelope(
        self, _logger: WrappedLogger, _method: str, event_dict: EventDict
    ) -> EventDict:
        self._seq += 1
        event_dict["seq"] = self._seq
        event_dict["timestamp"] = (
            self._clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        )
        event_dict["elapsed_ms"] = round(
            (self._monotonic() - self._started_at) * 1000, 3
        )
        event_dict["run_id"] = self.run_id
        if self.session_id is not None:
            event_dict["session_id"] = self.session_id
        return event_dict

    def _redact(
        self, _logger: WrappedLogger, _method: str, event_dict: EventDict
    ) -> EventDict:
        scrubbed: EventDict = self._redactor.scrub(event_dict)
        return scrubbed

    # writing -----------------------------------------------------------------------

    def emit(self, event: LogEvent, *, level: Level | None = None) -> None:
        """Write one event. Never raises unless the session is ``strict``."""
        with self._lock:
            self._emit_locked(event, level)

    def _emit_locked(self, event: LogEvent, level: Level | None) -> None:
        if self._logger is None:
            return
        seq_before = self._seq
        name = str(getattr(event, "event", ""))
        try:
            fields = event.model_dump(
                mode="json", exclude_unset=True, fallback=_fallback
            )
            declared = type(event).model_fields
            for key, value in _CONTEXT.get().items():
                if key in declared and key not in event.model_fields_set:
                    fields[key] = value
            fields.pop("event")
            getattr(self._logger, level or event.level)(name, **fields)
        except Exception as error:
            if self._seq == seq_before:
                self._seq += 1  # a lost line leaves a visible gap in seq
            self._drop(error)
            if self._strict:
                raise
        finally:
            if name == "session.started":
                self._flush_pending()

    def _flush_pending(self) -> None:
        """Write the events that belong right after ``session.started``."""
        pending, self._after_started = self._after_started, []
        for later in pending:
            self._emit_locked(later, None)

    def _drop(self, error: BaseException) -> None:
        self.dropped_events += 1
        if not self._warned:
            self._warned = True
            print(
                f"session log {self.path}: an event was not written "
                f"({type(error).__name__}: {error}); further drops are only counted.",
                file=sys.stderr,
            )

    def close(self) -> None:
        """Flush, fsync and close. Safe to call twice."""
        with self._lock:
            if self._after_started:  # session.started never came: do not lose them
                self._flush_pending()
            stream, self._stream, self._logger = self._stream, None, None
        if stream is None:
            return
        with contextlib.suppress(OSError, ValueError):
            stream.flush()
            os.fsync(stream.fileno())
        with contextlib.suppress(OSError, ValueError):
            stream.close()


_ACTIVE: contextvars.ContextVar[SessionLog | None] = contextvars.ContextVar(
    "session_log_active", default=None
)
_CONTEXT: contextvars.ContextVar[Mapping[str, Any]] = contextvars.ContextVar(
    "session_log_context", default=MappingProxyType({})
)


def active_session() -> SessionLog | None:
    """The session open in the current task, if any."""
    return _ACTIVE.get()


def log_event(event: LogEvent, *, level: Level | None = None) -> None:
    """Write ``event`` to the ambient session; do nothing when there is none."""
    session = _ACTIVE.get()
    if session is not None:
        session.emit(event, level=level)


@contextlib.contextmanager
def log_context(**fields: Any) -> Generator[None]:
    """Bind fields (``step``, ``attempt``, ``call_id``...) for events in this block."""
    token = _CONTEXT.set({**_CONTEXT.get(), **fields})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


# --- Recorders ----------------------------------------------------------------------------


def safe_file_run_id(run_id: str) -> str:
    """A run id made safe to use in a file name (the log keeps the original)."""
    cleaned = _SAFE_RUN_ID.sub("_", run_id)[:_MAX_FILE_RUN_ID].strip(".") or "run"
    return cleaned


class NullRecorder:
    """Logging off: opens nothing, writes nothing, deletes nothing."""

    @contextlib.contextmanager
    def session(
        self, run_id: str, session_id: str | None = None
    ) -> Generator[SessionLog]:
        yield SessionLog(
            run_id=run_id,
            session_id=session_id,
            path=None,
            stream=None,
            redactor=Redactor(),
            clock=_utc_now,
            monotonic=time.perf_counter,
            strict=False,
        )


class SessionRecorder:
    """Logging on: one ``<timestamp>-<run_id>.jsonl`` file per session."""

    def __init__(
        self,
        directory: Path,
        *,
        retention_days: int = 7,
        secrets: Iterable[str] = (),
        clock: Clock = _utc_now,
        monotonic: Callable[[], float] = time.perf_counter,
        strict: bool = False,
    ) -> None:
        if not 1 <= retention_days <= MAX_RETENTION_DAYS:
            raise ValueError(
                f"retention_days must be between 1 and {MAX_RETENTION_DAYS}."
            )
        self.directory = directory
        self.retention_days = retention_days
        self._redactor = Redactor(secrets)
        self._clock = clock
        self._monotonic = monotonic
        self._strict = strict

    @contextlib.contextmanager
    def session(
        self, run_id: str, session_id: str | None = None
    ) -> Generator[SessionLog]:
        log = self._open(run_id, session_id)
        token = _ACTIVE.set(log)
        try:
            yield log
        finally:
            _ACTIVE.reset(token)
            log.close()

    def _open(self, run_id: str, session_id: str | None) -> SessionLog:
        pending: list[LogEvent] = []
        path: Path | None = None
        stream: TextIO | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            pending = self._prune()
            started = self._clock().astimezone(UTC)
            path = self.directory / (
                f"{started.strftime(_STAMP_FORMAT)}-{safe_file_run_id(run_id)}"
                f"{FILE_SUFFIX}"
            )
            stream = path.open(
                "x", encoding="utf-8", errors="backslashreplace", newline="\n"
            )
        except Exception as error:  # logging must never break a run
            print(
                f"session log disabled for run {run_id!r}: cannot open a file in "
                f"{self.directory} ({type(error).__name__}: {error}).",
                file=sys.stderr,
            )
            if self._strict:
                raise
            path, stream = None, None
        return SessionLog(
            run_id=run_id,
            session_id=session_id,
            path=path,
            stream=stream,
            redactor=self._redactor,
            clock=self._clock,
            monotonic=self._monotonic,
            strict=self._strict,
            after_started=pending if stream is not None else (),
        )

    def _prune(self) -> list[LogEvent]:
        """Delete session files older than the retention period.

        Age comes from the UTC timestamp in the file name, not from the file's
        modified time. Names that do not match the pattern are never touched.
        Returns the events that describe what happened, to log after
        ``session.started``.
        """
        now = self._clock().astimezone(UTC)
        try:
            cutoff = now - timedelta(days=self.retention_days)
        except OverflowError as error:
            return [RetentionSkipped(file=str(self.directory), error=error_info(error))]
        deleted: list[str] = []
        freed = 0
        events: list[LogEvent] = []
        try:
            candidates = sorted(self.directory.iterdir())
        except OSError as error:
            return [RetentionSkipped(file=str(self.directory), error=error_info(error))]
        for entry in candidates:
            match = _FILE_NAME.match(entry.name)
            if match is None or not entry.is_file():
                continue
            try:
                stamp = datetime.strptime(match.group(1), _STAMP_FORMAT).replace(
                    tzinfo=UTC
                )
            except ValueError:
                continue
            if stamp >= cutoff:
                continue
            try:
                size = entry.stat().st_size
                entry.unlink()
            except OSError as error:
                events.append(
                    RetentionSkipped(file=entry.name, error=error_info(error))
                )
                continue
            deleted.append(entry.name)
            freed += size
        if deleted:
            events.insert(
                0,
                RetentionPruned(
                    retention_days=self.retention_days,
                    cutoff=cutoff.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                    deleted=deleted,
                    bytes_freed=freed,
                ),
            )
        return events
