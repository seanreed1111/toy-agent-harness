import asyncio
import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import SecretStr, ValidationError
from session_log_helpers import (
    FakeClock,
    finished,
    model_pair,
    only_file,
    read_lines,
    started,
)

from intermediate_agentic_harness.reliability import TransientOperationError
from intermediate_agentic_harness.session_log import (
    NullRecorder,
    Redactor,
    SessionRecorder,
    active_session,
    error_info,
    log_context,
    log_event,
    safe_file_run_id,
)
from intermediate_agentic_harness.session_log_schema import (
    TokenTotals,
    ToolResult,
    validate_session_file,
)
from intermediate_agentic_harness.settings import Settings

KEY = "sk-FAKEFAKEFAKEFAKE1234567890"


def make_recorder(
    directory: Path, clock: FakeClock, secrets: tuple[str, ...] = ()
) -> SessionRecorder:
    return SessionRecorder(
        directory,
        clock=clock.wall,
        monotonic=clock.monotonic,
        secrets=secrets,
        strict=True,
    )


class Unprintable:
    def __repr__(self) -> str:
        raise RuntimeError("cannot repr")


def tool_result(text: str = "done") -> ToolResult:
    return ToolResult(
        call_id="c1",
        name="t",
        result=text,
        output_bytes=len(text),
        attempts=1,
        duration_ms=1.0,
    )


def test_file_is_named_timestamp_then_run_id(tmp_path: Path) -> None:
    clock = FakeClock()
    with make_recorder(tmp_path, clock).session("abc123"):
        pass
    assert only_file(tmp_path).name == "20261215T120000000000Z-abc123.jsonl"


def test_a_session_writes_valid_json_lines_with_the_envelope(tmp_path: Path) -> None:
    clock = FakeClock()
    with make_recorder(tmp_path, clock).session("r1", "conv-9"):
        log_event(started())
        log_event(tool_result())
        log_event(finished())
    lines = read_lines(only_file(tmp_path))
    assert [line["event"] for line in lines] == [
        "session.started",
        "tool.result",
        "session.finished",
    ]
    assert [line["seq"] for line in lines] == [1, 2, 3]
    assert all(line["run_id"] == "r1" for line in lines)
    assert all(line["session_id"] == "conv-9" for line in lines)
    assert lines[0]["timestamp"] == "2026-12-15T12:00:00.000000Z"
    assert lines[0]["schema_version"] == 1
    elapsed = [line["elapsed_ms"] for line in lines]
    assert elapsed == sorted(elapsed)
    assert {line["level"] for line in lines} == {"info"}


def test_session_id_is_absent_when_the_run_has_none(tmp_path: Path) -> None:
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(started())
    assert "session_id" not in read_lines(only_file(tmp_path))[0]


def test_absent_fields_are_omitted_and_explicit_none_is_null(tmp_path: Path) -> None:
    _, response = model_pair()
    unknown_usage = response.model_copy(update={"usage": None})
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(started())
        log_event(unknown_usage)
    line = read_lines(only_file(tmp_path))[1]
    assert line["usage"] is None  # applies, unknown
    assert "provider_request_id" not in line  # does not apply


def test_a_clean_file_passes_the_validator(tmp_path: Path) -> None:
    request, response = model_pair()
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(started())
        log_event(request)
        log_event(response)
        log_event(
            finished(
                tokens=TokenTotals(input=10, output=5, total=15),
            )
        )
    assert validate_session_file(only_file(tmp_path)) == []


def test_level_follows_the_event_and_can_be_overridden(tmp_path: Path) -> None:
    request, _ = model_pair()
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(request)  # debug by default
        log_event(tool_result(), level="error")
    lines = read_lines(only_file(tmp_path))
    assert [line["level"] for line in lines] == ["debug", "error"]


def test_context_fields_reach_events_that_declare_them(tmp_path: Path) -> None:
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(started())  # has no step: nothing is added
        with log_context(step=2, call_id="c9", unrelated="x"):
            log_event(tool_result())
            with log_context(step=3):
                log_event(tool_result())
        log_event(tool_result())
    lines = read_lines(only_file(tmp_path))
    assert "step" not in lines[0]
    assert "unrelated" not in lines[0]
    assert lines[1]["step"] == 2
    assert lines[1]["call_id"] == "c1"
    assert "unrelated" not in lines[1]
    assert lines[2]["step"] == 3
    assert "step" not in lines[3]


def test_nothing_is_written_or_printed_without_a_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert active_session() is None
    log_event(tool_result())
    with NullRecorder().session("r1") as log:
        log_event(tool_result())
        assert not log.is_recording
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""
    assert list(tmp_path.iterdir()) == []


def test_the_ambient_session_ends_with_the_block(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, FakeClock())
    with recorder.session("r1") as log:
        assert active_session() is log
    assert active_session() is None
    log_event(tool_result())  # after close: ignored
    assert len(read_lines(only_file(tmp_path))) == 0


def test_secrets_are_scrubbed_at_every_nesting_level(tmp_path: Path) -> None:
    hidden_value = "FAKEFAKEFAKE-hidden-value-1234"
    event = started(
        settings={
            "openai_api_key": "FAKEFAKEFAKE-plain",
            "nested": [{"Authorization": "Bearer FAKEFAKEFAKE-bearer"}],
        },
        user_request=f"use {hidden_value} and {KEY}",
        environment={"deep": {"list": [f"x{hidden_value}y"]}},
    )
    with make_recorder(tmp_path, FakeClock(), secrets=(hidden_value,)).session("r1"):
        log_event(event)
    text = only_file(tmp_path).read_text(encoding="utf-8")
    assert hidden_value not in text
    assert KEY not in text
    assert "Bearer FAKEFAKEFAKE-bearer" not in text
    assert '"openai_api_key": "[REDACTED]"' in text
    assert "use [REDACTED] and [REDACTED]" in text


def test_redactor_ignores_short_secrets_and_leaves_other_values() -> None:
    redactor = Redactor(["", "ab"])
    assert redactor.scrub({"a": "abab", "n": 3, "none": None}) == {
        "a": "abab",
        "n": 3,
        "none": None,
    }
    assert Redactor().scrub({"api_key": None}) == {"api_key": None}


def test_unserialisable_values_are_stored_as_repr_and_type(tmp_path: Path) -> None:
    class Odd:
        def __repr__(self) -> str:
            return "<odd>"

    event = started(environment={"obj": Odd(), "path": tmp_path, "items": {1}})
    with make_recorder(tmp_path / "logs", FakeClock()).session("r1"):
        log_event(event)
    env = read_lines(only_file(tmp_path / "logs"))[0]["environment"]
    assert env["obj"] == {"repr": "<odd>", "type": "Odd"}
    assert env["path"] == str(tmp_path)
    assert env["items"] == [1]


def test_non_ascii_and_control_text_round_trips_verbatim(tmp_path: Path) -> None:
    text = 'héllo ☃ \n line two\t"quoted"'
    with make_recorder(tmp_path, FakeClock()).session("r1"):
        log_event(tool_result(text))
    raw = only_file(tmp_path).read_text(encoding="utf-8")
    assert len(raw.splitlines()) == 1  # newlines are escaped, one event per line
    assert json.loads(raw)["result"] == text


def test_a_failed_write_is_counted_and_never_raises_when_not_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = FakeClock()
    recorder = SessionRecorder(tmp_path, clock=clock.wall, monotonic=clock.monotonic)
    with recorder.session("r1") as log:
        log_event(started())
        log_event(tool_result())
        log_event(started(limits={"x": Unprintable()}))  # cannot be rendered: dropped
        log_event(finished())
    assert log.dropped_events == 1
    assert capsys.readouterr().err.count("was not written") == 1
    seqs = [line["seq"] for line in read_lines(only_file(tmp_path))]
    assert seqs == [1, 2, 4]  # the gap marks the lost line


def test_strict_mode_surfaces_instrumentation_bugs(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, FakeClock())
    with pytest.raises(RuntimeError), recorder.session("r1"):
        log_event(started(limits={"x": Unprintable()}))


def test_an_unwritable_directory_disables_logging_but_not_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    recorder = SessionRecorder(blocker / "logs")
    with recorder.session("r1") as log:
        log_event(started())
        assert not log.is_recording
    assert "session log disabled" in capsys.readouterr().err


def test_a_hostile_run_id_cannot_leave_the_directory(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    with make_recorder(logs, FakeClock()).session("../../evil\\x:y*z"):
        log_event(started())
    file = only_file(logs)
    assert file.parent == logs
    assert ".." not in file.name
    assert "/" not in file.name
    assert read_lines(file)[0]["run_id"] == "../../evil\\x:y*z"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("abc-123_X", "abc-123_X"), ("", "run"), ("..", "__"), ("a b", "a_b")],
)
def test_safe_file_run_id(raw: str, expected: str) -> None:
    assert safe_file_run_id(raw) == expected
    assert len(safe_file_run_id("x" * 500)) == 100


def test_concurrent_sessions_write_separate_files(tmp_path: Path) -> None:
    clock = FakeClock()
    recorder = make_recorder(tmp_path, clock)

    async def run(run_id: str) -> None:
        with recorder.session(run_id):
            for _ in range(5):
                log_event(tool_result(run_id))
                await asyncio.sleep(0)

    async def both() -> None:
        await asyncio.gather(run("alpha"), run("beta"))

    asyncio.run(both())
    files = {p.name.split("-", 1)[1]: p for p in tmp_path.iterdir()}
    assert set(files) == {"alpha.jsonl", "beta.jsonl"}
    for name, path in files.items():
        lines = read_lines(path)
        run_id = name.removesuffix(".jsonl")
        assert len(lines) == 5
        assert {line["run_id"] for line in lines} == {run_id}
        assert {line["result"] for line in lines} == {run_id}


def test_error_info_describes_chain_traceback_and_provider_fields() -> None:
    class SdkError(Exception):
        status_code = 429
        code = "rate_limit_exceeded"
        request_id = "req_1"
        body: ClassVar[dict[str, str]] = {"error": "slow"}

    try:
        try:
            raise SdkError("Error code: 429")
        except SdkError as cause:
            raise TransientOperationError("OpenAI rate limit reached.") from cause
    except TransientOperationError as error:
        info = error_info(error)
    assert info.type == "TransientOperationError"
    assert info.transient
    assert info.retryable
    assert info.cause is not None
    assert info.cause.type == "SdkError"
    assert info.cause.status_code == 429
    assert info.cause.request_id == "req_1"
    assert info.cause.body == {"error": "slow"}
    assert info.cause.traceback is None  # only the top level carries it
    assert info.traceback
    assert info.traceback[0]["frames"]
    assert error_info(ValueError("x")).retryable is False


def test_settings_build_the_right_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    off = Settings(session_log_is_on=False)
    assert isinstance(off.session_recorder(), NullRecorder)
    on = Settings(
        session_log_is_on=True,
        session_log_dir=tmp_path / "runs",
        session_log_retention_days=3,
        openai_api_key=SecretStr(KEY),
    )
    recorder = on.session_recorder()
    assert isinstance(recorder, SessionRecorder)
    assert recorder.retention_days == 3
    with recorder.session("r1"):
        log_event(started(user_request=f"leak {KEY}"))
    assert KEY not in only_file(tmp_path / "runs").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "value",
    [
        {"headers": [["Authorization", "Bearer FAKEFAKEFAKE-abc123tok"]]},
        {"headers": [("x-api-key", "FAKEFAKEFAKE-abc123tok")]},
        {"password": "FAKEFAKEFAKE-abc123tok"},
        {"auth": {"access_token": "FAKEFAKEFAKE-abc123tok", "client_secret": "FAKEFAKEFAKE-abc123tok"}},
        {"cookies": [["Set-Cookie", "FAKEFAKEFAKE-abc123tok"]]},
    ],
)
def test_redactor_handles_pairs_and_common_secret_key_names(
    value: dict[str, object],
) -> None:
    assert "FAKEFAKEFAKE-abc123tok" not in json.dumps(Redactor().scrub(value))


def test_redactor_leaves_ordinary_pairs_alone() -> None:
    assert Redactor().scrub({"pairs": [["name", "value"], ["a", "b", "c"]]}) == {
        "pairs": [["name", "value"], ["a", "b", "c"]]
    }


def test_events_from_many_threads_are_written_in_seq_order(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, FakeClock())
    with recorder.session("r1") as log:
        log_event(started())

        def work() -> None:
            for _ in range(300):
                log.emit(tool_result())

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        log_event(finished())
    path = only_file(tmp_path)
    seqs = [line["seq"] for line in read_lines(path)]
    assert seqs == list(range(1, 2403))
    assert validate_session_file(path) == []


def test_retention_events_survive_a_dropped_session_started(tmp_path: Path) -> None:
    clock = FakeClock()
    old = (
        tmp_path
        / f"{(clock.now - timedelta(days=9)).strftime('%Y%m%dT%H%M%S%fZ')}-old.jsonl"
    )
    old.write_text("x\n", encoding="utf-8")
    recorder = SessionRecorder(
        tmp_path, clock=clock.wall, monotonic=clock.monotonic, strict=False
    )
    with recorder.session("r1"):
        log_event(started(limits={"x": Unprintable()}))  # cannot be rendered
        log_event(finished())
    events = [line["event"] for line in read_lines(only_file(tmp_path))]
    assert events == ["retention.pruned", "session.finished"]


def test_retention_events_are_written_even_if_no_session_started_comes(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    old = (
        tmp_path
        / f"{(clock.now - timedelta(days=9)).strftime('%Y%m%dT%H%M%S%fZ')}-old.jsonl"
    )
    old.write_text("x\n", encoding="utf-8")
    with make_recorder(tmp_path, clock).session("r1"):
        pass
    assert [line["event"] for line in read_lines(only_file(tmp_path))] == [
        "retention.pruned"
    ]


def test_a_date_overflow_in_retention_never_breaks_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = FakeClock(datetime(1, 1, 2, tzinfo=UTC))
    recorder = SessionRecorder(
        tmp_path,
        retention_days=36_500,
        clock=clock.wall,
        monotonic=clock.monotonic,
    )
    with recorder.session("r1"):
        log_event(started())
    events = [line["event"] for line in read_lines(only_file(tmp_path))]
    assert events == ["session.started", "retention.skipped"]
    assert "OverflowError" in only_file(tmp_path).read_text(encoding="utf-8")
    assert capsys.readouterr().err == ""


def test_an_unexpected_error_while_opening_disables_logging_not_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = SessionRecorder(tmp_path)

    def boom() -> list[object]:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(recorder, "_prune", boom)
    with recorder.session("r1") as log:
        log_event(started())
        assert not log.is_recording


def test_the_retention_setting_has_an_upper_bound() -> None:
    Settings(session_log_retention_days=36_500)
    with pytest.raises(ValidationError):
        Settings(session_log_retention_days=36_501)


@pytest.mark.parametrize(
    "value",
    [
        {"x-auth-token": "FAKEFAKEFAKE-abc123tok"},
        {"api_token": "FAKEFAKEFAKE-abc123tok"},
        {"openai-api-key": "FAKEFAKEFAKE-abc123tok"},
        {"name": "OPENAI_API_KEY", "value": "FAKEFAKEFAKE-abc123tok"},
        {"env": [{"name": "DB_PASSWORD", "value": "FAKEFAKEFAKE-abc123tok"}]},
    ],
)
def test_redactor_matches_name_suffixes_and_name_value_records(
    value: dict[str, object],
) -> None:
    assert "FAKEFAKEFAKE-abc123tok" not in json.dumps(Redactor().scrub(value))


def test_redactor_keeps_token_counts_readable() -> None:
    usage = {"input_tokens": 3, "max_output_tokens": 9, "total_tokens": 12}
    assert Redactor().scrub({"usage": usage}) == {"usage": usage}
    assert Redactor().scrub({"name": "city", "value": "Oslo"}) == {
        "name": "city",
        "value": "Oslo",
    }


def test_a_thread_pool_does_not_see_the_session_unless_context_is_copied(
    tmp_path: Path,
) -> None:
    recorder = make_recorder(tmp_path, FakeClock())
    with recorder.session("r1"), ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(log_event, tool_result("plain thread")).result()
        context = contextvars.copy_context()
        pool.submit(context.run, log_event, tool_result("copied context")).result()
    results = [line["result"] for line in read_lines(only_file(tmp_path))]
    assert results == ["copied context"]


@pytest.mark.parametrize(
    "value",
    [
        {"apikey": "FAKEFAKEFAKE-abc123tok"},
        {"private_key": "FAKEFAKEFAKE-abc123tok"},
        {"aws_secret_access_key": "FAKEFAKEFAKE-abc123tok"},
        {"client_secret_key": "FAKEFAKEFAKE-abc123tok"},
        {"credentials": "FAKEFAKEFAKE-abc123tok"},
        {"db_credentials": "FAKEFAKEFAKE-abc123tok"},
        {"header": "X-Auth-Token", "value": "FAKEFAKEFAKE-abc123tok"},
        {"key": "api_token", "val": "FAKEFAKEFAKE-abc123tok"},
    ],
)
def test_redactor_covers_more_key_spellings_and_record_aliases(
    value: dict[str, object],
) -> None:
    assert "FAKEFAKEFAKE-abc123tok" not in json.dumps(Redactor().scrub(value))


def test_redactor_keeps_useful_keys_readable() -> None:
    kept = {
        "cache_key": "k1",
        "idempotency_key": "k2",
        "token_type": "bearer-ish",
        "input_tokens": 4,
        "key": "city",
        "value": "Oslo",
    }
    assert Redactor().scrub(kept) == kept
