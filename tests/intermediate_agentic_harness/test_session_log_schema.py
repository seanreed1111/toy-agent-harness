import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from session_log_helpers import (
    FakeClock,
    finished,
    model_pair,
    only_file,
    started,
)

from intermediate_agentic_harness.session_log import SessionRecorder, log_event
from intermediate_agentic_harness.session_log_schema import (
    ENVELOPE_KEYS,
    EVENT_MODELS,
    EVENT_NAMES,
    SCHEMA_PATH,
    SessionStarted,
    TokenTotals,
    ToolRequested,
    ToolResult,
    render_json_schema,
    validate_session_file,
)


def record(directory: Path, *events: Any, secrets: tuple[str, ...] = ()) -> Path:
    clock = FakeClock()
    recorder = SessionRecorder(
        directory,
        clock=clock.wall,
        monotonic=clock.monotonic,
        secrets=secrets,
        strict=True,
    )
    with recorder.session("r1"):
        for event in events:
            log_event(event)
    return only_file(directory)


def tool_requested(call_id: str = "c1") -> ToolRequested:
    return ToolRequested(
        call_id=call_id, name="t", arguments={"q": 1}, arguments_bytes=7
    )


def tool_result(call_id: str = "c1") -> ToolResult:
    return ToolResult(
        call_id=call_id,
        name="t",
        result="ok",
        output_bytes=2,
        attempts=1,
        duration_ms=1.0,
    )


def test_the_committed_schema_matches_the_models() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render_json_schema(), (
        "Run: python -m intermediate_agentic_harness.session_log_schema --write"
    )


def test_every_event_model_is_registered_once_with_a_dotted_name() -> None:
    assert len(EVENT_NAMES) == len(EVENT_MODELS) >= 35
    for name in EVENT_NAMES:
        domain, _, action = name.partition(".")
        assert domain
        assert action
        assert name == name.lower()
        assert name == EVENT_MODELS[name].model_fields["event"].default


def test_no_event_model_declares_an_envelope_field() -> None:
    for name, model in EVENT_MODELS.items():
        clash = ENVELOPE_KEYS & set(model.model_fields)
        assert not clash, (name, clash)


def test_every_event_name_in_the_plan_catalog_exists() -> None:
    plan = Path(__file__).parents[2] / "src/intermediate_agentic_harness/plans"
    text = (plan / "SESSION_LOGGING_STRUCTLOG_PLAN.md").read_text(encoding="utf-8")
    missing = [name for name in sorted(EVENT_NAMES) if f"`{name}`" not in text]
    assert not missing, f"event names missing from the plan catalog: {missing}"


def test_models_reject_misspelled_and_missing_fields() -> None:
    valid = {
        "call_id": "c",
        "name": "t",
        "result": "x",
        "output_bytes": 1,
        "attempts": 1,
        "duration_ms": 1.0,
    }
    ToolResult.model_validate(valid)
    with pytest.raises(ValidationError):
        ToolResult.model_validate({**valid, "extra_field": 1})
    with pytest.raises(ValidationError):
        ToolResult.model_validate({"call_id": "c", "name": "t"})
    with pytest.raises(ValidationError):
        ToolResult.model_validate({**valid, "duration_ms": -1.0})


def test_the_discriminator_and_schema_version_are_always_written() -> None:
    dumped = started().model_dump(mode="json", exclude_unset=True)
    assert dumped["event"] == "session.started"
    assert (
        dumped["schema_version"]
        == SessionStarted.model_fields["schema_version"].default
        == 1
    )


def test_a_valid_file_has_no_problems(tmp_path: Path) -> None:
    request, response = model_pair()
    path = record(
        tmp_path,
        started(),
        tool_requested(),
        tool_result(),
        request,
        response,
        finished(tokens=TokenTotals(input=10, output=5, total=15)),
    )
    assert validate_session_file(path) == []


def corrupt(path: Path, edit: Any) -> list[str]:
    lines = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line
    ]
    result = edit(lines)
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in (result or lines)), encoding="utf-8"
    )
    return validate_session_file(path)


def base_file(tmp_path: Path) -> Path:
    request, response = model_pair()
    return record(
        tmp_path,
        started(),
        request,
        response,
        tool_requested(),
        tool_result(),
        finished(tokens=TokenTotals(input=10, output=5, total=15)),
    )


def test_validator_catches_a_seq_gap(tmp_path: Path) -> None:
    path = base_file(tmp_path)
    problems = corrupt(path, lambda lines: lines.__delitem__(2))
    assert any("seq jumps" in p for p in problems)


def test_validator_catches_a_missing_session_started(tmp_path: Path) -> None:
    path = base_file(tmp_path)

    def edit(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rest = lines[1:]
        for number, line in enumerate(rest, start=1):
            line["seq"] = number
        return rest

    assert any("first event" in p for p in corrupt(path, edit))


def test_validator_catches_a_request_without_a_response(tmp_path: Path) -> None:
    path = base_file(tmp_path)

    def edit(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept = [line for line in lines if line["event"] != "model.response"]
        for number, line in enumerate(kept, start=1):
            line["seq"] = number
        return kept

    assert any("model.request" in p for p in corrupt(path, edit))


def test_validator_catches_a_tool_call_that_never_finished(tmp_path: Path) -> None:
    path = record(tmp_path, started(), tool_requested(), finished())
    assert any("never got a result" in p for p in validate_session_file(path))


def test_an_unfinished_tool_call_is_fine_when_the_run_did_not_succeed(
    tmp_path: Path,
) -> None:
    path = record(tmp_path, started(), tool_requested(), finished(outcome="cancelled"))
    assert validate_session_file(path) == []


def test_validator_catches_token_totals_that_do_not_add_up(tmp_path: Path) -> None:
    request, response = model_pair(total=15)
    path = record(
        tmp_path,
        started(),
        request,
        response,
        finished(tokens=TokenTotals(input=1, output=1, total=99)),
    )
    assert any("tokens.total" in p for p in validate_session_file(path))


def test_validator_catches_unknown_fields_and_events(tmp_path: Path) -> None:
    path = base_file(tmp_path)
    assert any(
        "nope" in p or "extra" in p.lower() or "forbidden" in p.lower()
        for p in corrupt(path, lambda lines: lines[1].update(nope=1))
    )
    path.unlink()
    path = base_file(tmp_path)
    assert corrupt(path, lambda lines: lines[1].update(event="not.real"))


def test_validator_catches_a_truncated_last_line_and_secrets(tmp_path: Path) -> None:
    path = base_file(tmp_path)
    path.write_bytes(path.read_bytes() + b'{"event": "tool.res')
    assert any("truncated" in p for p in validate_session_file(path))
    leaked = record(tmp_path / "b", started(user_request="FAKEFAKEFAKE-plain-secret-1234"))
    assert any(
        "secret" in p
        for p in validate_session_file(leaked, secrets=("FAKEFAKEFAKE-plain-secret-1234",))
    )


def test_validator_flags_a_file_that_mixes_runs(tmp_path: Path) -> None:
    path = base_file(tmp_path)
    assert any(
        "mixes run ids" in p
        for p in corrupt(path, lambda lines: lines[2].update(run_id="other"))
    )


def test_validator_reports_instead_of_crashing_on_a_bad_token_count(
    tmp_path: Path,
) -> None:
    request, response = model_pair()
    bad = response.model_copy(update={"usage": {"total_tokens": "x"}})
    path = record(
        tmp_path,
        started(),
        request,
        bad,
        finished(tokens=TokenTotals(input=0, output=0, total=0)),
    )
    assert any("total_tokens" in p for p in validate_session_file(path))


def test_validator_reports_instead_of_crashing_on_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b'{"event": "\xff\xfe"}\n')
    assert validate_session_file(path)
