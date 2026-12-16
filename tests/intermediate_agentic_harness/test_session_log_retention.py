import os
from datetime import timedelta
from pathlib import Path

import pytest
from session_log_helpers import FakeClock, only_file, read_lines, started

from intermediate_agentic_harness.session_log import (
    NullRecorder,
    SessionRecorder,
    log_event,
)

STAMP = "%Y%m%dT%H%M%S%fZ"


def make_file(
    directory: Path, clock: FakeClock, age: timedelta, run_id: str = "old"
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{(clock.now - age).strftime(STAMP)}-{run_id}.jsonl"
    path.write_text('{"event": "x"}\n', encoding="utf-8")
    return path


def open_session(directory: Path, clock: FakeClock, **kwargs: object) -> None:
    recorder = SessionRecorder(
        directory,
        clock=clock.wall,
        monotonic=clock.monotonic,
        strict=True,
        retention_days=7,
    )
    with recorder.session("new"):
        log_event(started())


def test_files_older_than_seven_days_are_deleted_and_newer_kept(tmp_path: Path) -> None:
    clock = FakeClock()
    old = make_file(tmp_path, clock, timedelta(days=8), "old")
    edge = make_file(tmp_path, clock, timedelta(days=7), "edge")
    recent = make_file(tmp_path, clock, timedelta(days=6, hours=23), "recent")
    open_session(tmp_path, clock)
    assert not old.exists()
    assert edge.exists()
    assert recent.exists()


def test_files_that_do_not_match_the_pattern_are_never_touched(tmp_path: Path) -> None:
    clock = FakeClock()
    clock_old = (clock.now - timedelta(days=400)).strftime(STAMP)
    keep = [
        tmp_path / "notes.txt",
        tmp_path / "index.jsonl",
        tmp_path / f"{clock_old}-run.log",
        tmp_path / "20260101-run.jsonl",
        tmp_path / f"{clock_old}.jsonl",
    ]
    for path in keep:
        path.write_text("keep", encoding="utf-8")
    nested = tmp_path / f"{clock_old}-dir.jsonl"
    nested.mkdir()
    open_session(tmp_path, clock)
    assert all(path.exists() for path in keep)
    assert nested.is_dir()


def test_age_follows_the_file_name_not_the_modified_time(tmp_path: Path) -> None:
    clock = FakeClock()
    old = make_file(tmp_path, clock, timedelta(days=30))
    fresh = make_file(tmp_path, clock, timedelta(days=1), "fresh")
    os.utime(old, (clock.now.timestamp(), clock.now.timestamp()))  # touched today
    os.utime(fresh, (0, 0))  # looks ancient
    open_session(tmp_path, clock)
    assert not old.exists()
    assert fresh.exists()


def test_the_new_session_logs_what_was_pruned_right_after_session_started(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    old = make_file(tmp_path, clock, timedelta(days=9), "old")
    size = old.stat().st_size
    open_session(tmp_path, clock)
    lines = read_lines(only_file(tmp_path))
    assert [line["event"] for line in lines] == ["session.started", "retention.pruned"]
    pruned = lines[1]
    assert pruned["deleted"] == [old.name]
    assert pruned["bytes_freed"] == size
    assert pruned["retention_days"] == 7
    assert pruned["cutoff"] == "2026-12-08T12:00:00.000000Z"


def test_nothing_is_logged_when_nothing_expired(tmp_path: Path) -> None:
    clock = FakeClock()
    make_file(tmp_path, clock, timedelta(days=1))
    open_session(tmp_path, clock)
    new = next(p for p in tmp_path.iterdir() if p.name.endswith("-new.jsonl"))
    assert [line["event"] for line in read_lines(new)] == ["session.started"]


def test_a_file_that_cannot_be_deleted_is_skipped_and_the_run_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    stuck = make_file(tmp_path, clock, timedelta(days=10), "stuck")
    gone = make_file(tmp_path, clock, timedelta(days=11), "gone")
    real_unlink = Path.unlink

    def unlink(self: Path, *, missing_ok: bool = False) -> None:
        if self.name == stuck.name:
            raise PermissionError("in use")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    open_session(tmp_path, clock)
    assert stuck.exists()
    assert not gone.exists()
    new = next(p for p in tmp_path.iterdir() if p.name.endswith("-new.jsonl"))
    events = read_lines(new)
    assert [e["event"] for e in events] == [
        "session.started",
        "retention.pruned",
        "retention.skipped",
    ]
    assert events[1]["deleted"] == [gone.name]
    assert events[2]["file"] == stuck.name
    assert events[2]["error"]["type"] == "PermissionError"


def test_retention_runs_on_every_session_open(tmp_path: Path) -> None:
    clock = FakeClock()
    open_session(tmp_path, clock)  # file A at t0
    clock.advance(days=8)
    open_session(tmp_path, clock)  # file B at t0+8d prunes A
    names = [p.name for p in tmp_path.iterdir()]
    assert len(names) == 1
    assert names[0].startswith("20261223")


def test_a_null_recorder_neither_creates_nor_deletes(tmp_path: Path) -> None:
    clock = FakeClock()
    old = make_file(tmp_path, clock, timedelta(days=30))
    with NullRecorder().session("r1"):
        log_event(started())
    assert old.exists()
    assert len(list(tmp_path.iterdir())) == 1


def test_retention_days_must_be_positive(tmp_path: Path) -> None:
    for days in (0, -1, 36_501, 10**6):
        with pytest.raises(ValueError, match="retention_days must be between"):
            SessionRecorder(tmp_path, retention_days=days)
