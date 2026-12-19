from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from intermediate_agentic_harness.execution import ExecutionLimits
from intermediate_agentic_harness.reliability import RetryPolicy
from intermediate_agentic_harness.settings import (
    DOTENV_SEARCH_DEPTH,
    Settings,
    get_settings,
)

ENV_NAMES = (
    "HARNESS_MAX_TOOL_CALLS",
    "HARNESS_RETRY_INITIAL_DELAY_SECONDS",
    "HARNESS_RETRY_MAX_DELAY_SECONDS",
    "HARNESS_OPENAI_MAX_OUTPUT_TOKENS",
    "HARNESS_OPENAI_REQUEST_TIMEOUT_SECONDS",
    "HARNESS_TIMEOUT_SECONDS",
    "HARNESS_MAX_STEPS",
    "HARNESS_RETRY_MAX_ATTEMPTS",
    "HARNESS_OPENAI_MODEL_ID",
    "HARNESS_OPENAI_STORES_RESPONSES",
    "HARNESS_OPENAI_ALLOWS_PARALLEL_TOOL_CALLS",
    "HARNESS_OPENAI_REASONING_EFFORT",
    "HARNESS_SESSION_LOG_IS_ON",
    "HARNESS_SESSION_LOG_DIR",
    "HARNESS_SESSION_LOG_RETENTION_DAYS",
    "OPENAI_API_KEY",
)


def set_search_depth(monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    """Set how many parent folders the .env search may climb, for one test."""
    config = cast(dict[str, object], Settings.model_config)
    monkeypatch.setitem(config, "env_file_depth", depth)


def search_upward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn on the real upward .env search for one test."""
    set_search_depth(monkeypatch, DOTENV_SEARCH_DEPTH)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Run in an empty folder so a developer's real .env is never read.
    monkeypatch.chdir(tmp_path)
    # No upward search by default, so a stray .env in an ancestor of the temp
    # folder can't leak in. Tests of the upward search turn it on with search_upward.
    set_search_depth(monkeypatch, 0)
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()


def test_unlisted_limits_keep_the_core_defaults() -> None:
    limits = Settings().execution_limits()
    core = ExecutionLimits()
    assert limits.max_steps == core.max_steps
    assert limits.max_tool_calls == core.max_tool_calls
    assert limits.max_context_bytes == core.max_context_bytes
    assert Settings().retry_policy().max_attempts == RetryPolicy().max_attempts


def test_live_defaults_are_more_patient_than_the_demo_defaults() -> None:
    settings = Settings()
    assert (
        settings.execution_limits().timeout_seconds > ExecutionLimits().timeout_seconds
    )
    assert (
        settings.retry_policy().initial_delay_seconds
        > RetryPolicy().initial_delay_seconds
    )
    # The plan's rule: request timeout x attempts (plus backoff) fits in the run.
    backoff = sum(
        min(
            settings.retry_initial_delay_seconds * 2**i,
            settings.retry_max_delay_seconds,
        )
        for i in range(settings.retry_max_attempts - 1)
    )
    worst_case = (
        settings.openai_request_timeout_seconds * settings.retry_max_attempts + backoff
    )
    assert worst_case <= settings.timeout_seconds
    assert settings.openai_api_key is None
    assert settings.openai_stores_responses is False
    assert settings.openai_allows_parallel_tool_calls is None


def test_environment_overrides_flow_into_core_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("HARNESS_MAX_STEPS", "7")
    monkeypatch.setenv("HARNESS_RETRY_MAX_ATTEMPTS", "1")
    settings = Settings()
    assert settings.execution_limits().timeout_seconds == 12.5
    assert settings.execution_limits().max_steps == 7
    assert settings.retry_policy().max_attempts == 1


def test_api_key_uses_standard_name_and_is_never_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKEFAKEFAKE-test-secret-value")
    settings = Settings()
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-FAKEFAKEFAKE-test-secret-value"
    assert "sk-FAKEFAKEFAKE-test-secret-value" not in repr(settings)
    assert "sk-FAKEFAKEFAKE-test-secret-value" not in str(settings)
    assert "sk-FAKEFAKEFAKE-test-secret-value" not in settings.model_dump_json()


def test_prefixed_api_key_name_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_OPENAI_API_KEY", "sk-FAKEFAKEFAKE-wrong-name")
    assert Settings().openai_api_key is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HARNESS_TIMEOUT_SECONDS", "0"),
        ("HARNESS_TIMEOUT_SECONDS", "nan"),
        ("HARNESS_TIMEOUT_SECONDS", "inf"),
        ("HARNESS_MAX_STEPS", "0"),
        ("HARNESS_RETRY_MAX_ATTEMPTS", "0"),
        ("HARNESS_OPENAI_REASONING_EFFORT", "extreme"),
        ("HARNESS_OPENAI_STORES_RESPONSES", "maybe"),
        ("HARNESS_MAX_TOOL_CALLS", "-1"),
        ("HARNESS_RETRY_INITIAL_DELAY_SECONDS", "-0.1"),
        ("HARNESS_RETRY_MAX_DELAY_SECONDS", "-1"),
        ("HARNESS_OPENAI_MAX_OUTPUT_TOKENS", "0"),
        ("HARNESS_OPENAI_REQUEST_TIMEOUT_SECONDS", "0"),
    ],
)
def test_invalid_values_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_settings_are_frozen() -> None:
    with pytest.raises(ValidationError):
        Settings().max_steps = 99  # ty: ignore[invalid-assignment]


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    monkeypatch.setenv("HARNESS_MAX_STEPS", "9")
    assert get_settings() is first
    get_settings.cache_clear()
    assert get_settings().max_steps == 9


def test_defaults_have_the_documented_literal_values() -> None:
    settings = Settings()
    assert (settings.timeout_seconds, settings.max_steps) == (240.0, 5)
    assert settings.max_tool_calls == 10
    assert settings.retry_max_attempts == 3
    assert settings.retry_initial_delay_seconds == 1.0
    assert settings.retry_max_delay_seconds == 8.0
    assert settings.openai_model_id == "gpt-6-luna"
    assert settings.openai_max_output_tokens == 16384
    assert settings.openai_request_timeout_seconds == 60.0
    assert settings.openai_reasoning_effort is None


@pytest.mark.parametrize(
    ("name", "value", "field", "expected"),
    [
        ("HARNESS_MAX_TOOL_CALLS", "0", "max_tool_calls", 0),
        (
            "HARNESS_RETRY_INITIAL_DELAY_SECONDS",
            "0",
            "retry_initial_delay_seconds",
            0.0,
        ),
        ("HARNESS_RETRY_MAX_DELAY_SECONDS", "2.5", "retry_max_delay_seconds", 2.5),
        ("HARNESS_OPENAI_MAX_OUTPUT_TOKENS", "1", "openai_max_output_tokens", 1),
        (
            "HARNESS_OPENAI_REQUEST_TIMEOUT_SECONDS",
            "0.0001",
            "openai_request_timeout_seconds",
            0.0001,
        ),
        ("HARNESS_OPENAI_REASONING_EFFORT", "high", "openai_reasoning_effort", "high"),
        ("HARNESS_OPENAI_STORES_RESPONSES", "true", "openai_stores_responses", True),
        (
            "HARNESS_OPENAI_ALLOWS_PARALLEL_TOOL_CALLS",
            "false",
            "openai_allows_parallel_tool_calls",
            False,
        ),
        (
            "HARNESS_OPENAI_ALLOWS_PARALLEL_TOOL_CALLS",
            "true",
            "openai_allows_parallel_tool_calls",
            True,
        ),
    ],
)
def test_valid_overrides_are_applied(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, field: str, expected: object
) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(Settings(), field) == expected


def test_empty_variables_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("HARNESS_OPENAI_ALLOWS_PARALLEL_TOOL_CALLS", "")
    settings = Settings()
    assert settings.openai_api_key is None
    assert settings.openai_allows_parallel_tool_calls is None


def test_initial_delay_may_not_exceed_max_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_RETRY_INITIAL_DELAY_SECONDS", "5")
    monkeypatch.setenv("HARNESS_RETRY_MAX_DELAY_SECONDS", "1")
    with pytest.raises(ValidationError):
        Settings()
    monkeypatch.setenv("HARNESS_RETRY_INITIAL_DELAY_SECONDS", "1")
    assert Settings().retry_policy().initial_delay_seconds == 1.0


def test_empty_model_id_is_rejected_when_passed_directly() -> None:
    with pytest.raises(ValidationError):
        Settings(openai_model_id="")


def test_only_settings_module_reads_the_environment() -> None:
    from pathlib import Path

    import intermediate_agentic_harness

    package = Path(intermediate_agentic_harness.__file__).parent
    offenders = [
        path.name
        for path in package.glob("*.py")
        if path.name != "settings.py"
        and any(
            marker in path.read_text(encoding="utf-8")
            for marker in ("os.environ", "getenv")
        )
    ]
    assert offenders == []


def test_dotenv_file_overrides_defaults(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "HARNESS_MAX_STEPS=8\nOPENAI_API_KEY=sk-FAKEFAKEFAKE-from-file\n", encoding="utf-8"
    )
    settings = Settings()
    assert settings.max_steps == 8
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-FAKEFAKEFAKE-from-file"
    assert settings.timeout_seconds == 240.0  # untouched keys keep defaults


def test_missing_dotenv_file_uses_defaults() -> None:
    assert Settings().max_steps == 5


def test_undecodable_dotenv_fails_at_startup(tmp_path: Path) -> None:
    (tmp_path / ".env").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(UnicodeDecodeError):
        Settings()


def test_process_environment_beats_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=8\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_MAX_STEPS", "3")
    assert Settings().max_steps == 3


def test_empty_dotenv_value_falls_through_to_default(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "HARNESS_MAX_STEPS=\nOPENAI_API_KEY=\n", encoding="utf-8"
    )
    settings = Settings()
    assert settings.max_steps == 5
    assert settings.openai_api_key is None


def test_invalid_dotenv_value_fails_at_startup(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=0\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings()


def test_unrelated_dotenv_keys_are_ignored(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "SOME_OTHER_TOOL=1\nHARNESS_MAX_STEPS=4\n", encoding="utf-8"
    )
    assert Settings().max_steps == 4


def test_dotenv_beats_a_value_passed_in_code(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=8\n", encoding="utf-8")
    assert Settings(max_steps=2).max_steps == 8


def test_code_argument_applies_when_dotenv_does_not_set_the_key(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_TOOL_CALLS=4\n", encoding="utf-8")
    settings = Settings(max_steps=2)
    assert settings.max_steps == 2
    assert settings.max_tool_calls == 4


def test_process_environment_beats_dotenv_and_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=8\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_MAX_STEPS", "3")
    assert Settings(max_steps=2).max_steps == 3


def test_empty_process_variable_falls_through_to_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=8\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_MAX_STEPS", "")
    assert Settings().max_steps == 8


def test_dotenv_is_found_in_a_parent_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=6\n", encoding="utf-8")
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    search_upward(monkeypatch)
    assert Settings().max_steps == 6


def test_nearest_dotenv_wins_and_files_are_not_merged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(
        "HARNESS_MAX_STEPS=6\nHARNESS_MAX_TOOL_CALLS=4\n", encoding="utf-8"
    )
    child = tmp_path / "child"
    child.mkdir()
    (child / ".env").write_text("HARNESS_MAX_STEPS=2\n", encoding="utf-8")
    monkeypatch.chdir(child)
    search_upward(monkeypatch)
    settings = Settings()
    assert settings.max_steps == 2
    assert settings.max_tool_calls == 10  # the parent's value is not merged in


def test_a_directory_named_dotenv_is_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=6\n", encoding="utf-8")
    child = tmp_path / "child"
    (child / ".env").mkdir(parents=True)
    monkeypatch.chdir(child)
    search_upward(monkeypatch)
    assert Settings().max_steps == 6


def test_search_does_not_look_into_subfolders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    below = tmp_path / "below"
    below.mkdir()
    (below / ".env").write_text("HARNESS_MAX_STEPS=6\n", encoding="utf-8")
    search_upward(monkeypatch)
    assert Settings().max_steps == 5  # cwd is tmp_path; its subfolder is ignored


def test_search_depth_is_bounded_by_the_configured_depth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("HARNESS_MAX_STEPS=6\n", encoding="utf-8")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    set_search_depth(monkeypatch, 1)
    assert Settings().max_steps == 5  # one parent up is not enough
    set_search_depth(monkeypatch, 2)
    assert Settings().max_steps == 6


def test_default_search_depth_reaches_far_ancestors() -> None:
    assert DOTENV_SEARCH_DEPTH >= 50


def test_dotenv_with_a_utf8_bom_is_read_correctly(tmp_path: Path) -> None:
    (tmp_path / ".env").write_bytes(b"\xef\xbb\xbfHARNESS_MAX_STEPS=8\n")
    assert Settings().max_steps == 8


def test_session_log_is_off_and_keeps_seven_days_by_default() -> None:
    settings = Settings()
    assert settings.session_log_is_on is False
    assert settings.session_log_dir == Path("logs/sessions")
    assert settings.session_log_retention_days == 7


def test_session_log_settings_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HARNESS_SESSION_LOG_IS_ON", "true")
    monkeypatch.setenv("HARNESS_SESSION_LOG_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("HARNESS_SESSION_LOG_RETENTION_DAYS", "30")
    settings = Settings()
    assert settings.session_log_is_on is True
    assert settings.session_log_dir == tmp_path / "runs"
    assert settings.session_log_retention_days == 30


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "week"])
def test_session_log_retention_must_be_a_positive_whole_number_of_days(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("HARNESS_SESSION_LOG_RETENTION_DAYS", value)
    with pytest.raises(ValidationError):
        Settings()


def test_session_log_switch_rejects_a_non_boolean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_SESSION_LOG_IS_ON", "maybe")
    with pytest.raises(ValidationError):
        Settings()


def test_env_example_lists_every_session_log_setting() -> None:
    template = (Path(__file__).parents[2] / ".env.example").read_text(encoding="utf-8")
    for name in (
        "HARNESS_SESSION_LOG_IS_ON",
        "HARNESS_SESSION_LOG_DIR",
        "HARNESS_SESSION_LOG_RETENTION_DAYS",
    ):
        assert f"{name}=" in template
