import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from openai_fakes import FakeClient

from intermediate_agentic_harness.demo_model import DemoModel
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    OpenAIResponsesModel,
    ResponsesClient,
)
from intermediate_agentic_harness.session_facts import (
    GitInfo,
    current_harness_git_info,
    describe_model,
    harness_git_info,
    harness_version,
)


def run_git(directory: Path, *args: str) -> str:
    git = shutil.which("git")
    assert git is not None
    return subprocess.run(
        [
            git,
            "-C",
            str(directory),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    run_git(tmp_path, "init", "-q")
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.py").write_text("x = 1\n", encoding="utf-8")
    run_git(tmp_path, "add", ".")
    run_git(tmp_path, "commit", "-q", "-m", "first")
    return code


def test_git_info_reports_the_short_sha_of_head(tmp_path: Path) -> None:
    code = make_repo(tmp_path)
    info = harness_git_info(code)
    assert info.sha == run_git(tmp_path, "rev-parse", "--short", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{7,}", info.sha or "")
    assert info.dirty is False


def test_git_info_marks_edited_and_new_files_as_dirty(tmp_path: Path) -> None:
    code = make_repo(tmp_path)
    (code / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert harness_git_info(code).dirty is True
    run_git(tmp_path, "checkout", "--", ".")
    assert harness_git_info(code).dirty is False
    (code / "new.py").write_text("y = 1\n", encoding="utf-8")
    assert harness_git_info(code).dirty is True


def test_changes_outside_the_harness_folder_do_not_make_it_dirty(
    tmp_path: Path,
) -> None:
    code = make_repo(tmp_path)
    (tmp_path / "unrelated.txt").write_text("x", encoding="utf-8")
    assert harness_git_info(code).dirty is False


def test_git_info_is_unknown_outside_a_repository(tmp_path: Path) -> None:
    assert harness_git_info(tmp_path) == GitInfo(None, None)


def test_git_info_is_unknown_when_git_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = make_repo(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert harness_git_info(code) == GitInfo(None, None)


def test_the_real_harness_checkout_gives_a_sha_or_unknown() -> None:
    info = current_harness_git_info()
    assert info.sha is None or re.fullmatch(r"[0-9a-f]{7,}", info.sha)
    assert current_harness_git_info() is info  # cached


def test_version_comes_from_the_installed_distribution() -> None:
    assert harness_version() in {None, "0.1.0"}


def test_the_openai_model_id_and_reasoning_effort_are_recorded() -> None:
    config = OpenAIResponsesConfig(model_id="gpt-6-luna", reasoning_effort="high")
    facts = describe_model(
        OpenAIResponsesModel(config, client=cast(ResponsesClient, FakeClient(None)))
    )
    assert facts.model_id == "gpt-6-luna"
    assert facts.reasoning_effort == "high"
    assert facts.description["class"] == "OpenAIResponsesModel"
    assert facts.description["max_output_tokens"] == config.max_output_tokens
    assert "api_key" not in str(facts.description)


def test_no_reasoning_effort_is_recorded_as_none_not_a_made_up_value() -> None:
    config = OpenAIResponsesConfig()
    facts = describe_model(
        OpenAIResponsesModel(config, client=cast(ResponsesClient, FakeClient(None)))
    )
    assert facts.reasoning_effort is None
    assert facts.model_id == config.model_id


def test_a_model_without_config_has_unknown_id_and_effort() -> None:
    facts = describe_model(DemoModel())
    assert facts.model_id is None
    assert facts.reasoning_effort is None
    assert facts.description == {
        "class": "DemoModel",
        "module": "intermediate_agentic_harness.demo_model",
    }


def test_a_folder_ignored_by_the_enclosing_repo_has_no_sha_of_its_own(
    tmp_path: Path,
) -> None:
    make_repo(tmp_path)
    installed = tmp_path / ".venv" / "site-packages" / "pkg"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    run_git(tmp_path, "add", ".gitignore")
    run_git(tmp_path, "commit", "-q", "-m", "ignore venv")
    assert harness_git_info(installed) == GitInfo(None, None)


def test_git_output_is_decoded_as_utf8_with_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locale decoding (cp1252) could raise on odd bytes; utf-8 + replace cannot."""
    code = make_repo(tmp_path)
    real_run: Any = subprocess.run
    seen: list[dict[str, Any]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    assert harness_git_info(code).sha is not None
    assert seen
    assert all(k["encoding"] == "utf-8" and k["errors"] == "replace" for k in seen)


def test_a_git_timeout_gives_unknown_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = make_repo(tmp_path)

    def slow(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="git", timeout=3.0)

    monkeypatch.setattr(subprocess, "run", slow)
    assert harness_git_info(code) == GitInfo(None, None)
