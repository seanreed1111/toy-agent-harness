"""Facts about a run that identify what it ran against, for ``session.started``.

* ``describe_model`` names the model under test and its settings, including the
  OpenAI model id and reasoning effort.
* ``harness_git_info`` gives the short git SHA of the harness code, plus whether
  that code has uncommitted changes, so a log can be tied to the exact code.

Both are best-effort: a failure yields ``None`` (unknown), never an exception.
"""

import dataclasses
import shutil
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple

PACKAGE_DIR = Path(__file__).resolve().parent
DISTRIBUTION_NAME = "toy-agentic-harness"
_GIT_TIMEOUT_SECONDS = 3.0


class GitInfo(NamedTuple):
    sha: str | None
    dirty: bool | None


class ModelFacts(NamedTuple):
    """What ``session.started`` records about the model."""

    model_id: str | None
    reasoning_effort: str | None
    description: dict[str, Any]


def _git(directory: Path, *args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "--no-optional-locks", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def harness_git_info(directory: Path = PACKAGE_DIR) -> GitInfo:
    """Short SHA of HEAD for the repository holding ``directory``.

    Unknown (``None``) unless ``directory`` holds files tracked by that repository.
    ``dirty`` is true when files under ``directory`` differ from HEAD (modified,
    staged or untracked), so a run on edited code is not mistaken for the
    commit. Both are ``None`` when git is missing or ``directory`` is not in a
    repository (for example an installed wheel).
    """
    sha_output = _git(directory, "rev-parse", "--short", "HEAD")
    if sha_output is None or not sha_output.strip():
        return GitInfo(None, None)
    # The SHA must describe this code. If the folder is not tracked by the
    # repository git found (an installed wheel inside a venv that sits in some
    # other project's repo), that repository's SHA would be a wrong answer.
    tracked = _git(directory, "ls-files", "--", str(directory))
    if tracked is None or not tracked.strip():
        return GitInfo(None, None)
    status = _git(directory, "status", "--porcelain", "--", str(directory))
    dirty = None if status is None else bool(status.strip())
    return GitInfo(sha_output.strip(), dirty)


@lru_cache(maxsize=1)
def current_harness_git_info() -> GitInfo:
    """``harness_git_info()`` for this installation, computed once per process."""
    return harness_git_info()


def harness_version() -> str | None:
    try:
        return metadata.version(DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return None


def describe_model(model: object) -> ModelFacts:
    """Name the model and capture its configuration for the log.

    Reads a public ``config`` dataclass if the model exposes one (the OpenAI
    adapter does). ``reasoning_effort`` is ``None`` when the adapter sends none,
    which means the provider's default; the effort the provider actually used is
    in the raw ``provider.response``.
    """
    config = getattr(model, "config", None)
    config_fields: dict[str, Any] = (
        dataclasses.asdict(config)
        if config is not None
        and dataclasses.is_dataclass(config)
        and not isinstance(config, type)
        else {}
    )
    description: dict[str, Any] = {
        "class": type(model).__name__,
        "module": type(model).__module__,
        **config_fields,
    }
    model_id = config_fields.get("model_id")
    effort = config_fields.get("reasoning_effort")
    return ModelFacts(
        model_id if isinstance(model_id, str) else None,
        effort if isinstance(effort, str) else None,
        description,
    )
