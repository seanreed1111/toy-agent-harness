"""Guard for the gitleaks setup in ``.gitleaks.toml`` and ``.gitleaksignore``.

CI runs gitleaks 8.30.1 over full history and the checked-out tree, and it
checks the rules on made-up sample keys first (``.github/workflows/secrets.yml``).
This test runs without gitleaks and guards the conventions around it:

- The config builds on gitleaks' default rules and keeps the broad ``sk-`` rule.
- Fake credentials are allowed only when the secret itself contains
  FAKEFAKEFAKE, never because something else on the line mentions it.
- Every fake credential in the tests contains FAKEFAKEFAKE.
- Every ``.gitleaksignore`` entry names one finding in one existing commit, so
  nothing in the working tree can be ignored by fingerprint.

When a ``gitleaks`` binary is on PATH, the last tests also run it.

Key-shaped examples in this file are built at run time (``SK`` + rest) so that
the source text never holds a key-shaped token itself.
"""

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / ".gitleaks.toml"
IGNORE_FILE = ROOT / ".gitleaksignore"
TESTS_DIR = ROOT / "tests"
MARKER = "FAKE" * 3

# The sk- prefix, split so that this file never holds a key-shaped token.
SK = "sk" + "-"
FINGERPRINT = re.compile(
    r"^(?P<commit>[0-9a-f]{40}):(?P<path>[^:]+):(?P<rule>[^:]+):\d+$"
)


def config() -> dict:
    return tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def sk_rule() -> re.Pattern[str]:
    (rule,) = [r for r in config()["rules"] if r["id"] == "sk-prefixed-secret-key"]
    return re.compile(rule["regex"])


def secret_of(text: str) -> str | None:
    match = sk_rule().search(text)
    return None if match is None else match.group(1)


def is_allowed(secret: str) -> bool:
    """Applies the global allowlists the way gitleaks does for regexTarget secret."""
    for allowlist in config().get("allowlists", []):
        assert allowlist.get("regexTarget", "secret") == "secret"
        if any(re.search(r, secret) for r in allowlist.get("regexes", [])):
            return True
    return False


def ignore_entries() -> list[str]:
    return [
        line.strip()
        for line in IGNORE_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_config_extends_the_default_rules() -> None:
    assert config()["extend"]["useDefault"] is True


def test_the_only_global_allowlist_is_the_fake_marker() -> None:
    allowlists = config()["allowlists"]
    assert len(allowlists) == 1
    (allowlist,) = allowlists
    assert allowlist["regexTarget"] == "secret"
    assert allowlist["regexes"] == [MARKER]
    assert not {"paths", "commits", "stopwords"} & allowlist.keys()


@pytest.mark.parametrize(
    "line",
    [
        f'KEY = "{SK}{MARKER}FAKE1234567890"',
        f"{SK}{MARKER}-test-secret-value",
        f"{SK}proj-{MARKER}_0123456789abcdefghij",
    ],
)
def test_fake_keys_are_found_and_allowed(line: str) -> None:
    secret = secret_of(line)
    assert secret is not None
    assert is_allowed(secret)


@pytest.mark.parametrize(
    "line",
    [
        f"{SK}proj-zyxwvutsrqponmlkjihgfedcba9876543210",
        f"{SK}zyxwvutsrqponmlkjihg4321  # {MARKER}",
        f"key = {SK}9876543210zyxwvutsrq3210 and FAKE elsewhere",
        f"{SK}FAKE-zyxwvutsrqponmlkjihg4321",
    ],
)
def test_real_looking_keys_are_found_and_not_allowed(line: str) -> None:
    secret = secret_of(line)
    assert secret is not None
    assert not is_allowed(secret)


def test_every_fake_credential_in_the_tests_contains_the_marker() -> None:
    word = re.compile(r"[A-Za-z0-9_-]*FAKE[A-Za-z0-9_-]*")
    offenders = []
    for path in TESTS_DIR.rglob("*.py"):
        if path == Path(__file__):
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            for token in word.findall(line):
                if MARKER not in token:
                    offenders.append(f"{path.relative_to(ROOT)}:{number}:{token}")
            secret = secret_of(line)
            if secret is not None and MARKER not in secret:
                offenders.append(f"{path.relative_to(ROOT)}:{number}: sk- key")
    assert not offenders, f"fake credentials must contain {MARKER}: {offenders}"


def test_gitleaksignore_entries_each_name_one_commit() -> None:
    entries = ignore_entries()
    assert entries
    for entry in entries:
        match = FINGERPRINT.match(entry)
        assert match is not None, f"not a commit-pinned fingerprint: {entry}"


def git(*args: str) -> subprocess.CompletedProcess[str]:
    git_bin = shutil.which("git")
    if git_bin is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    return subprocess.run(
        [git_bin, "-C", str(ROOT), *args], capture_output=True, text=True, check=False
    )


def test_gitleaksignore_commits_exist() -> None:
    if git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        pytest.skip("a shallow clone may not hold the old commits")
    for entry in ignore_entries():
        commit = entry.split(":", 1)[0]
        result = git("cat-file", "-e", f"{commit}^{{commit}}")
        assert result.returncode == 0, f"unknown commit in .gitleaksignore: {commit}"


def gitleaks_dir(directory: Path) -> subprocess.CompletedProcess[str]:
    binary = shutil.which("gitleaks")
    if binary is None:
        pytest.skip("gitleaks is not installed")
    return subprocess.run(
        [
            binary,
            "dir",
            "--config",
            str(CONFIG_FILE),
            "--no-banner",
            "--redact",
            str(directory),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_gitleaks_reports_a_real_looking_key(tmp_path: Path) -> None:
    (tmp_path / "settings.env").write_text(
        f"OPENAI_API_KEY={SK}zyxwvutsrqponmlkjihgfedcba9876543210\n", encoding="utf-8"
    )
    assert gitleaks_dir(tmp_path).returncode == 1


def test_gitleaks_allows_a_fake_key(tmp_path: Path) -> None:
    (tmp_path / "settings.env").write_text(
        f"OPENAI_API_KEY={SK}{MARKER}-test-secret-value\n", encoding="utf-8"
    )
    assert gitleaks_dir(tmp_path).returncode == 0
