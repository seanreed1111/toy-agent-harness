"""Guard for the git-secrets allow rules in ``.gitallowed``.

CI runs ``git secrets --scan`` and ``--scan-history`` (git-secrets 1.3.0) with
the patterns in ``scripts/git-secrets-setup.sh``. This test reproduces both
scans locally without git-secrets installed, using the same git commands that
git-secrets runs:

- ``--scan`` is ``git grep -nwHEI <patterns>`` over the tracked files.
- ``--scan-history`` is ``git log --all -G<patterns>`` to pick the commits whose
  diffs touch a match, then ``git grep -nwHEI <patterns> <those commits>``.

Each finding is a ``[commit:]path:line:content`` line, and git-secrets lets it
through only when an allowed pattern matches somewhere in that whole line. The
test applies the ``.gitallowed`` patterns the same way. It does not cover the
AWS patterns that ``git secrets --register-aws`` adds. In a shallow clone the
history scan only sees the commits that were fetched.

Example keys in this file are built at run time (``SK`` + rest) so that the
source text never contains a key-shaped token itself. A fake credential checked
into tests must contain the word FAKE.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT = ROOT / "scripts" / "git-secrets-setup.sh"
ALLOWED_FILE = ROOT / ".gitallowed"
POSIX_CLASSES = {"[:upper:]": "A-Z", "[:space:]": r"\s"}

# The sk- prefix, split so that this file never holds a key-shaped token.
SK = "sk" + "-"

# The commit on main whose test file wrote three real-looking keys out in full.
HISTORY_COMMIT = "a3a49e636eaa534e2a40d50450ef7c683790714e"
HISTORY_LINES = {
    94: f'        "{SK}proj-abcdefghijklmnopqrstuvwxyz0123456789",',
    95: f'        "{SK}abcdefghijklmnopqrstuv1234 # not FAKE-d",',
    96: f'        "key = {SK}0123456789abcdefghij0123 and FAKE elsewhere",',
}


def setup_script_patterns() -> list[str]:
    """The prohibited patterns from the setup script, as git-secrets sees them."""
    text = SETUP_SCRIPT.read_text(encoding="utf-8")
    block = text.split("patterns=(", 1)[1].split("\n)", 1)[0]
    patterns = []
    for line in block.splitlines():
        match = re.match(r"\s*'([^']+)'", line)
        if match is not None:
            patterns.append(match.group(1))
    return patterns


def prohibited_patterns() -> list[re.Pattern[str]]:
    """The setup script's patterns translated to Python regexes."""
    patterns = []
    for regex in setup_script_patterns():
        for posix, python in POSIX_CLASSES.items():
            regex = regex.replace(posix, python)
        patterns.append(re.compile(regex))
    return patterns


def allowed_patterns() -> list[re.Pattern[str]]:
    return [
        re.compile(line)
        for line in ALLOWED_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def is_allowed(finding: str) -> bool:
    return any(a.search(finding) for a in allowed_patterns())


def git(*args: str) -> list[str]:
    """Run git in the repo and return its output lines; exit 1 means no match."""
    git_bin = shutil.which("git")
    if git_bin is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    result = subprocess.run(
        [git_bin, "-C", str(ROOT), *args],
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout.decode("utf-8", errors="replace").splitlines()


def combined_pattern() -> str:
    return "|".join(setup_script_patterns())


def scan_findings() -> list[str]:
    return git("grep", "-nwHEI", combined_pattern())


def history_findings() -> list[str]:
    commits = git("log", "--all", f"-G{combined_pattern()}", "--pretty=%H")
    if not commits:
        return []
    return git("grep", "-nwHEI", combined_pattern(), *commits)


def test_the_setup_script_patterns_are_found() -> None:
    assert len(prohibited_patterns()) >= 5


def test_every_match_in_tracked_files_is_allowed() -> None:
    offenders = [f for f in scan_findings() if not is_allowed(f)]
    assert not offenders, f"credential-like text git-secrets would reject: {offenders}"


def test_every_match_in_history_is_allowed() -> None:
    offenders = [f for f in history_findings() if not is_allowed(f)]
    assert not offenders, f"credential-like text git-secrets would reject: {offenders}"


@pytest.mark.parametrize(
    "line",
    [
        f'KEY = "{SK}FAKEFAKEFAKEFAKE1234567890"',
        f"{SK}FAKE-test-secret-value-long-enough",
        f"{SK}proj-FAKE_0123456789abcdefghij",
    ],
)
def test_fake_keys_are_allowed(line: str) -> None:
    assert any(p.search(line) for p in prohibited_patterns())
    assert is_allowed(f"src/example.py:1:{line}")


@pytest.mark.parametrize(
    "line",
    [
        f"{SK}proj-zyxwvutsrqponmlkjihgfedcba9876543210",
        f"{SK}zyxwvutsrqponmlkjihg4321 # not FAKE-d",
        f"key = {SK}9876543210zyxwvutsrq3210 and FAKE elsewhere",
    ],
)
def test_real_looking_keys_are_not_allowed(line: str) -> None:
    assert any(p.search(line) for p in prohibited_patterns())
    assert not is_allowed(f"src/example.py:1:{line}")
    assert not is_allowed(f"{HISTORY_COMMIT}:src/example.py:1:{line}")


@pytest.mark.parametrize("number", sorted(HISTORY_LINES))
def test_history_entry_allows_only_the_old_lines_in_their_commit(number: int) -> None:
    path = "tests/test_git_secrets_allowlist.py"
    line = HISTORY_LINES[number]
    assert any(p.search(line) for p in prohibited_patterns())
    assert is_allowed(f"{HISTORY_COMMIT}:{path}:{number}:{line}")
    # The same text in the working tree, another commit or another file is flagged.
    assert not is_allowed(f"{path}:{number}:{line}")
    assert not is_allowed(f"{'0' * 40}:{path}:{number}:{line}")
    assert not is_allowed(f"{HISTORY_COMMIT}:src/example.py:{number}:{line}")
    # So is a real-looking key added to the end of one of those lines.
    assert not is_allowed(
        f"{HISTORY_COMMIT}:{path}:{number}:{line} {SK}abcdefghijklmnopqrstuvwx"
    )
