"""Guard for the git-secrets allow rule in ``.gitallowed``.

CI runs ``git secrets --scan`` and ``--scan-history`` with the patterns in
``scripts/git-secrets-setup.sh``. A fake credential in a test is only allowed
when it contains the word FAKE. This test reproduces the scan locally (without
git-secrets installed): every tracked line that matches a prohibited pattern
must also match an allowed pattern. It does not cover the AWS patterns that
``git secrets --register-aws`` adds.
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


def prohibited_patterns() -> list[re.Pattern[str]]:
    text = SETUP_SCRIPT.read_text(encoding="utf-8")
    block = text.split("patterns=(", 1)[1].split("\n)", 1)[0]
    patterns = []
    for line in block.splitlines():
        match = re.match(r"\s*'([^']+)'", line)
        if match is None:
            continue
        regex = match.group(1)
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


def tracked_files() -> list[Path]:
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    listing = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", errors="replace")
    return [ROOT / name for name in listing.split("\0") if name]


def test_the_setup_script_patterns_are_found() -> None:
    assert len(prohibited_patterns()) >= 5


def test_every_prohibited_match_in_tracked_files_is_an_allowed_fake() -> None:
    prohibited, allowed = prohibited_patterns(), allowed_patterns()
    offenders = []
    for path in tracked_files():
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if any(p.search(line) for p in prohibited) and not any(
                a.search(line) for a in allowed
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offenders, f"credential-like text without FAKE: {offenders}"


@pytest.mark.parametrize(
    "line",
    [
        'KEY = "sk-FAKEFAKEFAKEFAKE1234567890"',
        "sk-FAKE-test-secret-value-long-enough",
        "sk-proj-FAKE_0123456789abcdefghij",
    ],
)
def test_fake_keys_are_allowed(line: str) -> None:
    assert any(p.search(line) for p in prohibited_patterns())
    assert any(a.search(line) for a in allowed_patterns())


@pytest.mark.parametrize(
    "line",
    [
        "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789",
        "sk-abcdefghijklmnopqrstuv1234 # not FAKE-d",
        "key = sk-0123456789abcdefghij0123 and FAKE elsewhere",
    ],
)
def test_real_looking_keys_are_not_allowed(line: str) -> None:
    assert any(p.search(line) for p in prohibited_patterns())
    assert not any(a.search(line) for a in allowed_patterns())
