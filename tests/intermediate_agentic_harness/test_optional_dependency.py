"""Behavior without the optional ``openai`` extra (skipped when it is installed)."""

import importlib.util
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("openai") is not None,
    reason="the openai extra is installed",
)


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def test_core_package_imports_without_openai():
    result = _run(
        "import intermediate_agentic_harness, intermediate_agentic_harness.demo"
    )
    assert result.returncode == 0, result.stderr


def test_adapter_import_names_the_extra():
    result = _run("import intermediate_agentic_harness.openai_model")
    assert result.returncode != 0
    assert "toy-agentic-harness[openai]" in result.stderr
