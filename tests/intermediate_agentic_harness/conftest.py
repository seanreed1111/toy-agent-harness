import os

import pytest

from intermediate_agentic_harness.settings import Settings


@pytest.fixture
def live() -> Settings:
    """Opt-in gate for billable tests.

    Skips unless RUN_LIVE_LLM_TESTS=1. With it set but no key, fails. Only
    checks that a key is present; never prints any part of it.
    """
    if os.environ.get("RUN_LIVE_LLM_TESTS") != "1":
        pytest.skip("set RUN_LIVE_LLM_TESTS=1 to run billable live tests")
    settings = Settings()
    if settings.openai_api_key is None:
        pytest.fail("RUN_LIVE_LLM_TESTS=1 but OPENAI_API_KEY is not set")
    return settings
