"""Run the harness against the real OpenAI API. This makes billable calls.

Not imported by ``demo.py`` or the package ``__init__``. It needs the
``openai`` extra and a key in ``OPENAI_API_KEY`` (or a git-ignored ``.env``):

    uv run --extra openai python -m intermediate_agentic_harness.openai_demo
"""

import asyncio

from intermediate_agentic_harness.harness import run_agent
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    OpenAIResponsesModel,
)
from intermediate_agentic_harness.policy import Principal
from intermediate_agentic_harness.settings import get_settings
from intermediate_agentic_harness.tools import create_demo_tools


async def main() -> None:
    settings = get_settings()
    if settings.openai_api_key is None:
        raise SystemExit("Set OPENAI_API_KEY before running this example.")
    config = OpenAIResponsesConfig(
        model_id=settings.openai_model_id,
        max_output_tokens=settings.openai_max_output_tokens,
        request_timeout_seconds=settings.openai_request_timeout_seconds,
        reasoning_effort=settings.openai_reasoning_effort,
        parallel_tool_calls=settings.openai_allows_parallel_tool_calls,
        store=settings.openai_stores_responses,
    )
    model = OpenAIResponsesModel(
        config, api_key=settings.openai_api_key.get_secret_value()
    )
    answer = await run_agent(
        "When is version 2.4 planned?",
        model=model,
        available_tools=create_demo_tools(),
        principal=Principal("local-evaluation", frozenset({"notes:read"})),
        limits=settings.execution_limits(),
        retry_policy=settings.retry_policy(),
    )
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
