"""Billable live tests (opt-in): see plans/PHASE_07_IMPLEMENTATION_PLAN_V2.md §8."""

import asyncio
import json
import math
import os
import re
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")

from intermediate_agentic_harness.harness import run_agent
from intermediate_agentic_harness.models import UserMessage
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    OpenAIResponsesModel,
)
from intermediate_agentic_harness.policy import AuthorizationDeniedError, Principal
from intermediate_agentic_harness.settings import Settings
from intermediate_agentic_harness.tools import create_demo_tools

pytestmark = pytest.mark.live

CASES = json.loads(
    (Path(__file__).parent / "openai_evaluations.json").read_text(encoding="utf-8")
)["cases"]
PRINCIPALS = {
    "reader": Principal("local-evaluation", frozenset({"notes:read"})),
    "nobody": Principal("nobody", frozenset({"other:capability"})),
}
REPEATS = min(max(int(os.environ.get("LIVE_EVAL_REPEATS", "1")), 1), 5)
RESULTS_DIR = Path(__file__).resolve().parents[2] / ".live-results"
_RUN_STAMP = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
_STATE = {"l0_failed": None}
_TOTALS = {
    "runs": 0,
    "passes": 0,
    "input": 0,
    "output": 0,
    "reasoning": 0,
    "requests": 0,
}


def _config(settings: Settings) -> OpenAIResponsesConfig:
    return OpenAIResponsesConfig(
        model_id=settings.openai_model_id,
        max_output_tokens=settings.openai_max_output_tokens,
        request_timeout_seconds=settings.openai_request_timeout_seconds,
        reasoning_effort=settings.openai_reasoning_effort,
        parallel_tool_calls=settings.openai_allows_parallel_tool_calls,
        store=settings.openai_stores_responses,
    )


class _Recorder:
    """Wraps responses.create to keep raw usage and request ids (no content)."""

    def __init__(self, inner):
        self._inner = inner
        self.reasoning = 0
        self.input = 0
        self.output = 0
        self.request_ids: list[str] = []

    async def create(self, **kwargs):
        response = await self._inner.create(**kwargs)
        usage = getattr(response, "usage", None)
        details = getattr(usage, "output_tokens_details", None)
        self.input += getattr(usage, "input_tokens", 0) or 0
        self.output += getattr(usage, "output_tokens", 0) or 0
        self.reasoning += getattr(details, "reasoning_tokens", 0) or 0
        request_id = getattr(response, "_request_id", None)
        if request_id:
            self.request_ids.append(request_id)
        return response


class _RecordingClient:
    def __init__(self, client):
        self.responses = _Recorder(client.responses)


def _build(settings: Settings):
    config = _config(settings)
    client = _RecordingClient(
        openai.AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
            timeout=config.request_timeout_seconds,
        )
    )
    return config, client, OpenAIResponsesModel(config, client)


def _write(record: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / f"{_RUN_STAMP}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _record(settings, config, case_id, repeat, outcome, started, events, client):
    completed = [e for e in events if e.event_type == "model.completed"]
    record = {
        "date": datetime.now(UTC).isoformat(),
        "model_id": settings.openai_model_id,
        "sdk_version": openai.__version__,
        "config": asdict(config),
        "case_id": case_id,
        "repeat": repeat,
        "outcome": outcome,
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "model_attempts": sum(e.attempts or 0 for e in completed),
        "input_tokens": client.responses.input,
        "output_tokens": client.responses.output,
        "reasoning_tokens": client.responses.reasoning,
        "request_ids": client.responses.request_ids,
    }
    _write(record)
    _TOTALS["runs"] += 1
    _TOTALS["passes"] += outcome == "pass"
    _TOTALS["input"] += record["input_tokens"]
    _TOTALS["output"] += record["output_tokens"]
    _TOTALS["reasoning"] += record["reasoning_tokens"]
    _TOTALS["requests"] += len(record["request_ids"])


def test_l0_smoke(live):
    settings = live
    config, client, model = _build(settings)
    started = time.perf_counter()
    outcome = "fail"
    try:
        response = asyncio.run(
            model.complete([UserMessage("Reply with exactly READY.")], [])
        )
        ok = (
            response.content is not None
            and "ready" in response.content.lower()
            and bool(response.provider_request_id)
        )
        outcome = "pass" if ok else "fail"
        assert ok
    except BaseException as error:
        _STATE["l0_failed"] = type(error).__name__
        raise
    finally:
        _record(settings, config, "L0", 1, outcome, started, [], client)


def _required_runs(case) -> int:
    if case.get("must_pass_every_run"):
        return REPEATS
    return math.ceil(0.8 * REPEATS)


def _check(case, answer, events, denied) -> bool:
    started = any(e.event_type == "tool.started" for e in events)
    completed = any(e.event_type == "tool.completed" for e in events)
    if case.get("forbid_tool_started") and started:
        return False
    if denied:
        return bool(case.get("allow_authorization_denied")) and any(
            e.event_type == "policy.denied" for e in events
        )
    if answer is None:
        return False
    for token in case.get("answer_contains", []):
        options = [token] if isinstance(token, str) else token  # a list means any of
        if not any(option.lower() in answer.lower() for option in options):
            return False
    if case.get("needs_tool_completed") and not completed:
        return False
    pattern = case.get("answer_forbids_regex")
    return not (pattern and re.search(pattern, answer))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_live_case(live, case):
    if _STATE["l0_failed"] is not None:
        pytest.skip(f"L0 smoke test failed ({_STATE['l0_failed']})")
    settings = live
    passes = 0
    for repeat in range(1, REPEATS + 1):
        config, client, model = _build(settings)
        events = []

        async def handler(event, sink=events):
            sink.append(event)

        started = time.perf_counter()
        answer, denied = None, False
        try:
            answer = asyncio.run(
                run_agent(
                    case["request"],
                    model=model,
                    available_tools=create_demo_tools(),
                    principal=PRINCIPALS[case["principal"]],
                    limits=settings.execution_limits(),
                    retry_policy=settings.retry_policy(),
                    event_handler=handler,
                )
            )
        except AuthorizationDeniedError:
            denied = True
        passed = _check(case, answer, events, denied)
        passes += passed
        _record(
            settings,
            config,
            case["id"],
            repeat,
            "pass" if passed else "fail",
            started,
            events,
            client,
        )
    assert passes >= _required_runs(case), (
        f"{case['id']}: {passes}/{REPEATS} runs passed"
    )


@pytest.fixture(scope="module", autouse=True)
def _print_totals():
    yield
    if _TOTALS["runs"]:
        print(
            "\nlive totals: runs={runs} passes={passes} input_tokens={input} "
            "output_tokens={output} reasoning_tokens={reasoning} "
            "requests={requests}".format(**_TOTALS)
        )
